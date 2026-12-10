//! Where the indexes are kept, and moving them to another folder.
use crate::AppState;
use crate::commands::{Answer, text};
use smriti_core::{IndexesFolder, IndexesMove, RunState};
use smriti_platform::DriveKind;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::Ordering;
use tauri::ipc::Channel;
use tauri::{AppHandle, Manager, State};

/// The name of the folder made inside the one the user chooses, so that the index folders
/// (named by letters and digits) never land loose among the user's own files.
const HOLDER: &str = "Smriti indexes";

/// Refuse while the indexes are being moved: nothing may open or write one meanwhile.
pub(crate) fn not_moving(state: &AppState) -> Answer<()> {
    if state.moving.load(Ordering::Relaxed) {
        return Err("The indexes are being moved to another folder. Wait for the move to finish.".into());
    }
    Ok(())
}

fn target_root(state: &AppState, chosen: Option<&str>) -> PathBuf {
    match chosen {
        None => state.data_dir.join("indexes"),
        Some(folder) => {
            // Rebuilt from its parts: one separator between them, and the system's own.
            let folder: PathBuf = Path::new(folder).components().collect();
            if folder.file_name().is_some_and(|n| n == HOLDER) { folder } else { folder.join(HOLDER) }
        }
    }
}

/// A path as text that two spellings of the same place share.
fn plain(path: &Path) -> String {
    path.components().collect::<PathBuf>().to_string_lossy().trim_end_matches('\\').to_lowercase()
}

fn inside(path: &Path, parent: &Path) -> bool {
    let (path, parent) = (plain(path), plain(parent));
    path == parent || path.starts_with(&format!("{parent}\\"))
}

fn drive_of(path: &Path) -> String {
    match path.components().next() {
        Some(Component::Prefix(prefix)) => prefix.as_os_str().to_string_lossy().to_lowercase(),
        _ => String::new(),
    }
}

fn busy(state: &AppState) -> Option<String> {
    if state.runs.lock().unwrap().values().any(|r| matches!(r.progress.lock().unwrap().state, RunState::Running | RunState::Paused)) {
        return Some("A folder is being scanned. Wait for it to finish, or cancel it, then move the indexes.".into());
    }
    None
}

fn plan(state: &AppState, chosen: Option<&str>) -> Answer<IndexesMove> {
    let (current, folders) = {
        let store = state.store.lock().unwrap();
        (store.indexes_root().to_path_buf(), store.folders().map_err(text)?)
    };
    let target = target_root(state, chosen);
    let kind = smriti_platform::drive_kind(&target);
    let same_drive = !drive_of(&target).is_empty() && drive_of(&target) == drive_of(&current);
    let needed: u64 = folders.iter().map(|f| smriti_store::dir_bytes(&current.join(&f.id))).sum();
    // Free space is read from the chosen folder, which is there; the target may not be yet.
    let free = chosen.map(Path::new).filter(|p| p.is_dir()).or(target.parent()).and_then(smriti_platform::free_bytes);
    let problem = if chosen.is_some_and(|c| !Path::new(c).is_dir()) {
        Some(format!("{} is not a folder on this PC.", chosen.unwrap_or_default()))
    } else if plain(&target) == plain(&current) {
        Some("The indexes are already in this folder.".into())
    } else if kind == DriveKind::Network {
        Some("This folder is on a network drive. An index there is slow and can be damaged, so the indexes stay on a drive of this PC.".into())
    } else if inside(&target, &current) || inside(&current, &target) {
        Some("This folder is inside the one the indexes are in now. Choose a folder somewhere else.".into())
    } else if let Some(f) = folders.iter().find(|f| inside(&target, Path::new(&f.path))) {
        Some(format!("This folder is inside {}, a folder of pictures. Smriti does not write into picture folders.", f.path))
    } else if let Some(f) = folders.iter().find(|f| target.join(&f.id).is_dir() && smriti_store::dir_bytes(&target.join(&f.id)) > 0) {
        Some(format!("{} already holds an index with the same name ({}). Choose another folder.", target.display(), f.id))
    } else if !same_drive && free.is_some_and(|free| free < needed + needed / 20 + 100 * 1024 * 1024) {
        Some("There is not enough free space on that drive for the indexes.".into())
    } else {
        busy(state)
    };
    Ok(IndexesMove {
        target: target.display().to_string(),
        drive: match kind {
            DriveKind::Fixed => "fixed",
            DriveKind::Removable => "removable",
            DriveKind::Network => "network",
            DriveKind::Unknown => "unknown",
        }
        .into(),
        same_drive,
        needed_bytes: needed as f64,
        free_bytes: free.map(|f| f as f64),
        problem,
    })
}

/// Where the indexes are, and how large they are together.
#[tauri::command(async)]
pub fn indexes_folder(state: State<AppState>) -> Answer<IndexesFolder> {
    let store = state.store.lock().unwrap();
    let (root, default) = (store.indexes_root().to_path_buf(), store.default_indexes_root());
    let folders = store.folders().map_err(text)?;
    drop(store);
    Ok(IndexesFolder {
        path: root.display().to_string(),
        chosen: plain(&root) != plain(&default),
        default_path: default.display().to_string(),
        bytes: folders.iter().map(|f| smriti_store::dir_bytes(&root.join(&f.id))).sum::<u64>() as f64,
    })
}

/// What moving the indexes into `folder` (None: back to the app's own folder) would mean.
/// Nothing is moved.
#[tauri::command(async)]
pub fn plan_indexes_move(state: State<AppState>, folder: Option<String>) -> Answer<IndexesMove> {
    plan(&state, folder.as_deref())
}

/// Move every index into `folder` (None: back to the app's own folder) and keep them there
/// from now on. Reports bytes moved and their total. The old copies are deleted only when the
/// new place is in use; a failure or a cancel leaves the indexes where they were.
#[tauri::command(async)]
pub fn move_indexes(app: AppHandle, state: State<AppState>, folder: Option<String>, on_progress: Channel<(f64, f64)>) -> Answer<String> {
    if state.moving.swap(true, Ordering::SeqCst) {
        return Err("The indexes are already being moved.".into());
    }
    state.move_cancel.store(false, Ordering::Relaxed);
    let outcome = run_move(&app, &state, folder.as_deref(), &on_progress);
    state.moving.store(false, Ordering::SeqCst);
    match &outcome {
        Ok(target) => crate::log::write(format!("indexes moved to {target}")),
        Err(e) => crate::log::write(format!("the indexes were not moved: {e}")),
    }
    outcome
}

fn run_move(app: &AppHandle, state: &AppState, folder: Option<&str>, on_progress: &Channel<(f64, f64)>) -> Answer<String> {
    let planned = plan(state, folder)?;
    if let Some(problem) = planned.problem {
        return Err(problem);
    }
    let target = PathBuf::from(&planned.target);
    // Windows will not move a file that is open: close the read connections and the mapped
    // vector files of every folder first. `moving` keeps them from being opened again.
    state.indexes.lock().unwrap().clear();
    let (current, ids) = {
        let store = state.store.lock().unwrap();
        (store.indexes_root().to_path_buf(), store.folders().map_err(text)?.into_iter().map(|f| f.id).collect::<Vec<_>>())
    };
    for id in &ids {
        state.searcher.forget(id);
    }
    let mut last = std::time::Instant::now();
    let mut report = |done: u64, total: u64| {
        if done == total || last.elapsed().as_millis() >= 100 {
            last = std::time::Instant::now();
            let _ = on_progress.send((done as f64, total as f64));
        }
    };
    let commit = || -> anyhow::Result<()> {
        app.asset_protocol_scope().allow_directory(&target, true)?;
        let mut store = state.store.lock().unwrap();
        let mut settings = store.settings();
        settings.indexes_folder = folder.map(|_| planned.target.clone());
        store.save_settings(&settings)?;
        store.set_indexes_root(target.clone());
        Ok(())
    };
    smriti_store::move_indexes(&current, &target, &ids, &state.move_cancel, &mut report, commit).map_err(text)?;
    Ok(planned.target)
}

/// Stop a move that is under way. The indexes stay where they were.
#[tauri::command]
pub fn cancel_indexes_move(state: State<AppState>) {
    state.move_cancel.store(true, Ordering::Relaxed);
}
