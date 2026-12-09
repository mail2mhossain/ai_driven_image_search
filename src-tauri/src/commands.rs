//! Commands the window calls. Every error crosses as a sentence the UI can show.
//! A plain command runs on the main thread and would freeze the window while it reads the
//! disk, so every command that does is marked `async` and runs on a worker thread.
use crate::{AppState, Run};
use smriti_core::{FileError, Folder, FolderStats, GalleryPage, HardwareInfo, Progress, RunState, Settings};
use smriti_pipeline::Control;
use smriti_store::IndexDb;
use std::path::Path;
use std::sync::{Arc, Mutex};
use tauri::ipc::Channel;
use tauri::{AppHandle, Manager, State};

pub(crate) type Answer<T> = Result<T, String>;

pub(crate) fn text(e: impl std::fmt::Display) -> String {
    format!("{e:#}")
}

fn is_running(state: &AppState, id: &str) -> bool {
    state.runs.lock().unwrap().get(id).is_some_and(|r| matches!(r.progress.lock().unwrap().state, RunState::Running | RunState::Paused))
}

/// Run `f` on the folder's read connection, opening it on first use.
pub(crate) fn with_index<T>(state: &AppState, id: &str, f: impl FnOnce(&IndexDb) -> anyhow::Result<T>) -> Answer<T> {
    let mut indexes = state.indexes.lock().unwrap();
    if !indexes.contains_key(id) {
        let dir = {
            let store = state.store.lock().unwrap();
            store.folder(id).map_err(text)?;
            store.index_dir(id)
        };
        indexes.insert(id.to_owned(), IndexDb::open(&dir).map_err(text)?);
    }
    f(&indexes[id]).map_err(text)
}

#[tauri::command(async)]
pub fn list_folders(state: State<AppState>) -> Answer<Vec<Folder>> {
    state.store.lock().unwrap().folders().map_err(text)
}

/// Add a folder. Refused, with the reason, when it is already added, inside an added folder,
/// or contains one.
#[tauri::command(async)]
pub fn add_folder(app: AppHandle, state: State<AppState>, path: String) -> Answer<Folder> {
    let folder = state.store.lock().unwrap().add_folder(Path::new(&path)).map_err(text)?;
    app.asset_protocol_scope().allow_directory(&folder.path, true).map_err(text)?;
    Ok(folder)
}

/// Forget a folder and delete its index. The folder's own files are not touched.
#[tauri::command(async)]
pub fn remove_folder(state: State<AppState>, id: String) -> Answer<()> {
    if is_running(&state, &id) {
        return Err("This folder is being scanned. Cancel the scan first.".into());
    }
    // Close the read connections and the mapped vector files first: Windows will not delete
    // a file that is open.
    state.indexes.lock().unwrap().remove(&id);
    state.searcher.forget(&id);
    state.runs.lock().unwrap().remove(&id);
    let store = state.store.lock().unwrap();
    store.remove_folder(&id).map_err(text)?;
    let mut settings = store.settings();
    if settings.selected_folder.as_deref() == Some(&id) {
        settings.selected_folder = None;
        store.save_settings(&settings).map_err(text)?;
    }
    Ok(())
}

/// The folder was moved or its drive letter changed: point it at the new place, keep the index.
#[tauri::command(async)]
pub fn relocate_folder(app: AppHandle, state: State<AppState>, id: String, new_path: String) -> Answer<Folder> {
    if is_running(&state, &id) {
        return Err("This folder is being scanned. Cancel the scan first.".into());
    }
    let folder = state.store.lock().unwrap().relocate_folder(&id, Path::new(&new_path)).map_err(text)?;
    app.asset_protocol_scope().allow_directory(&folder.path, true).map_err(text)?;
    Ok(folder)
}

#[tauri::command(async)]
pub fn folder_stats(state: State<AppState>, id: String) -> Answer<FolderStats> {
    with_index(&state, &id, |ix| ix.stats())
}

/// The first files that could not be decoded, with the reason for each.
#[tauri::command(async)]
pub fn folder_errors(state: State<AppState>, id: String) -> Answer<Vec<FileError>> {
    with_index(&state, &id, |ix| ix.errors(200))
}

/// Start cataloguing a folder in the background. Progress arrives on the channel about ten
/// times a second; the last message has the state done, cancelled or failed.
#[tauri::command(async)]
pub fn start_indexing(app: AppHandle, state: State<AppState>, id: String, on_progress: Channel<Progress>) -> Answer<()> {
    if is_running(&state, &id) {
        return Err("This folder is already being scanned.".into());
    }
    let (folder, index_dir) = {
        let store = state.store.lock().unwrap();
        (store.folder(&id).map_err(text)?, store.index_dir(&id))
    };
    if folder.missing {
        return Err(format!("The folder {} is not there. Reconnect its drive, or use Relocate if it moved.", folder.path));
    }
    let control = Arc::new(Control::default());
    let mut first = Progress::new(&id);
    first.state = RunState::Running;
    first.scanning = true;
    let progress = Arc::new(Mutex::new(first));
    state.runs.lock().unwrap().insert(id.clone(), Run { control: control.clone(), progress: progress.clone() });

    std::thread::spawn(move || {
        let mut report = |p: &Progress| {
            *progress.lock().unwrap() = p.clone();
            let _ = on_progress.send(p.clone());
        };
        let state = app.state::<AppState>();
        // Without the model files the run catalogues only; a later run adds the vectors.
        let engine = state.engine().ok();
        let settings = state.store.lock().unwrap().settings();
        let options = smriti_pipeline::Options { geocoder: state.geocoder(), engine: engine.as_ref(), max_objects: settings.max_objects as usize, drop_gps: !settings.store_gps };
        match smriti_pipeline::index_folder(&id, Path::new(&folder.path), &index_dir, &options, &control, &mut report) {
            Ok(p) if p.state == RunState::Done => {
                let _ = app.state::<AppState>().store.lock().unwrap().mark_indexed(&id);
            }
            Ok(_) => {}
            Err(e) => {
                // A failure before the run began (the folder vanished, the index is locked).
                let mut p = progress.lock().unwrap().clone();
                if p.state != RunState::Failed {
                    p.state = RunState::Failed;
                    p.message = Some(text(e));
                    report(&p);
                }
            }
        }
    });
    Ok(())
}

#[tauri::command]
pub fn pause_indexing(state: State<AppState>, id: String, paused: bool) -> Answer<()> {
    if let Some(run) = state.runs.lock().unwrap().get(&id) {
        run.control.set_paused(paused);
    }
    Ok(())
}

/// Stop a run. What is already catalogued stays, and the next scan continues from there.
#[tauri::command]
pub fn cancel_indexing(state: State<AppState>, id: String) -> Answer<()> {
    if let Some(run) = state.runs.lock().unwrap().get(&id) {
        run.control.cancel();
    }
    Ok(())
}

/// The latest progress of every run started in this session.
#[tauri::command]
pub fn indexing_status(state: State<AppState>) -> Vec<Progress> {
    state.runs.lock().unwrap().values().map(|r| r.progress.lock().unwrap().clone()).collect()
}

#[tauri::command(async)]
pub fn gallery_page(state: State<AppState>, id: String, offset: u32, limit: u32) -> Answer<GalleryPage> {
    with_index(&state, &id, |ix| ix.gallery(offset, limit.min(1000)))
}

/// Open KorpusTech's website in the default browser. The address is fixed here, so the
/// window cannot be made to open anything else.
#[tauri::command]
pub fn open_korpustech() -> Answer<()> {
    tauri_plugin_opener::open_url("https://korpustech.com", None::<&str>).map_err(text)
}

/// Show a catalogued file in the system file manager.
#[tauri::command(async)]
pub fn reveal_in_explorer(state: State<AppState>, id: String, rel_path: String) -> Answer<()> {
    let folder = state.store.lock().unwrap().folder(&id).map_err(text)?;
    // Only a path that the index holds for this folder is opened.
    let known = with_index(&state, &id, |ix| Ok(ix.known_files()?.contains_key(&rel_path)))?;
    if !known {
        return Err("That file is not in this folder's index.".into());
    }
    tauri_plugin_opener::reveal_item_in_dir(Path::new(&folder.path).join(&rel_path)).map_err(text)
}

#[tauri::command(async)]
pub fn hardware_info(state: State<AppState>) -> HardwareInfo {
    state.hardware().clone()
}

#[tauri::command(async)]
pub fn get_settings(state: State<AppState>) -> Settings {
    state.settings()
}

/// Save the settings the UI owns. The window's place and size are kept by the app itself.
#[tauri::command(async)]
pub fn set_settings(state: State<AppState>, settings: Settings) -> Answer<Settings> {
    let store = state.store.lock().unwrap();
    let before = store.settings();
    let mut merged = Settings { window: before.window, ..settings }.in_range(state.hardware().cpu_threads);
    smriti_providers::registry::sanitize(&mut merged.engines);
    store.save_settings(&merged).map_err(text)?;
    drop(store);
    if (before.profile, before.graphics_use, before.cpu_threads) != (merged.profile, merged.graphics_use, merged.cpu_threads) {
        state.reset_engine();
    }
    Ok(merged)
}
