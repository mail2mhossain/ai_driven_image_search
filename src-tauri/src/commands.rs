//! Commands the window calls. Every error crosses as a sentence the UI can show.
//! A plain command runs on the main thread and would freeze the window while it reads the
//! disk, so every command that does is marked `async` and runs on a worker thread.
use crate::{AppState, Run};
use smriti_core::roles::{Described, Describer, EngineError, EngineResult, ErrorKind, Role};
use smriti_core::{DescribePlan, FileError, Folder, FolderStats, GalleryPage, HardwareInfo, Progress, RunState, Settings};
use smriti_providers::{Consent, registry};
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

pub(crate) fn is_running(state: &AppState, id: &str) -> bool {
    state.runs.lock().unwrap().get(id).is_some_and(|r| matches!(r.progress.lock().unwrap().state, RunState::Running | RunState::Paused))
}

/// Run `f` on the folder's read connection, opening it on first use.
pub(crate) fn with_index<T>(state: &AppState, id: &str, f: impl FnOnce(&IndexDb) -> anyhow::Result<T>) -> Answer<T> {
    crate::index_commands::not_moving(state)?;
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
    crate::index_commands::not_moving(&state)?;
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
    crate::index_commands::not_moving(&state)?;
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

/// An API describer that stops when the run has spent the limit set in Settings.
struct Capped {
    inner: Box<dyn Describer>,
    /// None: the user agreed to go over the limit for this run.
    limit_usd: Option<f64>,
    spent: Mutex<f64>,
}

impl Describer for Capped {
    fn describe(&self, picture: &image::RgbImage) -> EngineResult<Described> {
        if let Some(limit) = self.limit_usd
            && *self.spent.lock().unwrap() >= limit
        {
            return Err(EngineError::new(ErrorKind::Billing, format!("This run reached the spending limit of ${limit:.2} set in Settings. The pictures described so far are kept; the next scan continues.")));
        }
        let d = self.inner.describe(picture)?;
        *self.spent.lock().unwrap() += d.usage.cost_usd;
        Ok(d)
    }
}

/// How the next scan of a folder would describe its pictures: with which engine, how many
/// are waiting and, for an API, the cost and whether sending was confirmed.
#[tauri::command(async)]
pub fn describe_plan(state: State<AppState>, id: String) -> Answer<DescribePlan> {
    let settings = state.settings();
    let choice = &settings.engines.describe;
    let stats = with_index(&state, &id, |ix| ix.stats())?;
    let pending = stats.to_describe.saturating_sub(stats.described);
    let info = registry::engine(&choice.engine);
    let model = registry::model(choice);
    let local = choice.is_local();
    let ready = if local { state.engine().is_ok_and(|e| smriti_pipeline::LocalDescriber::installed(&e)) } else { state.keys.exists(&choice.engine) };
    Ok(DescribePlan {
        enabled: settings.describe,
        engine: match (info, model) {
            (Some(e), Some(m)) if !local => format!("{}: {}", e.name, m.label),
            (_, Some(m)) => m.label.to_owned(),
            _ => choice.model.clone(),
        },
        local,
        ready,
        pending,
        confirmed: local || state.store.lock().unwrap().cloud_opt_in(&id).map_err(text)?,
        estimate_usd: model.filter(|_| !local).map_or(0.0, |m| registry::estimate(m, Role::Describe, pending)),
        limit_usd: settings.spending_limit_usd,
        retention: info.map(|e| e.retention.to_owned()).unwrap_or_default(),
    })
}

/// Record that this folder's pictures may (or may no longer) be sent to an API for describing.
#[tauri::command(async)]
pub fn confirm_sending(state: State<AppState>, id: String, confirmed: bool) -> Answer<()> {
    state.store.lock().unwrap().set_cloud_opt_in(&id, confirmed).map_err(text)
}

/// Forget a folder's captions and text, so the next scan writes them again with the engine
/// chosen now. The pictures' vectors and objects are not touched.
#[tauri::command(async)]
pub fn redescribe_folder(state: State<AppState>, id: String) -> Answer<()> {
    if is_running(&state, &id) {
        return Err("This folder is being scanned. Stop the scan first.".into());
    }
    let dir = {
        let store = state.store.lock().unwrap();
        store.folder(&id).map_err(text)?;
        store.index_dir(&id)
    };
    let _lock = smriti_store::WriterLock::acquire(&dir).map_err(text)?;
    IndexDb::open(&dir).and_then(|mut ix| ix.clear_text()).map_err(text)?;
    state.searcher.forget(&id);
    Ok(())
}

/// Start cataloguing a folder in the background. Progress arrives on the channel about ten
/// times a second; the last message has the state done, cancelled or failed.
/// `over_limit`: the user saw that describing costs more than the spending limit and agreed.
/// `auto`: the scan was started by the app itself, because the folder changed on disk. Such
/// a scan sends nothing to an API: pictures are sent only by a scan the user starts.
#[tauri::command(async)]
pub fn start_indexing(app: AppHandle, state: State<AppState>, id: String, over_limit: bool, auto: bool, on_progress: Channel<Progress>) -> Answer<()> {
    if is_running(&state, &id) {
        return Err("This folder is already being scanned.".into());
    }
    crate::index_commands::not_moving(&state)?;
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
        let report = |p: &Progress| {
            *progress.lock().unwrap() = p.clone();
            let _ = on_progress.send(p.clone());
        };
        let state = app.state::<AppState>();
        // Without the model files the run catalogues only; a later run adds the vectors.
        let engine = state.engine().ok();
        let settings = state.store.lock().unwrap().settings();
        // Describing: with the models on this PC, or with the chosen API once sending this
        // folder's pictures was confirmed. Never one in place of the other.
        let local = engine.as_ref().filter(|e| settings.describe && settings.engines.describe.is_local() && smriti_pipeline::LocalDescriber::installed(e)).map(|e| smriti_pipeline::LocalDescriber::new(e, smriti_inference::Priority::Indexing));
        let confirmed = state.store.lock().unwrap().cloud_opt_in(&id).unwrap_or(false);
        let mut api_problem = None;
        crate::log::write(format!("scan of folder {id} started{}", if auto { " (by the app itself)" } else { "" }));
        let api: Option<Capped> = if auto {
            None
        } else if settings.describe && !settings.engines.describe.is_local() && confirmed {
            match crate::engine_commands::router(&app).describer(Consent::Folder { confirmed }) {
                Ok(d) => d.map(|inner| Capped { inner, limit_usd: (!over_limit).then_some(settings.spending_limit_usd), spent: Mutex::new(0.0) }),
                Err(e) => {
                    api_problem = Some(e.message);
                    None
                }
            }
        } else {
            None
        };
        let describer: Option<&dyn Describer> = local.as_ref().map(|d| d as &dyn Describer).or(api.as_ref().map(|d| d as &dyn Describer));
        let options = smriti_pipeline::Options { geocoder: state.geocoder(), engine: engine.as_ref(), max_objects: settings.max_objects as usize, drop_gps: !settings.store_gps, describer };
        let mut report = |p: &Progress| {
            // The scan itself went well; say why nothing was described.
            let mut p = p.clone();
            if p.state == RunState::Done && p.message.is_none() {
                p.message = api_problem.clone();
            }
            report(&p)
        };
        let outcome = smriti_pipeline::index_folder(&id, Path::new(&folder.path), &index_dir, &options, &control, &mut report);
        match &outcome {
            Ok(p) => crate::log::write(format!(
                "scan of folder {id} ended: {:?}; found {}, new {}, moved or copied {}, unreadable {}; vectors {} of {}, objects {} of {}, described {} of {}{}",
                p.state, p.found, p.added, p.linked, p.errors, p.vectors_done, p.vectors_total, p.objects_done, p.objects_total, p.text_done, p.text_total,
                p.message.as_ref().map(|m| format!("; note: {m}")).unwrap_or_default()
            )),
            Err(e) => crate::log::write(format!("scan of folder {id} failed: {e:#}")),
        }
        match outcome {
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
pub fn similar_sets(state: State<AppState>, id: String, offset: u32, limit: u32) -> Answer<smriti_core::SimilarPage> {
    with_index(&state, &id, |ix| ix.similar_sets(offset, limit.min(200)))
}

/// One page of a folder's pictures, newest first.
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

/// Show the folder that holds the app's log in the system file manager.
#[tauri::command(async)]
pub fn open_log_folder(state: State<AppState>) -> Answer<()> {
    let dir = crate::log::dir(&state.data_dir);
    std::fs::create_dir_all(&dir).map_err(text)?;
    tauri_plugin_opener::open_path(dir, None::<&str>).map_err(text)
}

/// The terms of use and the list of components and their licences, as shipped.
#[tauri::command]
pub fn licence_texts() -> (String, String) {
    (include_str!("../../LICENSE.txt").to_owned(), include_str!("../../THIRD-PARTY-NOTICES.txt").to_owned())
}

/// Where the model files are kept, and "environment" when the SMRITI_MODELS_DIR variable
/// decides it (the setting is then not used), "chosen" for a folder set in Settings, or
/// "own" for the app's own folder. Last, where that own folder is.
#[tauri::command]
pub fn models_folder(state: State<AppState>) -> (String, String, String) {
    let how = if std::env::var_os("SMRITI_MODELS_DIR").is_some() {
        "environment"
    } else if state.settings().models_folder.is_some() {
        "chosen"
    } else {
        "own"
    };
    (state.models_dir().display().to_string(), how.to_owned(), state.data_dir.join("models").display().to_string())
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
    // Where the indexes are changes only by moving them.
    merged.indexes_folder = before.indexes_folder.clone();
    merged.models_folder = merged.models_folder.map(|f| f.trim().to_owned()).filter(|f| !f.is_empty());
    let moved = before.models_folder != merged.models_folder;
    if moved {
        if let Some(folder) = &merged.models_folder
            && !std::path::Path::new(folder).is_dir()
        {
            return Err(format!("{folder} is not a folder on this PC."));
        }
        // The lock on the store is given back while the runs are looked at, and taken again.
        drop(store);
        crate::engine_commands::busy(&state)?;
        let store = state.store.lock().unwrap();
        store.save_settings(&merged).map_err(text)?;
        drop(store);
        state.reset_engine();
        crate::log::write(format!("models folder: {}", state.models_dir().display()));
        return Ok(merged);
    }
    store.save_settings(&merged).map_err(text)?;
    drop(store);
    if (before.profile, before.graphics_use, before.cpu_threads) != (merged.profile, merged.graphics_use, merged.cpu_threads) {
        state.reset_engine();
    }
    Ok(merged)
}
