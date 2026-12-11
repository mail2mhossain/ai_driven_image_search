//! The Smriti desktop app. This crate is thin: state, commands and window handling. The work
//! is in the `store` and `pipeline` crates, which the command-line tool drives the same way.
#![cfg_attr(all(not(debug_assertions), target_os = "windows"), windows_subsystem = "windows")]

mod commands;
mod engine_commands;
mod index_commands;
mod log;
mod search_commands;
mod space_commands;
mod watch;

use smriti_core::{DownloadProgress, HardwareInfo, Profile, Progress, WindowState};
use smriti_inference::{Engine, EngineConfig, Kind};
use smriti_pipeline::Control;
use smriti_store::{AppStore, IndexDb};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use tauri::Manager;

/// A cataloguing run, running or finished, of one folder.
pub struct Run {
    pub control: Arc<Control>,
    pub progress: Arc<Mutex<Progress>>,
}

/// Boxes by folder, picture and phrase.
pub type Pointed = HashMap<(String, u32, String), Vec<Vec<f32>>>;

pub struct AppState {
    pub store: Mutex<AppStore>,
    /// One read connection per folder, opened on first use and closed before its index is deleted.
    pub indexes: Mutex<HashMap<String, IndexDb>>,
    pub runs: Mutex<HashMap<String, Run>>,
    /// True while the indexes are being moved to another folder: none is opened meanwhile.
    pub moving: std::sync::atomic::AtomicBool,
    pub move_cancel: std::sync::atomic::AtomicBool,
    pub hardware: OnceLock<HardwareInfo>,
    /// Folder holding the ONNX Runtime library in an installed build.
    pub resource_dir: Option<PathBuf>,
    /// The offline place table, loaded the first time a scan needs it. None: no table found.
    pub geocoder: OnceLock<Option<smriti_pipeline::geocode::Geocoder>>,
    /// Told each time the main window is moved or resized.
    pub window_changed: std::sync::mpsc::Sender<()>,
    pub data_dir: PathBuf,
    /// The model threads, started at first need and replaced when the profile or the
    /// graphics setting changes.
    pub engine: Mutex<Option<Engine>>,
    pub searcher: smriti_search::Searcher,
    pub download: Mutex<Option<Arc<Download>>>,
    /// The last query picture, decoded: moving the slider searches again without reading it again.
    pub query_picture: Mutex<Option<(String, Arc<image::RgbImage>)>>,
    /// Boxes already pointed out, by folder, picture and phrase.
    pub pointed: Mutex<Pointed>,
    /// API keys, in the operating system's credential store.
    pub keys: Arc<dyn smriti_providers::KeyStore>,
    pub http: Arc<smriti_providers::Http>,
}

/// A model download, running or finished.
pub struct Download {
    pub cancel: std::sync::atomic::AtomicBool,
    pub progress: Mutex<DownloadProgress>,
}

impl AppState {
    /// The start-up check: which graphics cards there are and whether the bundled runtime
    /// carries its GPU provider. Done once and kept for the session.
    pub fn hardware(&self) -> &HardwareInfo {
        self.hardware.get_or_init(|| {
            let cards = smriti_platform::graphics_cards();
            let library = runtime_library(self.resource_dir.as_deref());
            let (gpu_provider, note) = match &library {
                None => (None, Some(format!("{} was not found, so the graphics card check could not finish.", smriti_platform::RUNTIME_LIBRARY))),
                Some(path) => match smriti_inference::gpu_provider_present(path) {
                    Ok(present) => (Some(present), None),
                    Err(e) => (None, Some(format!("{e:#}"))),
                },
            };
            HardwareInfo {
                auto_uses_gpu: !cards.is_empty() && gpu_provider == Some(true),
                cards,
                gpu_provider,
                gpu_provider_name: smriti_platform::GPU_PROVIDER_NAME.to_owned(),
                cpu_threads: std::thread::available_parallelism().map(|n| n.get() as u32).unwrap_or(1),
                memory_mb: smriti_platform::memory_mb(),
                note,
                heic_hint: smriti_platform::heic_codec_hint().to_owned(),
            }
        })
    }
}

impl AppState {
    /// Standard where a graphics card with 3 GB or more can be used and the PC has 12 GB of
    /// memory, light elsewhere: on the processor the standard picture encoder takes over a
    /// second a picture, and the standard query encoder alone needs 4.6 GB of memory.
    pub fn proposed_profile(&self) -> Profile {
        let h = self.hardware();
        // A PC sold with 12 GB reports a little less; memory that could not be read does not count against it.
        let memory = h.memory_mb == 0 || h.memory_mb >= 11_000;
        if h.auto_uses_gpu && memory && h.cards.first().is_some_and(|c| c.dedicated_mb >= 3000) { Profile::Standard } else { Profile::Light }
    }

    /// The settings, with any engine choice this version does not know put back to its default.
    pub fn settings(&self) -> smriti_core::Settings {
        let mut settings = self.store.lock().unwrap().settings();
        smriti_providers::registry::sanitize(&mut settings.engines);
        settings
    }

    pub fn profile(&self) -> Profile {
        self.store.lock().unwrap().settings().profile.unwrap_or_else(|| self.proposed_profile())
    }

    pub fn models_dir(&self) -> PathBuf {
        // A folder chosen in Settings, Models, unless the environment names one.
        if std::env::var_os("SMRITI_MODELS_DIR").is_none()
            && let Some(chosen) = self.store.lock().unwrap().settings().models_folder.filter(|f| !f.trim().is_empty())
        {
            return PathBuf::from(chosen);
        }
        // Run from source, the models already in the repository's `models` folder are used
        // when nothing says otherwise and the data folder has none of its own.
        #[cfg(debug_assertions)]
        if std::env::var_os("SMRITI_MODELS_DIR").is_none() && !self.data_dir.join("models").is_dir() {
            let here = Path::new(env!("CARGO_MANIFEST_DIR")).join("../models");
            if here.is_dir() {
                return here;
            }
        }
        smriti_inference::manifest::models_dir(&self.data_dir)
    }

    pub fn engine(&self) -> anyhow::Result<Engine> {
        let mut slot = self.engine.lock().unwrap();
        if let Some(engine) = slot.as_ref() {
            return Ok(engine.clone());
        }
        let hardware = self.hardware();
        let settings = self.store.lock().unwrap().settings();
        let library = runtime_library(self.resource_dir.as_deref()).ok_or_else(|| anyhow::anyhow!("{} was not found beside the app.", smriti_platform::RUNTIME_LIBRARY))?;
        let engine = Engine::start(EngineConfig {
            runtime_library: library,
            models_dir: self.models_dir(),
            profile: settings.profile.unwrap_or_else(|| self.proposed_profile()),
            use_gpu: settings.graphics_use == smriti_core::GraphicsUse::Auto && hardware.auto_uses_gpu,
            adapter: hardware.cards.first().map(|c| c.name.clone()).unwrap_or_default(),
            self_test_file: self.data_dir.join("selftest.json"),
            cpu_threads: settings.cpu_threads as usize,
        });
        *slot = Some(engine.clone());
        Ok(engine)
    }

    /// Forget the model threads; the next use starts new ones with the current settings.
    /// A run that is using the old ones keeps them until it ends.
    pub fn reset_engine(&self) {
        *self.engine.lock().unwrap() = None;
    }

    pub fn geocoder(&self) -> Option<&smriti_pipeline::geocode::Geocoder> {
        self.geocoder
            .get_or_init(|| {
                let mut dirs: Vec<PathBuf> = self.resource_dir.iter().cloned().collect();
                dirs.extend(std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)));
                #[cfg(debug_assertions)]
                dirs.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../third_party/geonames"));
                smriti_pipeline::geocode::Geocoder::load(&smriti_pipeline::geocode::find_table(&dirs)?).ok()
            })
            .as_ref()
    }
}

/// The runtime library: beside the installed app, or, in a development build, the copy under
/// `third_party` (or wherever `SMRITI_ORT_DLL` points).
fn runtime_library(resource_dir: Option<&Path>) -> Option<PathBuf> {
    let name = smriti_platform::RUNTIME_LIBRARY;
    let mut places: Vec<PathBuf> = Vec::new();
    places.extend(std::env::var_os("SMRITI_ORT_DLL").map(PathBuf::from));
    places.extend(resource_dir.map(|d| d.join(name)));
    places.extend(std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.join(name))));
    #[cfg(debug_assertions)]
    places.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../third_party/onnxruntime-directml").join(name));
    places.into_iter().find(|p| p.is_file())
}

/// Keep the main window's place and size in the settings, so the next launch opens the same
/// way. Runs on its own thread and waits for the window to settle before each save.
fn remember_window(app: tauri::AppHandle, changes: std::sync::mpsc::Receiver<()>) {
    while changes.recv().is_ok() {
        while changes.recv_timeout(std::time::Duration::from_millis(400)).is_ok() {}
        let Some(window) = app.get_webview_window("main") else { return };
        let (Ok(maximized), Ok(pos), Ok(size)) = (window.is_maximized(), window.outer_position(), window.inner_size()) else { continue };
        if window.is_minimized().unwrap_or(true) || size.width == 0 {
            continue;
        }
        let state = app.state::<AppState>();
        let store = state.store.lock().unwrap();
        let mut settings = store.settings();
        // While maximized, keep the size the window had before, for the day it is restored.
        let before = settings.window.filter(|_| maximized);
        let now = WindowState {
            maximized,
            x: before.map_or(pos.x, |p| p.x),
            y: before.map_or(pos.y, |p| p.y),
            width: before.map_or(size.width, |p| p.width),
            height: before.map_or(size.height, |p| p.height),
        };
        if settings.window != Some(now) {
            settings.window = Some(now);
            let _ = store.save_settings(&settings);
        }
    }
}

fn specta_builder() -> tauri_specta::Builder<tauri::Wry> {
    tauri_specta::Builder::<tauri::Wry>::new().commands(tauri_specta::collect_commands![
        commands::list_folders,
        commands::add_folder,
        commands::remove_folder,
        commands::relocate_folder,
        commands::folder_stats,
        commands::folder_errors,
        commands::start_indexing,
        commands::describe_plan,
        commands::confirm_sending,
        commands::redescribe_folder,
        commands::pause_indexing,
        commands::cancel_indexing,
        commands::indexing_status,
        commands::gallery_page,
        commands::similar_sets,
        commands::reveal_in_explorer,
        commands::open_korpustech,
        commands::open_log_folder,
        commands::licence_texts,
        commands::models_folder,
        index_commands::indexes_folder,
        index_commands::plan_indexes_move,
        index_commands::move_indexes,
        index_commands::cancel_indexes_move,
        commands::hardware_info,
        commands::get_settings,
        commands::set_settings,
        search_commands::models_status,
        search_commands::download_models,
        search_commands::cancel_download,
        search_commands::search_text,
        search_commands::facets,
        search_commands::point_at,
        search_commands::events,
        search_commands::rerank,
        space_commands::spaces,
        space_commands::build_space,
        space_commands::delete_space,
        search_commands::open_query_picture,
        search_commands::search_image,
        engine_commands::engine_options,
        engine_commands::api_status,
        engine_commands::save_api_key,
        engine_commands::delete_api_key,
        engine_commands::test_api_key,
        engine_commands::usage_report,
        engine_commands::estimate_run,
        engine_commands::verify_models,
        engine_commands::delete_models,
    ])
}

fn main() {
    let builder = specta_builder();
    #[cfg(debug_assertions)]
    builder.export(specta_typescript::Typescript::default(), "../ui/src/bindings.ts").expect("export the TypeScript bindings");

    tauri::Builder::default()
        // One running copy: two would write the same indexes and settings. A second start
        // ends at once and brings the window of the first to the front. Registered first, as
        // the plugin asks.
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.unminimize();
                let _ = window.show();
                let _ = window.set_focus();
            }
            log::write("a second start was turned away: Smriti is already running");
        }))
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .invoke_handler(builder.invoke_handler())
        .setup(|app| {
            let data_dir = smriti_platform::data_dir()?;
            log::init(&data_dir);
            log::write(format!("Smriti {} started", app.package_info().version));
            // A crash leaves its reason in the log, where the user can find it.
            let earlier = std::panic::take_hook();
            std::panic::set_hook(Box::new(move |info| {
                log::write(format!("the app stopped unexpectedly: {info}"));
                earlier(info);
            }));
            let store = AppStore::open(&data_dir)?;
            // The webview may load thumbnails and the pictures of added folders, nothing else.
            let scope = app.asset_protocol_scope();
            scope.allow_directory(data_dir.join("indexes"), true)?;
            let _ = scope.allow_directory(store.indexes_root(), true);
            std::fs::create_dir_all(data_dir.join("cache"))?;
            scope.allow_directory(data_dir.join("cache"), false)?;
            for folder in store.folders()? {
                let _ = scope.allow_directory(&folder.path, true);
            }
            let saved = store.settings().window;
            let (window_changed, changes) = std::sync::mpsc::channel();
            app.manage(AppState {
                store: Mutex::new(store),
                indexes: Mutex::new(HashMap::new()),
                runs: Mutex::new(HashMap::new()),
                moving: Default::default(),
                move_cancel: Default::default(),
                hardware: OnceLock::new(),
                resource_dir: app.path().resource_dir().ok(),
                window_changed,
                geocoder: OnceLock::new(),
                data_dir,
                engine: Mutex::new(None),
                searcher: smriti_search::Searcher::default(),
                download: Mutex::new(None),
                query_picture: Mutex::new(None),
                pointed: Mutex::new(HashMap::new()),
                keys: Arc::new(smriti_providers::CredentialStore::new()),
                http: Arc::new(smriti_providers::Http::default()),
            });
            // The window opens maximized. If the user left it at another size, that size returns.
            if let (Some(w), Some(window)) = (saved.filter(|w| !w.maximized), app.get_webview_window("main")) {
                let _ = window.unmaximize();
                let _ = window.set_size(tauri::PhysicalSize::new(w.width.max(400), w.height.max(300)));
                let _ = window.set_position(tauri::PhysicalPosition::new(w.x, w.y));
            }
            let handle = app.handle().clone();
            std::thread::spawn(move || {
                let state = handle.state::<AppState>();
                let h = state.hardware();
                log::write(format!(
                    "graphics cards: {}; {} {}; profile {}; {} processor threads; {} MB of memory",
                    if h.cards.is_empty() { "none".to_owned() } else { h.cards.iter().map(|c| format!("{} ({} MB)", c.name, c.dedicated_mb)).collect::<Vec<_>>().join(", ") },
                    h.gpu_provider_name,
                    match h.gpu_provider {
                        Some(true) => "available",
                        Some(false) => "not available",
                        None => "not checked",
                    },
                    state.profile().name(),
                    h.cpu_threads,
                    h.memory_mb
                ));
                // The query encoder is the slow one to load (most of a minute from a hard
                // disk), so it starts loading now and the first search does not wait for it.
                if let Ok(engine) = state.engine()
                    && engine.files_installed(&[Kind::SemText])
                {
                    engine.preload(Kind::SemText);
                }
            });
            let handle = app.handle().clone();
            std::thread::spawn(move || remember_window(handle, changes));
            let handle = app.handle().clone();
            std::thread::spawn(move || watch::run(handle));
            Ok(())
        })
        .on_window_event(|window, event| {
            // Only a note that something changed: asking the window for its size from inside
            // its own event callback deadlocks on Windows.
            if matches!(event, tauri::WindowEvent::Resized(_) | tauri::WindowEvent::Moved(_)) {
                let _ = window.state::<AppState>().window_changed.send(());
            }
        })
        .run(tauri::generate_context!())
        .expect("Smriti failed to start");
}

#[cfg(test)]
mod tests {
    /// `cargo test -p smriti export_bindings` rewrites `ui/src/bindings.ts` without opening the app.
    #[test]
    fn export_bindings() {
        super::specta_builder().export(specta_typescript::Typescript::default(), "../ui/src/bindings.ts").expect("export the TypeScript bindings");
    }
}
