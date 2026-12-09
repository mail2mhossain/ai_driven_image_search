//! The Smriti desktop app. This crate is thin: state, commands and window handling. The work
//! is in the `store` and `pipeline` crates, which the command-line tool drives the same way.
#![cfg_attr(all(not(debug_assertions), target_os = "windows"), windows_subsystem = "windows")]

mod commands;

use smriti_core::{HardwareInfo, Progress, WindowState};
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

pub struct AppState {
    pub store: Mutex<AppStore>,
    /// One read connection per folder, opened on first use and closed before its index is deleted.
    pub indexes: Mutex<HashMap<String, IndexDb>>,
    pub runs: Mutex<HashMap<String, Run>>,
    pub hardware: OnceLock<HardwareInfo>,
    /// Folder holding the ONNX Runtime library in an installed build.
    pub resource_dir: Option<PathBuf>,
    /// The offline place table, loaded the first time a scan needs it. None: no table found.
    pub geocoder: OnceLock<Option<smriti_pipeline::geocode::Geocoder>>,
    /// Told each time the main window is moved or resized.
    pub window_changed: std::sync::mpsc::Sender<()>,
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
                note,
                heic_hint: smriti_platform::heic_codec_hint().to_owned(),
            }
        })
    }
}

impl AppState {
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
        commands::pause_indexing,
        commands::cancel_indexing,
        commands::indexing_status,
        commands::gallery_page,
        commands::reveal_in_explorer,
        commands::open_korpustech,
        commands::hardware_info,
        commands::get_settings,
        commands::set_settings,
    ])
}

fn main() {
    let builder = specta_builder();
    #[cfg(debug_assertions)]
    builder.export(specta_typescript::Typescript::default(), "../ui/src/bindings.ts").expect("export the TypeScript bindings");

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .invoke_handler(builder.invoke_handler())
        .setup(|app| {
            let data_dir = smriti_platform::data_dir()?;
            let store = AppStore::open(&data_dir)?;
            // The webview may load thumbnails and the pictures of added folders, nothing else.
            let scope = app.asset_protocol_scope();
            scope.allow_directory(data_dir.join("indexes"), true)?;
            for folder in store.folders()? {
                let _ = scope.allow_directory(&folder.path, true);
            }
            let saved = store.settings().window;
            let (window_changed, changes) = std::sync::mpsc::channel();
            app.manage(AppState {
                store: Mutex::new(store),
                indexes: Mutex::new(HashMap::new()),
                runs: Mutex::new(HashMap::new()),
                hardware: OnceLock::new(),
                resource_dir: app.path().resource_dir().ok(),
                window_changed,
                geocoder: OnceLock::new(),
            });
            // The window opens maximized. If the user left it at another size, that size returns.
            if let (Some(w), Some(window)) = (saved.filter(|w| !w.maximized), app.get_webview_window("main")) {
                let _ = window.unmaximize();
                let _ = window.set_size(tauri::PhysicalSize::new(w.width.max(400), w.height.max(300)));
                let _ = window.set_position(tauri::PhysicalPosition::new(w.x, w.y));
            }
            let handle = app.handle().clone();
            std::thread::spawn(move || {
                handle.state::<AppState>().hardware();
            });
            let handle = app.handle().clone();
            std::thread::spawn(move || remember_window(handle, changes));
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
