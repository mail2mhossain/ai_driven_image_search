//! Watching the added folders. When pictures are added, changed, moved or deleted in one,
//! the window is told once the changes have settled, and it scans that folder again: the
//! scan is what works out moves (same content at a new path), deletions and edits. A folder
//! whose root has gone (an unplugged drive) is noticed here too, and scanned when it is back.
use crate::AppState;
use notify::{EventKind, RecursiveMode, Watcher};
use smriti_core::FileKind;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::RecvTimeoutError;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager};

/// A folder is scanned after this long with no further change in it.
const QUIET: Duration = Duration::from_secs(5);
/// A folder that keeps changing (a long copy) is scanned this often all the same.
const LONGEST_WAIT: Duration = Duration::from_secs(60);
/// How often the list of folders is compared with what is watched.
const RECONCILE: Duration = Duration::from_secs(3);

/// Whether a change is one a scan would act on: a picture, a RAW file or a video by its
/// extension, or something without an extension, which is nearly always a sub-folder.
fn relevant(event: &notify::Event) -> bool {
    matches!(event.kind, EventKind::Create(_) | EventKind::Modify(_) | EventKind::Remove(_))
        && event.paths.iter().any(|p| match p.extension().and_then(|e| e.to_str()) {
            Some(ext) => FileKind::of(ext) != FileKind::Other,
            None => true,
        })
}

/// The watched folder a path lies in.
fn owner<'a>(watched: &'a HashMap<String, PathBuf>, path: &Path) -> Option<&'a String> {
    watched.iter().find(|(_, root)| path.starts_with(root)).map(|(id, _)| id)
}

/// Runs for the life of the app, on its own thread.
pub fn run(app: AppHandle) {
    let (tx, rx) = std::sync::mpsc::channel::<notify::Result<notify::Event>>();
    let mut watcher = match notify::recommended_watcher(tx) {
        Ok(w) => w,
        Err(e) => {
            crate::log::write(format!("folder watching is not available: {e}"));
            return;
        }
    };
    let mut watched: HashMap<String, PathBuf> = HashMap::new();
    let mut missing: HashMap<String, bool> = HashMap::new();
    // Folder id -> when its first and its latest unhandled change arrived.
    let mut dirty: HashMap<String, (Instant, Instant)> = HashMap::new();
    let mut reconciled: Option<Instant> = None;
    loop {
        if reconciled.is_none_or(|t| t.elapsed() >= RECONCILE) {
            reconciled = Some(Instant::now());
            let state = app.state::<AppState>();
            let (on, folders) = {
                let store = state.store.lock().unwrap();
                (store.settings().watch_folders, store.folders().unwrap_or_default())
            };
            watched.retain(|id, root| {
                let keep = on && folders.iter().any(|f| &f.id == id && !f.missing && Path::new(&f.path) == root.as_path());
                if !keep {
                    let _ = watcher.unwatch(root);
                    dirty.remove(id);
                    crate::log::write(format!("no longer watching folder {id}"));
                }
                keep
            });
            let mut list_changed = false;
            for f in &folders {
                if missing.insert(f.id.clone(), f.missing).is_some_and(|was| was != f.missing) {
                    list_changed = true;
                    crate::log::write(format!("folder {} is {}", f.id, if f.missing { "not there any more" } else { "back" }));
                    if on && !f.missing {
                        // Whatever happened to it while it was away is found by a scan.
                        dirty.insert(f.id.clone(), (Instant::now(), Instant::now()));
                    }
                }
                if on && !f.missing && !watched.contains_key(&f.id) {
                    match watcher.watch(Path::new(&f.path), RecursiveMode::Recursive) {
                        Ok(()) => {
                            watched.insert(f.id.clone(), PathBuf::from(&f.path));
                            crate::log::write(format!("watching folder {}", f.id));
                        }
                        Err(e) => crate::log::write(format!("folder {} cannot be watched: {e}", f.id)),
                    }
                }
            }
            missing.retain(|id, _| folders.iter().any(|f| &f.id == id));
            if list_changed {
                let _ = app.emit("folders-changed", ());
            }
        }
        match rx.recv_timeout(Duration::from_millis(500)) {
            Ok(Ok(event)) if relevant(&event) => {
                for id in event.paths.iter().filter_map(|p| owner(&watched, p)) {
                    let now = Instant::now();
                    dirty.entry(id.clone()).and_modify(|d| d.1 = now).or_insert((now, now));
                }
            }
            // An error here is most often the root going away: the next reconcile sees it.
            Ok(_) | Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return,
        }
        let ready: Vec<String> = dirty.iter().filter(|(_, (first, last))| last.elapsed() >= QUIET || first.elapsed() >= LONGEST_WAIT).map(|(id, _)| id.clone()).collect();
        for id in ready {
            dirty.remove(&id);
            crate::log::write(format!("folder {id} changed on disk"));
            let _ = app.emit("folder-changed", &id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_changes_a_scan_would_act_on_count() {
        let event = |kind, path: &str| notify::Event { kind, paths: vec![PathBuf::from(path)], attrs: Default::default() };
        let created = EventKind::Create(notify::event::CreateKind::Any);
        assert!(relevant(&event(created, "D:/p/a.JPG")));
        assert!(relevant(&event(created, "D:/p/clip.mov")));
        assert!(relevant(&event(EventKind::Remove(notify::event::RemoveKind::Any), "D:/p/2023")), "a sub-folder");
        assert!(!relevant(&event(created, "D:/p/notes.txt")));
        assert!(!relevant(&event(created, "D:/p/Thumbs.db")));
        assert!(!relevant(&event(EventKind::Access(notify::event::AccessKind::Any), "D:/p/a.jpg")));
        let watched = HashMap::from([("one".to_owned(), PathBuf::from("D:/p")), ("two".to_owned(), PathBuf::from("D:/q"))]);
        assert_eq!(owner(&watched, Path::new("D:/q/sub/x.png")).map(String::as_str), Some("two"));
        assert_eq!(owner(&watched, Path::new("D:/pp/x.png")), None);
    }
}
