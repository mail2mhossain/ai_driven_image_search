//! Cataloguing a folder: scan, guard, decode, write. Stages are threads joined by bounded
//! channels, with one writer. No model runs here yet (Phase 2 adds the embedding stages).
pub mod decode;
pub mod geocode;

use anyhow::Result;
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, bounded};
use decode::{DecodeError, Decoded};
use smriti_core::{FileKind, PIPELINE_VERSION, Progress, RunState, SkippedCount, near_duplicate};
use smriti_store::{IndexDb, KnownFile, NewAsset, WriterLock, thumb_path};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Pause and cancel switches, shared with whoever started the run.
#[derive(Default)]
pub struct Control {
    cancel: AtomicBool,
    pause: AtomicBool,
}

impl Control {
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
    pub fn set_paused(&self, paused: bool) {
        self.pause.store(paused, Ordering::Relaxed);
    }
    pub fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
    pub fn paused(&self) -> bool {
        self.pause.load(Ordering::Relaxed)
    }
    /// Block while paused. False when the run is cancelled.
    fn proceed(&self) -> bool {
        while self.paused() && !self.cancelled() {
            std::thread::sleep(Duration::from_millis(50));
        }
        !self.cancelled()
    }
}

struct Job {
    rel: String,
    abs: PathBuf,
    size: i64,
    mtime: i64,
    kind: FileKind,
}

enum Out {
    /// An image file was found by the walk.
    Found,
    /// A file that is counted and not decoded: "raw" or "video".
    Skipped(&'static str),
    Unchanged { rel: String, was_missing: bool },
    /// Known content at this path. `asset` is None while that content is still being decoded
    /// by another worker in this run.
    Link { rel: String, size: i64, mtime: i64, hash: String, asset: Option<i64> },
    New { rel: String, size: i64, mtime: i64, hash: String, result: std::result::Result<Box<Decoded>, String> },
    CodecMissing { rel: String },
    /// The file could not be read at all: nothing is recorded, a later scan tries again.
    Unreadable { rel: String, message: String },
    ScanFinished,
}

/// Catalogue `root` into the index at `index_dir`. Returns when the run is done or cancelled;
/// `on_progress` is called about ten times a second and once at the end. A cancelled or
/// crashed run leaves every asset either complete or absent, and the next run resumes.
/// With a `geocoder`, new pictures that carry coordinates get a place, and so do earlier ones
/// that were catalogued without it.
pub fn index_folder(folder_id: &str, root: &Path, index_dir: &Path, geocoder: Option<&geocode::Geocoder>, control: &Control, on_progress: &mut dyn FnMut(&Progress)) -> Result<Progress> {
    anyhow::ensure!(root.is_dir(), "the folder {} is not there", root.display());
    let _lock = WriterLock::acquire(index_dir)?;
    let mut ix = IndexDb::open(index_dir)?;
    let known = Arc::new(ix.known_files()?);
    // file hash -> asset id; None while the content is being decoded in this run.
    let hashes: Arc<Mutex<HashMap<String, Option<i64>>>> = Arc::new(Mutex::new(ix.known_hashes()?.into_iter().map(|(h, id)| (h, Some(id))).collect()));
    let mut phashes = ix.phashes(PIPELINE_VERSION)?;
    let place_of = |lat: f64, lon: f64| geocoder.and_then(|g| g.lookup(lat, lon)).map(|p| ((p.city.clone(), p.region.clone(), p.country.clone()), p.search_text()));
    if geocoder.is_some() {
        let late: Vec<_> = ix.without_place()?.into_iter().filter_map(|(id, lat, lon)| place_of(lat, lon).map(|(place, search)| (id, place, search))).collect();
        ix.set_places(&late)?;
    }

    let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2).saturating_sub(1).max(1);
    let (job_tx, job_rx) = bounded::<Job>(workers * 4);
    let (out_tx, out_rx) = bounded::<Out>(256);
    let mut progress = Progress::new(folder_id);
    progress.state = RunState::Running;
    progress.scanning = true;
    on_progress(&progress);

    std::thread::scope(|scope| -> Result<()> {
        {
            let (known, out_tx) = (known.clone(), out_tx.clone());
            scope.spawn(move || scan(root, &known, control, job_tx, out_tx));
        }
        for _ in 0..workers {
            let (job_rx, out_tx, hashes) = (job_rx.clone(), out_tx.clone(), hashes.clone());
            scope.spawn(move || work(index_dir, control, job_rx, out_tx, &hashes));
        }
        drop((job_rx, out_tx));

        let mut seen: HashSet<String> = HashSet::new();
        let mut reappeared: Vec<String> = Vec::new();
        let mut waiting: Vec<(String, i64, i64, String)> = Vec::new();
        let mut written: HashMap<String, i64> = HashMap::new();
        let mut skipped: HashMap<&'static str, u32> = HashMap::new();
        let mut last = Instant::now();
        let mut failure: Option<anyhow::Error> = None;
        let mut thumb_bytes = 0u64;
        loop {
            let msg = match out_rx.recv_timeout(Duration::from_millis(200)) {
                Ok(m) => Some(m),
                Err(RecvTimeoutError::Timeout) => None,
                Err(RecvTimeoutError::Disconnected) => break,
            };
            let step = (|| -> Result<()> {
                match msg {
                    None => {}
                    Some(Out::Found) => progress.found += 1,
                    Some(Out::Skipped(kind)) => *skipped.entry(kind).or_default() += 1,
                    Some(Out::ScanFinished) => progress.scanning = false,
                    Some(Out::Unchanged { rel, was_missing }) => {
                        progress.unchanged += 1;
                        if was_missing {
                            reappeared.push(rel.clone());
                        }
                        seen.insert(rel);
                    }
                    Some(Out::Link { rel, size, mtime, hash, asset }) => {
                        progress.linked += 1;
                        match asset.or_else(|| written.get(&hash).copied()) {
                            Some(id) => ix.link_file(&rel, size, mtime, id)?,
                            None => waiting.push((rel.clone(), size, mtime, hash)),
                        }
                        seen.insert(rel);
                    }
                    Some(Out::CodecMissing { rel }) => {
                        *skipped.entry("heic").or_default() += 1;
                        progress.found = progress.found.saturating_sub(1);
                        seen.insert(rel);
                    }
                    Some(Out::Unreadable { rel, message }) => {
                        progress.errors += 1;
                        progress.message = Some(format!("{rel}: {message}"));
                        seen.insert(rel);
                    }
                    Some(Out::New { rel, size, mtime, hash, result }) => {
                        let mut asset = NewAsset { file_hash: hash.clone(), ..Default::default() };
                        match result {
                            Ok(d) => {
                                let shape = d.width as f32 / d.height as f32;
                                asset.canonical_asset_id = phashes.iter().find(|(_, p, s)| near_duplicate((*p, *s), (d.phash, shape))).map(|(id, ..)| *id);
                                asset.phash = Some(d.phash);
                                thumb_bytes += d.thumb_jpeg.len() as u64;
                                asset.width = Some(d.width);
                                asset.height = Some(d.height);
                                asset.orientation = d.orientation;
                                asset.taken_at = d.taken_at;
                                asset.camera_make = d.camera_make;
                                asset.camera_model = d.camera_model;
                                asset.gps = d.gps;
                                if let Some((place, search)) = d.gps.and_then(|(lat, lon, _)| place_of(lat, lon)) {
                                    asset.place = Some(place);
                                    asset.place_search = Some(search);
                                }
                                progress.added += 1;
                            }
                            Err(message) => {
                                asset.error = Some(message);
                                progress.errors += 1;
                            }
                        }
                        let id = ix.add_asset(&asset, PIPELINE_VERSION, &rel, size, mtime)?;
                        if let (Some(p), Some(w), Some(h), None) = (asset.phash, asset.width, asset.height, asset.canonical_asset_id) {
                            phashes.push((id, p, w as f32 / h as f32));
                        }
                        hashes.lock().unwrap().insert(hash.clone(), Some(id));
                        written.insert(hash, id);
                        seen.insert(rel);
                    }
                }
                Ok(())
            })();
            if let Err(e) = step {
                // A write failed (disk full, database gone): stop the run, keep what is written.
                control.cancel();
                failure.get_or_insert(e);
            }
            progress.done = progress.unchanged + progress.linked + progress.added + progress.errors;
            progress.state = if control.cancelled() { RunState::Cancelled } else if control.paused() { RunState::Paused } else { RunState::Running };
            if last.elapsed() >= Duration::from_millis(100) {
                on_progress(&progress);
                last = Instant::now();
            }
        }
        ix.add_thumb_bytes(thumb_bytes)?;
        if let Some(e) = failure {
            return Err(e);
        }
        for (rel, size, mtime, hash) in waiting {
            if let Some(&id) = written.get(&hash) {
                ix.link_file(&rel, size, mtime, id)?;
            }
        }
        if !control.cancelled() {
            // Only a walk that ran to its end can say which files are gone.
            let gone: Vec<String> = known.iter().filter(|(rel, f)| !f.missing && !seen.contains(*rel)).map(|(rel, _)| rel.clone()).collect();
            ix.set_missing(&gone, &reappeared)?;
            let mut counts: Vec<SkippedCount> = skipped.iter().map(|(k, &count)| SkippedCount { kind: (*k).to_owned(), count }).collect();
            counts.sort_by(|a, b| a.kind.cmp(&b.kind));
            ix.set_skipped(&counts)?;
        }
        Ok(())
    })
    .inspect_err(|e| {
        progress.state = RunState::Failed;
        progress.message = Some(format!("{e:#}"));
        on_progress(&progress);
    })?;

    progress.scanning = false;
    progress.state = if control.cancelled() { RunState::Cancelled } else { RunState::Done };
    on_progress(&progress);
    Ok(progress)
}

/// Walk the folder. Level one of the guard: a file with the path, size and time of the last
/// run is passed over without being opened.
fn scan(root: &Path, known: &HashMap<String, KnownFile>, control: &Control, jobs: Sender<Job>, out: Sender<Out>) {
    for entry in walkdir::WalkDir::new(root).follow_links(false).into_iter().filter_map(|e| e.ok()) {
        if !control.proceed() {
            return;
        }
        if !entry.file_type().is_file() {
            continue;
        }
        let kind = FileKind::of(entry.path().extension().and_then(|e| e.to_str()).unwrap_or(""));
        let message = match kind {
            FileKind::Other => continue,
            FileKind::Raw => Out::Skipped("raw"),
            FileKind::Video => Out::Skipped("video"),
            _ => Out::Found,
        };
        if out.send(message).is_err() {
            return;
        }
        if !kind.is_image() {
            continue;
        }
        let Ok(rel_path) = entry.path().strip_prefix(root) else { continue };
        let rel = rel_path.components().map(|c| c.as_os_str().to_string_lossy()).collect::<Vec<_>>().join("/");
        let (size, mtime) = match entry.metadata() {
            Ok(m) => (m.len() as i64, mtime_seconds(&m)),
            Err(e) => {
                let _ = out.send(Out::Unreadable { rel, message: e.to_string() });
                continue;
            }
        };
        let sent = match known.get(&rel) {
            Some(k) if k.size == size && k.mtime == mtime && k.asset_id.is_some() => out.send(Out::Unchanged { rel, was_missing: k.missing }).is_ok(),
            _ => jobs.send(Job { rel, abs: entry.into_path(), size, mtime, kind }).is_ok(),
        };
        if !sent {
            return;
        }
    }
    let _ = out.send(Out::ScanFinished);
}

fn mtime_seconds(m: &std::fs::Metadata) -> i64 {
    match m.modified().map(|t| t.duration_since(std::time::UNIX_EPOCH)) {
        Ok(Ok(d)) => d.as_secs() as i64,
        Ok(Err(before)) => -(before.duration().as_secs() as i64),
        Err(_) => 0,
    }
}

/// Levels two and three of the guard, for one file at a time: hash the bytes, and decode only
/// content that no asset has yet.
fn work(index_dir: &Path, control: &Control, jobs: Receiver<Job>, out: Sender<Out>, hashes: &Mutex<HashMap<String, Option<i64>>>) {
    for job in jobs {
        if !control.proceed() {
            // Drain the queue so the scanner is never left blocked on a full channel.
            continue;
        }
        let Job { rel, abs, size, mtime, kind } = job;
        let bytes = match std::fs::read(&abs) {
            Ok(b) => b,
            Err(e) => {
                let _ = out.send(Out::Unreadable { rel, message: e.to_string() });
                continue;
            }
        };
        let hash = blake3::hash(&bytes).to_hex().to_string();
        let claimed = {
            let mut map = hashes.lock().unwrap();
            match map.get(&hash) {
                Some(asset) => Some(*asset),
                None => {
                    map.insert(hash.clone(), None);
                    None
                }
            }
        };
        let message = match claimed {
            Some(asset) => Out::Link { rel, size, mtime, hash, asset },
            None => match decode::decode(&bytes, &abs, kind).and_then(|d| write_thumb(index_dir, &hash, &d).map(|_| d)) {
                Ok(d) => Out::New { rel, size, mtime, hash, result: Ok(Box::new(d)) },
                Err(DecodeError::Failed(message)) => Out::New { rel, size, mtime, hash, result: Err(message) },
                Err(DecodeError::CodecMissing) => {
                    hashes.lock().unwrap().remove(&hash);
                    Out::CodecMissing { rel }
                }
            },
        };
        if out.send(message).is_err() {
            return;
        }
    }
}

fn write_thumb(index_dir: &Path, hash: &str, d: &Decoded) -> std::result::Result<(), DecodeError> {
    let path = thumb_path(index_dir, hash);
    let io = |e: std::io::Error| DecodeError::Failed(format!("thumbnail not written: {e}"));
    std::fs::create_dir_all(path.parent().unwrap()).map_err(io)?;
    std::fs::write(&path, &d.thumb_jpeg).map_err(io)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_jpeg(path: &Path, seed: u32) {
        let img = image::RgbImage::from_fn(96, 64, |x, y| image::Rgb([((x * seed) % 256) as u8, ((y * (seed + 3)) % 256) as u8, ((x + y) * seed % 256) as u8]));
        let mut out = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 90).encode_image(&img).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, out).unwrap();
    }

    fn run(root: &Path, index: &Path) -> Progress {
        index_folder("t", root, index, None, &Control::default(), &mut |_| {}).unwrap()
    }

    #[test]
    fn second_run_skips_and_a_renamed_file_is_not_decoded_again() {
        let tmp = tempfile::tempdir().unwrap();
        let (root, index) = (tmp.path().join("ছবি"), tmp.path().join("index"));
        for i in 0..6 {
            write_jpeg(&root.join(format!("sub/photo {i}.jpg")), 5 + i * 7);
        }
        std::fs::write(root.join("broken.png"), b"not a png").unwrap();
        std::fs::write(root.join("clip.mov"), b"x").unwrap();
        std::fs::write(root.join("notes.txt"), b"x").unwrap();

        let first = run(&root, &index);
        assert_eq!((first.state, first.found, first.added, first.errors), (RunState::Done, 7, 6, 1));
        let second = run(&root, &index);
        assert_eq!((second.unchanged, second.added, second.linked, second.errors), (7, 0, 0, 0));

        std::fs::rename(root.join("sub/photo 0.jpg"), root.join("নতুন নাম.jpg")).unwrap();
        std::fs::copy(root.join("sub/photo 1.jpg"), root.join("copy.jpg")).unwrap();
        let third = run(&root, &index);
        assert_eq!((third.unchanged, third.linked, third.added), (6, 2, 0));

        let ix = IndexDb::open(&index).unwrap();
        let stats = ix.stats().unwrap();
        assert_eq!((stats.files, stats.assets, stats.errors), (8, 6, 1));
        assert_eq!(stats.skipped.iter().map(|s| (s.kind.as_str(), s.count)).collect::<Vec<_>>(), [("video", 1)]);
        let files = ix.known_files().unwrap();
        assert!(files["sub/photo 0.jpg"].missing && !files["নতুন নাম.jpg"].missing);
        assert_eq!(files["sub/photo 0.jpg"].asset_id, files["নতুন নাম.jpg"].asset_id);
        assert!(ix.gallery(0, 10).unwrap().items.iter().all(|i| Path::new(&i.thumb).is_file()));
    }

    #[test]
    fn a_cancelled_run_records_nothing_as_missing() {
        let tmp = tempfile::tempdir().unwrap();
        let (root, index) = (tmp.path().join("p"), tmp.path().join("index"));
        write_jpeg(&root.join("a.jpg"), 9);
        run(&root, &index);
        std::fs::remove_file(root.join("a.jpg")).unwrap();
        let control = Control::default();
        control.cancel();
        let p = index_folder("t", &root, &index, None, &control, &mut |_| {}).unwrap();
        assert_eq!(p.state, RunState::Cancelled);
        assert!(!IndexDb::open(&index).unwrap().known_files().unwrap()["a.jpg"].missing);
        // The same run, not cancelled, does notice the file is gone.
        run(&root, &index);
        assert!(IndexDb::open(&index).unwrap().known_files().unwrap()["a.jpg"].missing);
    }
}
