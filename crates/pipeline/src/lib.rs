//! Cataloguing a folder: scan, guard, decode, write. Stages are threads joined by bounded
//! channels, with one writer.
//!
//! A run has three stages. *Catalogue* walks the folder; a new picture is decoded once, and
//! from that one decode come its thumbnail and, with the models installed, its whole-picture
//! vector, so search by text works as far as the walk has come. *Vectors* does the same for
//! pictures catalogued before the models were there. *Objects* then reads each picture again
//! at full size for the detector and the vectors that search by image needs. *Text*, the
//! slow one, writes a caption for each picture and reads the text in it.
pub mod decode;
mod describe;
pub mod kinds;
pub mod geocode;
pub mod spaces;

pub use describe::LocalDescriber;

use anyhow::Result;
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, bounded};
use decode::{DecodeError, Decoded};
use smriti_core::{FileKind, PIPELINE_VERSION, Progress, RunState, SkippedCount, Stage, near_duplicate, select_objects};
use smriti_inference::{Engine, Kind, Priority, prep};
use smriti_core::roles::{Describer, ErrorKind};
use smriti_store::{IndexDb, KnownFile, NewAsset, NewObject, Pending, TextRecord, VecWriter, WriterLock, ensure_cache, thumb_path};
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
    New { rel: String, size: i64, mtime: i64, hash: String, result: std::result::Result<Box<Decoded>, String>, sem_vec: Option<Vec<f32>> },
    /// The picture encoder could not run; the pictures stay catalogued and wait for it.
    ModelDown(String),
    CodecMissing { rel: String },
    /// The file could not be read at all: nothing is recorded, a later scan tries again.
    Unreadable { rel: String, message: String },
    ScanFinished,
}

/// Catalogue `root` into the index at `index_dir`. Returns when the run is done or cancelled;
/// `on_progress` is called about ten times a second and once at the end. A cancelled or
/// crashed run leaves every asset either complete or absent, and the next run resumes.
pub fn index_folder(folder_id: &str, root: &Path, index_dir: &Path, options: &Options, control: &Control, on_progress: &mut dyn FnMut(&Progress)) -> Result<Progress> {
    let geocoder = options.geocoder;
    let drop_gps = options.drop_gps;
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
    // With the picture encoder installed, vectors are written as the pictures are catalogued.
    let mut spaces = match options.engine.filter(|e| e.files_installed(&[Kind::SemImage])) {
        Some(engine) => Some(Spaces::open(&mut ix, engine)?),
        None => None,
    };
    let embedder = spaces.as_ref().and(options.engine);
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
            scope.spawn(move || work(index_dir, control, embedder, job_rx, out_tx, &hashes));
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
                    Some(Out::ModelDown(message)) => progress.message = Some(message),
                    Some(Out::New { rel, size, mtime, hash, result, sem_vec }) => {
                        let mut asset = NewAsset { file_hash: hash.clone(), sem_vec, ..Default::default() };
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
                                asset.gps = if drop_gps { None } else { d.gps };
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
                        let added = ix.add_asset(&asset, PIPELINE_VERSION, &rel, size, mtime)?;
                        let id = added.asset_id;
                        if let (Some(item), Some(v), Some(sp)) = (added.whole_item, &asset.sem_vec, spaces.as_mut()) {
                            sp.sem.append(item, id, -1, v)?;
                            progress.vectors_done += 1;
                        }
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
    // However the run ends, the models only a scan uses are closed: together they hold
    // several gigabytes, and search needs none of them.
    let _released = Released(options.engine);
    if let (Some(engine), Some(spaces)) = (options.engine, spaces.as_mut())
        && !control.cancelled()
    {
        model_stages(&mut ix, root, engine, spaces, options.max_objects, control, &mut progress, on_progress).inspect_err(|e| {
            progress.state = RunState::Failed;
            progress.message = Some(format!("{e:#}"));
            on_progress(&progress);
        })?;
    }
    if let Some(engine) = options.engine.filter(|e| !control.cancelled() && e.files_installed(&[Kind::SemImage, Kind::SemText])) {
        kind_stage(&mut ix, engine, &mut progress, on_progress).inspect_err(|e| {
            progress.state = RunState::Failed;
            progress.message = Some(format!("{e:#}"));
            on_progress(&progress);
        })?;
    }
    if let Some(describer) = options.describer
        && !control.cancelled()
    {
        text_stage(&mut ix, root, options.engine, describer, control, &mut progress, on_progress).inspect_err(|e| {
            progress.state = RunState::Failed;
            progress.message = Some(format!("{e:#}"));
            on_progress(&progress);
        })?;
    }
    if !control.cancelled() {
        event_stage(&mut ix, &mut progress, on_progress).inspect_err(|e| {
            progress.state = RunState::Failed;
            progress.message = Some(format!("{e:#}"));
            on_progress(&progress);
        })?;
    }
    if !control.cancelled() {
        similar_stage(&mut ix, &mut progress, on_progress).inspect_err(|e| {
            progress.state = RunState::Failed;
            progress.message = Some(format!("{e:#}"));
            on_progress(&progress);
        })?;
    }
    progress.state = if control.cancelled() { RunState::Cancelled } else { RunState::Done };
    on_progress(&progress);
    Ok(progress)
}

/// Put pictures taken moments apart that look alike into sets of similar shots. Done again
/// only when the dated pictures that have their vector are not the ones grouped last time.
fn similar_stage(ix: &mut IndexDb, progress: &mut Progress, on_progress: &mut dyn FnMut(&Progress)) -> Result<()> {
    use smriti_core::similar;
    let mut hasher = blake3::Hasher::new();
    hasher.update(similar::VERSION.as_bytes());
    ix.dated_vectors(false, &mut |id, at, _| {
        hasher.update(&id.to_le_bytes());
        hasher.update(&at.to_le_bytes());
    })?;
    let key = hasher.finalize().to_hex().to_string();
    if ix.meta("similar_key")?.as_deref() == Some(&key) {
        return Ok(());
    }
    progress.stage = Stage::Events;
    on_progress(progress);
    let mut grouper = similar::Grouper::default();
    ix.dated_vectors(true, &mut |id, at, vector| grouper.push(id, at, vector))?;
    ix.replace_similar(&grouper.finish())?;
    ix.set_meta("similar_key", &key)
}

/// The models only a scan uses.
const SCAN_ONLY: [Kind; 3] = [Kind::Detector, Kind::Describer, Kind::Reader];
/// The models of the stages before the describing one. Search by image loads them again.
const PICTURE_MODELS: [Kind; 3] = [Kind::SemImage, Kind::Detector, Kind::Inst];

struct Released<'a>(Option<&'a Engine>);

impl Drop for Released<'_> {
    fn drop(&mut self) {
        if let Some(engine) = self.0 {
            engine.release(&SCAN_ONLY);
            engine.release(&PICTURE_MODELS);
        }
    }
}

/// Group the dated pictures into events and write each event's summary. Nothing here needs
/// a model. The whole folder is grouped again, which takes well under a second for 50,000
/// pictures, but only when its dated pictures, their places or their captions have changed.
fn event_stage(ix: &mut IndexDb, progress: &mut Progress, on_progress: &mut dyn FnMut(&Progress)) -> Result<()> {
    use smriti_core::events;
    let dated = ix.dated()?;
    let texts = ix.captions_and_classes()?;
    // What the events are made from, as one number: a change in any of it groups again.
    let mut hasher = blake3::Hasher::new();
    hasher.update(events::VERSION.as_bytes());
    for d in &dated {
        hasher.update(&d.asset_id.to_le_bytes());
        hasher.update(&d.taken_at.to_le_bytes());
        hasher.update(d.city.as_bytes());
        if let Some((caption, classes)) = texts.get(&d.asset_id) {
            hasher.update(&(caption.len() as u32).to_le_bytes());
            hasher.update(&(classes.len() as u32).to_le_bytes());
        }
    }
    let key = hasher.finalize().to_hex().to_string();
    if ix.meta("events_key")?.as_deref() == Some(&key) {
        return Ok(());
    }
    progress.stage = Stage::Events;
    on_progress(progress);
    let mut new = Vec::new();
    for g in events::group(&dated) {
        let captions = g.assets.iter().filter_map(|id| texts.get(id)).map(|(caption, _)| caption.as_str());
        let words = events::top_words(captions, 6);
        // Object classes by the number of pictures they are in.
        let mut classes: HashMap<&str, usize> = HashMap::new();
        for (_, list) in g.assets.iter().filter_map(|id| texts.get(id)) {
            list.split(", ").filter(|c| !c.is_empty()).for_each(|c| *classes.entry(c).or_default() += 1);
        }
        let mut classes: Vec<(&str, usize)> = classes.into_iter().filter(|(_, n)| 10 * n >= g.assets.len()).collect();
        classes.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        let objects: Vec<String> = classes.into_iter().take(4).map(|(c, _)| c.to_owned()).collect();
        let dates = events::dates(g.start, g.end);
        // The names of the place, Bengali ones included, come from a picture taken there.
        let city = g.place.as_deref().and_then(|p| p.split(", ").next()).unwrap_or("");
        let sample = dated.iter().find(|d| g.assets.contains(&d.asset_id) && !d.country.is_empty() && (d.city == city || d.country == city)).map(|d| d.asset_id);
        new.push(smriti_store::NewEvent {
            start_at: g.start,
            end_at: g.end,
            title: match &g.place {
                Some(place) => format!("{dates} · {place}"),
                None => dates,
            },
            summary: events::summary(g.assets.len(), &words, &objects),
            place_names: match sample {
                Some(id) => ix.place_names(id)?,
                None => String::new(),
            },
            place: g.place,
            assets: g.assets,
        });
    }
    ix.replace_events(&new)?;
    ix.set_meta("events_key", &key)
}

/// What a run may use besides the folder itself.
#[derive(Default)]
pub struct Options<'a> {
    /// New pictures that carry coordinates get a place, and so do earlier ones catalogued
    /// without the table.
    pub geocoder: Option<&'a geocode::Geocoder>,
    /// The models. Without them, or before their files are downloaded, the run catalogues only.
    pub engine: Option<&'a Engine>,
    /// Objects kept per picture; 0 means the default.
    pub max_objects: usize,
    /// Do not keep a picture's coordinates; its place name is still recorded.
    pub drop_gps: bool,
    /// Who writes the captions and reads the text: the models on this PC or an API. None:
    /// this run does not describe.
    pub describer: Option<&'a dyn Describer>,
}

/// The two vector files of an index, open for appending.
struct Spaces {
    sem: VecWriter,
    inst: VecWriter,
}

impl Spaces {
    /// Check that the index was written with the models now in use, and open its vector
    /// files. A space written with another model has its vectors cleared: they are of another
    /// size and meaning. Only that space is made again; the other one, the objects found and
    /// the captions are kept.
    fn open(ix: &mut IndexDb, engine: &Engine) -> Result<Spaces> {
        let (sem_tag, inst_tag) = (engine.space_tag(Kind::SemImage)?, engine.space_tag(Kind::Inst)?);
        let (sem_dim, inst_dim) = (engine.dim(Kind::SemImage), engine.dim(Kind::Inst));
        let differs = |space: Option<(String, usize)>, tag: &str| space.is_some_and(|(model, _)| model != tag);
        for (name, tag) in [("sem", &sem_tag), ("inst", &inst_tag)] {
            if differs(ix.space(name)?, tag) {
                ix.clear_space(name)?;
            }
        }
        ix.set_space("sem", &sem_tag, sem_dim)?;
        ix.set_space("inst", &inst_tag, inst_dim)?;
        ix.set_meta("profile", engine.config().profile.name())?;
        Ok(Spaces { sem: VecWriter::open(&ensure_cache(ix, "sem", sem_dim)?, sem_dim)?, inst: VecWriter::open(&ensure_cache(ix, "inst", inst_dim)?, inst_dim)? })
    }
}

/// What a worker found for one picture in a model stage.
enum Outcome<T> {
    Done(T),
    /// Nothing to record; the picture stays as it is (its codec is missing, say).
    Skip,
    /// This file's own fault: recorded, and not tried again.
    BadFile(String),
    /// A model could not run: the stage stops, the pictures wait.
    ModelDown(String),
}

/// Read a catalogued picture again, upright and at full size.
fn reopen(root: &Path, rel: &str) -> std::result::Result<image::RgbImage, Outcome<std::convert::Infallible>> {
    let abs = root.join(rel);
    let kind = FileKind::of(abs.extension().and_then(|e| e.to_str()).unwrap_or(""));
    let bytes = std::fs::read(&abs).map_err(|_| Outcome::Skip)?;
    decode::upright(&bytes, &abs, kind).map_err(|e| match e {
        DecodeError::CodecMissing => Outcome::Skip,
        DecodeError::Failed(m) => Outcome::BadFile(m),
    })
}

/// Run `work` over `items` on a few threads and hand each result to `write` on this thread.
/// Returns the reason when a model stopped working.
fn each_pending<T: Send>(
    items: Vec<Pending>,
    control: &Control,
    work: &(dyn Fn(&Pending) -> Outcome<T> + Sync),
    write: &mut dyn FnMut(&Pending, Outcome<T>) -> Result<()>,
) -> Result<Option<String>> {
    // Each thread holds one full-size picture, so fewer threads than the catalogue uses.
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2).saturating_sub(1).clamp(1, 6);
    let (job_tx, job_rx) = bounded::<Pending>(threads * 2);
    let (out_tx, out_rx) = bounded::<(Pending, Outcome<T>)>(threads * 2);
    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| -> Result<Option<String>> {
        let stop = &stop;
        scope.spawn(move || {
            for item in items {
                if stop.load(Ordering::Relaxed) || !control.proceed() || job_tx.send(item).is_err() {
                    return;
                }
            }
        });
        for _ in 0..threads {
            let (job_rx, out_tx) = (job_rx.clone(), out_tx.clone());
            scope.spawn(move || {
                for item in job_rx {
                    if stop.load(Ordering::Relaxed) || !control.proceed() {
                        continue;
                    }
                    let outcome = work(&item);
                    if out_tx.send((item, outcome)).is_err() {
                        return;
                    }
                }
            });
        }
        drop((job_rx, out_tx));
        let mut down = None;
        let mut failure = None;
        for (item, outcome) in out_rx {
            if let Outcome::ModelDown(message) = &outcome {
                stop.store(true, Ordering::Relaxed);
                down.get_or_insert(message.clone());
                continue;
            }
            // A picture finished by another thread just as the model went down is still
            // written: with an API its answer is already paid for.
            if failure.is_none()
                && let Err(e) = write(&item, outcome)
            {
                stop.store(true, Ordering::Relaxed);
                failure = Some(e);
            }
        }
        match failure {
            Some(e) => Err(e),
            None => Ok(down),
        }
    })
}

struct Objects {
    whole_inst: Vec<f32>,
    objects: Vec<NewObject>,
}

/// The Vectors and Objects stages.
#[allow(clippy::too_many_arguments)]
fn model_stages(ix: &mut IndexDb, root: &Path, engine: &Engine, spaces: &mut Spaces, max_objects: usize, control: &Control, progress: &mut Progress, on_progress: &mut dyn FnMut(&Progress)) -> Result<()> {
    let mut last = Instant::now();
    let stats = ix.stats()?;
    (progress.vectors_done, progress.vectors_total) = (stats.embedded, stats.to_embed);
    (progress.objects_done, progress.objects_total) = (stats.with_objects, stats.to_embed);

    let waiting = ix.pending(false)?;
    if !waiting.is_empty() {
        progress.stage = Stage::Vectors;
        on_progress(progress);
        let work = |item: &Pending| -> Outcome<Vec<f32>> {
            let img = match reopen(root, &item.rel_path) {
                Ok(img) => img,
                Err(Outcome::BadFile(m)) => return Outcome::BadFile(m),
                Err(_) => return Outcome::Skip,
            };
            match engine.embed_image(Priority::Indexing, prep::sem(&img)) {
                Ok(v) => Outcome::Done(v),
                Err(e) => Outcome::ModelDown(format!("{e:#}")),
            }
        };
        let down = each_pending(waiting, control, &work, &mut |item, outcome| {
            match outcome {
                Outcome::Done(v) => {
                    let id = ix.set_whole_vec(item.asset_id, &v)?;
                    spaces.sem.append(id, item.asset_id, -1, &v)?;
                    progress.vectors_done += 1;
                }
                Outcome::BadFile(m) => {
                    ix.visual_failed(item.asset_id, false, &m)?;
                    progress.vectors_total = progress.vectors_total.saturating_sub(1);
                }
                Outcome::Skip | Outcome::ModelDown(_) => {}
            }
            progress.state = if control.paused() { RunState::Paused } else { RunState::Running };
            if last.elapsed() >= Duration::from_millis(100) {
                on_progress(progress);
                last = Instant::now();
            }
            Ok(())
        })?;
        if let Some(message) = down {
            progress.message = Some(message);
            return Ok(());
        }
    }

    // After a change of model for one space, the objects found earlier are kept and only
    // their vectors in that space are made again, from the boxes already stored.
    for (space, kind) in [("sem", Kind::SemImage), ("inst", Kind::Inst)] {
        if control.cancelled() || !engine.files_installed(&[kind]) {
            continue;
        }
        let mut by_asset: HashMap<i64, Vec<smriti_store::MissingItem>> = HashMap::new();
        let mut waiting: Vec<Pending> = Vec::new();
        for item in ix.items_without(space)? {
            if !by_asset.contains_key(&item.asset_id) {
                waiting.push(Pending { asset_id: item.asset_id, rel_path: item.rel_path.clone() });
            }
            by_asset.entry(item.asset_id).or_default().push(item);
        }
        if waiting.is_empty() {
            continue;
        }
        progress.stage = Stage::Objects;
        progress.objects_done = ix.stats()?.with_objects.saturating_sub(waiting.len() as u32);
        on_progress(progress);
        let work = |item: &Pending| -> Outcome<Vec<(i64, i32, Vec<f32>)>> {
            let img = match reopen(root, &item.rel_path) {
                Ok(img) => img,
                Err(_) => return Outcome::Skip,
            };
            let mut made = Vec::new();
            for m in &by_asset[&item.asset_id] {
                let crop = m.bbox.map(|b| prep::crop(&img, b));
                let view = crop.as_ref().unwrap_or(&img);
                let vector = if space == "sem" { engine.embed_image(Priority::Indexing, prep::sem(view)) } else { engine.embed_instance(Priority::Indexing, prep::inst(view)) };
                match vector {
                    Ok(v) => made.push((m.item_id, m.obj_idx, v)),
                    Err(e) => return Outcome::ModelDown(format!("{e:#}")),
                }
            }
            Outcome::Done(made)
        };
        let down = each_pending(waiting, control, &work, &mut |item, outcome| {
            if let Outcome::Done(made) = outcome {
                ix.set_item_vectors(space, &made.iter().map(|(id, _, v)| (*id, v.as_slice())).collect::<Vec<_>>())?;
                let writer = if space == "sem" { &mut spaces.sem } else { &mut spaces.inst };
                for (id, obj_idx, v) in &made {
                    writer.append(*id, item.asset_id, *obj_idx, v)?;
                }
                progress.objects_done += 1;
            }
            progress.state = if control.paused() { RunState::Paused } else { RunState::Running };
            if last.elapsed() >= Duration::from_millis(100) {
                on_progress(progress);
                last = Instant::now();
            }
            Ok(())
        })?;
        if let Some(message) = down {
            progress.message = Some(message);
            return Ok(());
        }
    }

    if control.cancelled() || !engine.files_installed(&[Kind::Detector, Kind::Inst]) {
        return Ok(());
    }
    let waiting = ix.pending(true)?;
    if waiting.is_empty() {
        return Ok(());
    }
    progress.stage = Stage::Objects;
    progress.objects_total = progress.vectors_done;
    on_progress(progress);
    let cap = if max_objects == 0 { smriti_core::MAX_OBJECTS } else { max_objects };
    let work = |item: &Pending| -> Outcome<Objects> {
        let img = match reopen(root, &item.rel_path) {
            Ok(img) => img,
            Err(Outcome::BadFile(m)) => return Outcome::BadFile(m),
            Err(_) => return Outcome::Skip,
        };
        let run = || -> Result<Objects> {
            let found = select_objects(engine.detect(Priority::Indexing, prep::detector(&img))?, cap);
            let whole_inst = engine.embed_instance(Priority::Indexing, prep::inst(&img))?;
            let mut objects = Vec::with_capacity(found.len());
            for d in found {
                let crop = prep::crop(&img, d.bbox);
                objects.push(NewObject {
                    sem_vec: engine.embed_image(Priority::Indexing, prep::sem(&crop))?,
                    inst_vec: engine.embed_instance(Priority::Indexing, prep::inst(&crop))?,
                    class_name: d.class_name,
                    score: d.score,
                    bbox: d.bbox,
                });
            }
            Ok(Objects { whole_inst, objects })
        };
        match run() {
            Ok(o) => Outcome::Done(o),
            Err(e) => Outcome::ModelDown(format!("{e:#}")),
        }
    };
    let down = each_pending(waiting, control, &work, &mut |item, outcome| {
        match outcome {
            Outcome::Done(o) => {
                let ids = ix.add_objects(item.asset_id, &o.whole_inst, &o.objects)?;
                spaces.inst.append(ids[0], item.asset_id, -1, &o.whole_inst)?;
                for (n, (id, object)) in ids[1..].iter().zip(&o.objects).enumerate() {
                    spaces.sem.append(*id, item.asset_id, n as i32, &object.sem_vec)?;
                    spaces.inst.append(*id, item.asset_id, n as i32, &object.inst_vec)?;
                }
                progress.objects_done += 1;
            }
            Outcome::BadFile(m) => {
                ix.visual_failed(item.asset_id, true, &m)?;
                progress.objects_total = progress.objects_total.saturating_sub(1);
            }
            Outcome::Skip | Outcome::ModelDown(_) => {}
        }
        progress.state = if control.paused() { RunState::Paused } else { RunState::Running };
        if last.elapsed() >= Duration::from_millis(100) {
            on_progress(progress);
            last = Instant::now();
        }
        Ok(())
    })?;
    if let Some(message) = down {
        progress.message = Some(message);
    }
    Ok(())
}

/// What the Text stage found for one picture.
struct Written {
    /// None when the caption was already stored and only its vector was missing.
    described: Option<smriti_core::roles::Described>,
    vector: Option<Vec<f32>>,
}

/// The Text stage: a caption and the text of every picture that has none, and the vector
/// of each caption. A picture is written in one transaction, so a run stopped here loses
/// nothing and the next one goes on with the pictures still waiting.
/// Sort the pictures that have a vector and no kind yet. Quick: one comparison per picture
/// with vectors already stored; the wait is for the query encoder to load.
fn kind_stage(ix: &mut IndexDb, engine: &Engine, progress: &mut Progress, on_progress: &mut dyn FnMut(&Progress)) -> Result<()> {
    let version = format!("{}:{}", kinds::VERSION, engine.space_tag(Kind::SemImage)?);
    if ix.meta("kind_version")?.as_deref() != Some(&version) {
        ix.clear_kinds()?;
        ix.set_meta("kind_version", &version)?;
    }
    let waiting = ix.pending_kinds()?;
    if waiting.is_empty() {
        return Ok(());
    }
    progress.stage = Stage::Kinds;
    on_progress(progress);
    let labels = kinds::Labels::make(engine)?;
    let mut rows = Vec::with_capacity(waiting.len());
    for (asset_id, item_id) in waiting {
        if let Some(v) = ix.vector("sem", item_id)? {
            let (kind, margin) = labels.classify(&v);
            rows.push((asset_id, (margin >= kinds::MIN_MARGIN).then_some(kind), margin));
        }
    }
    ix.set_kinds(&rows)
}

fn text_stage(ix: &mut IndexDb, root: &Path, engine: Option<&Engine>, describer: &dyn Describer, control: &Control, progress: &mut Progress, on_progress: &mut dyn FnMut(&Progress)) -> Result<()> {
    // The caption encoder may be missing (its file is not downloaded yet): captions are
    // written without vectors, and a later run adds them.
    let encoder = engine.filter(|e| e.files_installed(&[Kind::CapText]));
    let mut vectors = match encoder {
        Some(engine) => {
            let (tag, dim) = (engine.space_tag(Kind::CapText)?, engine.dim(Kind::CapText));
            if ix.space("cap")?.is_some_and(|(model, _)| model != tag) {
                ix.clear_caption_vectors()?;
            }
            ix.set_space("cap", &tag, dim)?;
            Some(VecWriter::open(&ensure_cache(ix, "cap", dim)?, dim)?)
        }
        None => None,
    };
    let mut waiting = ix.pending_text()?;
    // Captions that only lack their vector go through the same loop, without a describer.
    let stored: HashMap<i64, String> = if encoder.is_some() { ix.captions_without_vector()?.into_iter().collect() } else { HashMap::new() };
    waiting.extend(stored.keys().map(|&asset_id| Pending { asset_id, rel_path: String::new() }));
    let stats = ix.stats()?;
    (progress.text_done, progress.text_total) = (stats.described, stats.to_describe);
    if waiting.is_empty() {
        return Ok(());
    }
    progress.stage = Stage::Text;
    on_progress(progress);
    // The describing models are the largest. The picture models have done their work in
    // this run and are closed first, so the two sets are not in memory together.
    if let Some(engine) = engine {
        engine.release(&PICTURE_MODELS);
    }

    let embed = |caption: &str| -> std::result::Result<Option<Vec<f32>>, String> {
        match encoder.filter(|_| !caption.trim().is_empty()) {
            Some(engine) => engine.embed_caption(Priority::Indexing, caption).map(Some).map_err(|e| format!("{e:#}")),
            None => Ok(None),
        }
    };
    let work = |item: &Pending| -> Outcome<Written> {
        if let Some(caption) = stored.get(&item.asset_id) {
            return match embed(caption) {
                Ok(vector) => Outcome::Done(Written { described: None, vector }),
                Err(m) => Outcome::ModelDown(m),
            };
        }
        let img = match reopen(root, &item.rel_path) {
            Ok(img) => img,
            Err(Outcome::BadFile(m)) => return Outcome::BadFile(m),
            Err(_) => return Outcome::Skip,
        };
        let described = match describer.describe(&img) {
            Ok(d) => d,
            // The answer for this one picture was unusable; the others can still be described.
            Err(e) if matches!(e.kind, ErrorKind::Declined | ErrorKind::BadReply | ErrorKind::Rejected) => return Outcome::BadFile(e.message),
            // Anything else (no key, no network, the limit, a model that will not load) stops the stage.
            Err(e) => return Outcome::ModelDown(e.message),
        };
        match embed(&described.caption) {
            Ok(vector) => Outcome::Done(Written { described: Some(described), vector }),
            Err(m) => Outcome::ModelDown(m),
        }
    };
    let mut last = Instant::now();
    let down = each_pending(waiting, control, &work, &mut |item, outcome| {
        match outcome {
            Outcome::Done(w) => {
                match &w.described {
                    Some(d) => {
                        let model = format!("{}/{}", d.provenance.engine, d.provenance.model);
                        let extra = smriti_core::keywords::unglued(&d.text);
                        ix.set_text(item.asset_id, &TextRecord { caption: &d.caption, ocr_text: &d.text, text_model: &model, search_extra: &extra }, w.vector.as_deref())?;
                        progress.text_done += 1;
                    }
                    None => {
                        if let Some(v) = &w.vector {
                            ix.set_cap_vec(item.asset_id, v)?;
                        }
                    }
                }
                if let (Some(v), Some(writer)) = (&w.vector, vectors.as_mut()) {
                    writer.append(-1, item.asset_id, -1, v)?;
                }
            }
            Outcome::BadFile(m) => {
                ix.text_failed(item.asset_id)?;
                progress.text_total = progress.text_total.saturating_sub(1);
                progress.message = Some(format!("{}: {m}", item.rel_path));
            }
            Outcome::Skip | Outcome::ModelDown(_) => {}
        }
        progress.state = if control.paused() { RunState::Paused } else { RunState::Running };
        if last.elapsed() >= Duration::from_millis(100) {
            on_progress(progress);
            last = Instant::now();
        }
        Ok(())
    })?;
    if let Some(message) = down {
        progress.message = Some(message);
    }
    Ok(())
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
fn work(index_dir: &Path, control: &Control, engine: Option<&Engine>, jobs: Receiver<Job>, out: Sender<Out>, hashes: &Mutex<HashMap<String, Option<i64>>>) {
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
            None => match decode::decode(&bytes, &abs, kind, engine.is_some()).and_then(|d| write_thumb(index_dir, &hash, &d).map(|_| d)) {
                Ok(mut d) => {
                    // The vector is made here, from this decode. If the model cannot run, the
                    // picture is catalogued without it and a later run adds the vector.
                    let sem_vec = match (engine, d.sem_pixels.take()) {
                        (Some(engine), Some(pixels)) => match engine.embed_image(Priority::Indexing, pixels) {
                            Ok(v) => Some(v),
                            Err(e) => {
                                let _ = out.send(Out::ModelDown(format!("{e:#}")));
                                None
                            }
                        },
                        _ => None,
                    };
                    Out::New { rel, size, mtime, hash, result: Ok(Box::new(d)), sem_vec }
                }
                Err(DecodeError::Failed(message)) => Out::New { rel, size, mtime, hash, result: Err(message), sem_vec: None },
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
        index_folder("t", root, index, &Options::default(), &Control::default(), &mut |_| {}).unwrap()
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

    /// A describer that works for a while and then fails the way an API does.
    struct Failing {
        asked: std::sync::atomic::AtomicUsize,
        fail_from: usize,
        with: ErrorKind,
    }

    impl Describer for Failing {
        fn describe(&self, _picture: &image::RgbImage) -> smriti_core::roles::EngineResult<smriti_core::roles::Described> {
            let n = self.asked.fetch_add(1, Ordering::SeqCst);
            if n >= self.fail_from {
                return Err(smriti_core::roles::EngineError::new(self.with, "The API stopped answering."));
            }
            Ok(smriti_core::roles::Described {
                caption: format!("picture number {n}"),
                text: String::new(),
                provenance: smriti_core::roles::Provenance { engine: "test".into(), model: "m".into() },
                usage: Default::default(),
            })
        }
    }

    #[test]
    fn an_api_that_fails_mid_run_stops_describing_and_loses_nothing() {
        // A revoked key, the rate limit, no credit, no network: each stops the Text stage
        // with its message, keeps every description written, and the next run goes on.
        for with in [ErrorKind::BadKey, ErrorKind::RateLimited, ErrorKind::Billing, ErrorKind::Unreachable, ErrorKind::Overloaded] {
            let tmp = tempfile::tempdir().unwrap();
            let (root, index) = (tmp.path().join("p"), tmp.path().join("index"));
            for i in 0..12 {
                write_jpeg(&root.join(format!("{i}.jpg")), 3 + i * 5);
            }
            let failing = Failing { asked: Default::default(), fail_from: 5, with };
            let options = Options { describer: Some(&failing), ..Default::default() };
            let p = index_folder("t", &root, &index, &options, &Control::default(), &mut |_| {}).unwrap();
            assert_eq!((p.state, p.added, p.text_total), (RunState::Done, 12, 12), "{with:?}: the scan itself is done");
            assert_eq!(p.message.as_deref(), Some("The API stopped answering."), "{with:?}");
            assert_eq!(p.text_done, 5, "{with:?}: every answer that arrived is kept");
            let ix = IndexDb::open(&index).unwrap();
            assert!(ix.check().unwrap().is_empty());
            assert_eq!((ix.stats().unwrap().described, ix.pending_text().unwrap().len()), (5, 7));
            drop(ix);

            let working = Failing { asked: Default::default(), fail_from: usize::MAX, with };
            let options = Options { describer: Some(&working), ..Default::default() };
            let p = index_folder("t", &root, &index, &options, &Control::default(), &mut |_| {}).unwrap();
            assert_eq!((p.state, p.text_done, p.text_total, p.message), (RunState::Done, 12, 12, None));
            assert_eq!(working.asked.load(Ordering::SeqCst), 7, "{with:?}: only the pictures still waiting are asked about");
        }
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
        let p = index_folder("t", &root, &index, &Options::default(), &control, &mut |_| {}).unwrap();
        assert_eq!(p.state, RunState::Cancelled);
        assert!(!IndexDb::open(&index).unwrap().known_files().unwrap()["a.jpg"].missing);
        // The same run, not cancelled, does notice the file is gone.
        run(&root, &index);
        assert!(IndexDb::open(&index).unwrap().known_files().unwrap()["a.jpg"].missing);
    }
}
