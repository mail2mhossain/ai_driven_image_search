//! The threads that own the model sessions. Other code sends them jobs; a search job is
//! taken before an indexing job, so the window stays quick while a folder is being indexed.
use crate::manifest::{Manifest, installed};
use crate::models::{Detector, Model, Text, Vision};
use crate::text_models::{CaptionEncoder, Florence, FlorenceFiles, Reader, TextLine, Translator};
use crate::{Device, Runtime, cosine};
use anyhow::{Context, Result, bail};
use crossbeam_channel::{Receiver, Sender, TryRecvError, bounded, select, unbounded};
use smriti_core::{Detection, EngineModel, Profile};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// A model's answer to the fixed test input must be this close to the reference. Correct
/// combinations measured 0.9999 or more in Phase 0; the wrong ones 0.98 or less.
const SELF_TEST_COSINE: f32 = 0.998;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Detector,
    /// DINOv2: the same object or place.
    Inst,
    /// SigLIP 2's image tower.
    SemImage,
    /// SigLIP 2's text tower.
    SemText,
    /// Florence-2: a caption, and the Latin text in a picture.
    Describer,
    /// The text finder and the Bengali and Latin reader.
    Reader,
    /// BGE-M3: a caption or a query to a vector.
    CapText,
    /// opus-mt-bn-en: a Bengali query to English.
    Translator,
}

impl Kind {
    pub const ALL: [Kind; 8] = [Kind::SemImage, Kind::SemText, Kind::Detector, Kind::Inst, Kind::Describer, Kind::Reader, Kind::CapText, Kind::Translator];

    /// The manifest id of the model's main file: its checksum names the self-test reference
    /// and, for the encoders, the vector space.
    pub fn id(self) -> &'static str {
        self.files()[0]
    }

    /// Every file the model needs.
    pub fn files(self) -> &'static [&'static str] {
        match self {
            Kind::Detector => &["detector"],
            Kind::Inst => &["inst"],
            Kind::SemImage => &["sem-image"],
            Kind::SemText => &["sem-text", "sem-tokenizer"],
            Kind::Describer => &["cap-vision", "cap-embed", "cap-encoder", "cap-decoder", "cap-tokenizer"],
            Kind::Reader => &["text-rec", "text-det"],
            Kind::CapText => &["cap-text", "cap-text-tokenizer"],
            Kind::Translator => &["tr-encoder", "tr-decoder", "tr-tokenizer"],
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Kind::Detector => "Object detector (RF-DETR)",
            Kind::Inst => "Same-object encoder (DINOv2)",
            Kind::SemImage => "Picture encoder (SigLIP 2)",
            Kind::SemText => "Query encoder (SigLIP 2)",
            Kind::Describer => "Describer (Florence-2)",
            Kind::Reader => "Text reader (EasyOCR Bengali)",
            Kind::CapText => "Caption encoder (BGE-M3)",
            Kind::Translator => "Query translator (opus-mt, Bengali to English)",
        }
    }

    /// The thread that owns the model. Queries have a thread of their own, and so has the
    /// slow work of describing, so that neither waits for the other's model.
    fn thread(self) -> &'static str {
        match self {
            Kind::SemText | Kind::CapText | Kind::Translator => "smriti-text",
            Kind::Describer | Kind::Reader => "smriti-describe",
            _ => "smriti-pictures",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Priority {
    Search,
    Indexing,
}

#[derive(Clone)]
pub struct EngineConfig {
    pub runtime_library: PathBuf,
    pub models_dir: PathBuf,
    pub profile: Profile,
    /// Graphics use is on Auto and the start-up check found a usable card.
    pub use_gpu: bool,
    /// Name of the graphics card: a self-test result holds for one card.
    pub adapter: String,
    /// Where self-test results are kept between runs.
    pub self_test_file: PathBuf,
    /// Processor threads one model may use. 0: as many as the runtime chooses.
    pub cpu_threads: usize,
}

type Reply<T> = Sender<Result<T>>;

enum Job {
    Sem(Vec<u8>, Reply<Vec<f32>>),
    Inst(Vec<u8>, Reply<Vec<f32>>),
    Detect(Vec<u8>, Reply<Vec<Detection>>),
    Text(String, Reply<Vec<f32>>),
    Describe(Vec<u8>, bool, Reply<(String, Option<String>)>),
    Ground(Vec<u8>, String, Reply<Vec<[f32; 4]>>),
    Read(Arc<image::RgbImage>, Reply<Vec<TextLine>>),
    Caption(String, Reply<Vec<f32>>),
    Translate(String, Reply<String>),
    Load(Kind, Reply<()>),
    /// The model's answer to the test input, from the processor: what references are made of.
    Reference(Kind, Reply<Vec<f32>>),
    Unload(Reply<()>),
    /// Close the sessions of these models, if this thread holds them.
    Release(Vec<Kind>, Reply<()>),
}

struct Queue {
    search: Sender<Job>,
    indexing: Sender<Job>,
}

#[derive(Clone)]
pub struct Engine {
    pictures: Arc<Queue>,
    text: Arc<Queue>,
    describe: Arc<Queue>,
    shared: Arc<Shared>,
}

struct Shared {
    config: EngineConfig,
    status: Mutex<HashMap<Kind, EngineModel>>,
    /// "<sha256>|<device>|<card>" -> passed.
    self_tests: Mutex<HashMap<String, bool>>,
}

impl Engine {
    pub fn start(config: EngineConfig) -> Engine {
        crate::models::CPU_THREADS.store(config.cpu_threads, std::sync::atomic::Ordering::Relaxed);
        let self_tests = std::fs::read_to_string(&config.self_test_file).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
        let shared = Arc::new(Shared { config, status: Mutex::new(HashMap::new()), self_tests: Mutex::new(self_tests) });
        let spawn = |name: &str| {
            let (search, search_rx) = unbounded();
            // Bounded: indexing threads wait here instead of piling pictures up in memory.
            let (indexing, indexing_rx) = bounded(4);
            let shared = shared.clone();
            std::thread::Builder::new().name(name.into()).spawn(move || Worker { shared, models: HashMap::new(), failed: HashMap::new() }.run(search_rx, indexing_rx)).expect("start an inference thread");
            Arc::new(Queue { search, indexing })
        };
        Engine { pictures: spawn("smriti-pictures"), text: spawn("smriti-text"), describe: spawn("smriti-describe"), shared }
    }

    pub fn config(&self) -> &EngineConfig {
        &self.shared.config
    }

    fn ask<T>(&self, queue: &Queue, priority: Priority, job: impl FnOnce(Reply<T>) -> Job) -> Result<T> {
        let (tx, rx) = bounded(1);
        let sender = if priority == Priority::Search { &queue.search } else { &queue.indexing };
        sender.send(job(tx)).ok().context("the inference thread has stopped")?;
        rx.recv().ok().context("the inference thread has stopped")?
    }

    /// A 256 x 256 RGB picture (see `prep::sem`) to its SigLIP 2 vector.
    pub fn embed_image(&self, priority: Priority, rgb: Vec<u8>) -> Result<Vec<f32>> {
        self.ask(&self.pictures, priority, |r| Job::Sem(rgb, r))
    }

    /// A 224 x 224 RGB picture (see `prep::inst`) to its DINOv2 vector.
    pub fn embed_instance(&self, priority: Priority, rgb: Vec<u8>) -> Result<Vec<f32>> {
        self.ask(&self.pictures, priority, |r| Job::Inst(rgb, r))
    }

    /// A 512 x 512 RGB picture (see `prep::detector`) to the objects in it.
    pub fn detect(&self, priority: Priority, rgb: Vec<u8>) -> Result<Vec<Detection>> {
        self.ask(&self.pictures, priority, |r| Job::Detect(rgb, r))
    }

    /// A query to its SigLIP 2 vector. The text is lower-cased and trimmed here.
    pub fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
        self.ask(&self.text, Priority::Search, |r| Job::Text(crate::normalise_query(text), r))
    }

    /// A 768 x 768 RGB picture (see `prep::florence`) to a one-sentence caption and, with
    /// `read_text`, the text Florence-2 sees in it (Latin script only).
    pub fn describe(&self, priority: Priority, rgb: Vec<u8>, read_text: bool) -> Result<(String, Option<String>)> {
        self.ask(&self.describe, priority, |r| Job::Describe(rgb, read_text, r))
    }

    /// Where in a 768 x 768 RGB picture (see `prep::florence`) the thing an English phrase
    /// names is: boxes as x1, y1, x2, y2 in 0..1 of the picture.
    pub fn ground(&self, priority: Priority, rgb: Vec<u8>, phrase: &str) -> Result<Vec<[f32; 4]>> {
        self.ask(&self.describe, priority, |r| Job::Ground(rgb, phrase.to_owned(), r))
    }

    /// The lines of text in a picture at its full size, Bengali and Latin, each with how
    /// sure the reader is.
    pub fn read_text(&self, priority: Priority, picture: Arc<image::RgbImage>) -> Result<Vec<TextLine>> {
        self.ask(&self.describe, priority, |r| Job::Read(picture, r))
    }

    /// A caption or a query to its BGE-M3 vector.
    pub fn embed_caption(&self, priority: Priority, text: &str) -> Result<Vec<f32>> {
        self.ask(&self.text, priority, |r| Job::Caption(text.trim().to_owned(), r))
    }

    /// A Bengali query in English.
    pub fn translate(&self, text: &str) -> Result<String> {
        self.ask(&self.text, Priority::Search, |r| Job::Translate(text.trim().to_owned(), r))
    }

    fn queue(&self, kind: Kind) -> &Queue {
        match kind.thread() {
            "smriti-text" => &self.text,
            "smriti-describe" => &self.describe,
            _ => &self.pictures,
        }
    }

    /// Load a model now instead of at its first use.
    pub fn load(&self, kind: Kind) -> Result<()> {
        self.ask(self.queue(kind), Priority::Search, |r| Job::Load(kind, r))
    }

    /// Start loading a model without waiting for it.
    pub fn preload(&self, kind: Kind) {
        let (tx, _) = bounded(1);
        let _ = self.queue(kind).search.send(Job::Load(kind, tx));
    }

    pub fn reference(&self, kind: Kind) -> Result<Vec<f32>> {
        self.ask(self.queue(kind), Priority::Search, |r| Job::Reference(kind, r))
    }

    /// Close every session, giving the card's memory back.
    pub fn unload(&self) {
        for queue in [&self.pictures, &self.text, &self.describe] {
            let _ = self.ask(queue, Priority::Search, Job::Unload);
        }
    }

    /// Close the sessions of these models and give their memory back. A model that is
    /// asked for again is loaded again. Waits for the work already queued for them.
    pub fn release(&self, kinds: &[Kind]) {
        // None of them was ever loaded: nothing to close, and no waiting behind a model
        // that another thread is loading (the text model, when the app has just opened).
        if !self.shared.status.lock().unwrap().keys().any(|k| kinds.contains(k)) {
            return;
        }
        for queue in [&self.pictures, &self.text, &self.describe] {
            let _ = self.ask(queue, Priority::Indexing, |r| Job::Release(kinds.to_vec(), r));
        }
    }

    pub fn files_installed(&self, kinds: &[Kind]) -> bool {
        let c = &self.shared.config;
        let manifest = Manifest::bundled();
        kinds.iter().all(|k| k.files().iter().all(|id| manifest.file(id, c.profile).is_ok_and(|f| installed(&c.models_dir, f))))
    }

    /// What identifies the vectors a model writes: its file and the input recipe. Two indexes
    /// can be searched together only when these agree.
    pub fn space_tag(&self, kind: Kind) -> Result<String> {
        let file = Manifest::bundled().file(kind.id(), self.shared.config.profile)?;
        let recipe = match kind {
            Kind::Inst => "crop224",
            Kind::CapText => "first-token",
            _ => "squash256",
        };
        Ok(format!("{}:{recipe}", &file.sha256[..16]))
    }

    /// Numbers in a vector of this model, for the profile in use.
    pub fn dim(&self, kind: Kind) -> usize {
        match (kind, self.shared.config.profile) {
            (Kind::SemImage | Kind::SemText, Profile::Standard) => 1152,
            (Kind::CapText, _) => 1024,
            _ => 768,
        }
    }

    /// One line per model for Settings: loaded or not, on what, and the self-test.
    pub fn status(&self) -> Vec<EngineModel> {
        let known = self.shared.status.lock().unwrap();
        Kind::ALL
            .iter()
            .map(|k| {
                known.get(k).cloned().unwrap_or_else(|| EngineModel {
                    name: k.label().to_owned(),
                    state: if self.files_installed(&[*k]) { "not loaded" } else { "not downloaded" }.to_owned(),
                    device: None,
                    self_test: None,
                    note: None,
                })
            })
            .collect()
    }
}

struct Worker {
    shared: Arc<Shared>,
    models: HashMap<Kind, Model>,
    /// Models that failed to load: not tried again on every picture. One that failed for
    /// want of memory has the time it may be tried again, since memory comes back.
    failed: HashMap<Kind, (String, Option<std::time::Instant>)>,
}

/// How long a model that found no memory waits before it is tried again.
const MEMORY_RETRY: std::time::Duration = std::time::Duration::from_secs(30);

/// Whether a load failed because Windows or the graphics card had no memory to give.
/// "bad allocation" is what ONNX Runtime says when the PC's memory is used up.
pub fn out_of_memory(error: &str) -> bool {
    let e = error.to_lowercase();
    ["bad allocation", "bad_alloc", "out of memory", "not enough memory", "outofmemory", "8007000e", "not enough storage", "paging file is too small", "failed to allocate memory"].iter().any(|w| e.contains(w))
}

impl Worker {
    fn run(mut self, search: Receiver<Job>, indexing: Receiver<Job>) {
        loop {
            let job = match search.try_recv() {
                Ok(job) => job,
                Err(TryRecvError::Disconnected) => return,
                Err(TryRecvError::Empty) => select! {
                    recv(search) -> job => match job { Ok(job) => job, Err(_) => return },
                    recv(indexing) -> job => match job { Ok(job) => job, Err(_) => return },
                },
            };
            match job {
                Job::Sem(rgb, reply) => drop(reply.send(self.vision(Kind::SemImage, &rgb))),
                Job::Inst(rgb, reply) => drop(reply.send(self.vision(Kind::Inst, &rgb))),
                Job::Detect(rgb, reply) => drop(reply.send(self.model(Kind::Detector).and_then(|m| match m {
                    Model::Detector(d) => d.detect(&rgb),
                    _ => bail!("not a detector"),
                }))),
                Job::Text(text, reply) => drop(reply.send(self.model(Kind::SemText).and_then(|m| match m {
                    Model::Text(t) => t.embed(&text),
                    _ => bail!("not a text model"),
                }))),
                Job::Describe(rgb, read_text, reply) => drop(reply.send(self.model(Kind::Describer).and_then(|m| match m {
                    Model::Florence(f) => f.describe(&rgb, read_text),
                    _ => bail!("not a describer"),
                }))),
                Job::Ground(rgb, phrase, reply) => drop(reply.send(self.model(Kind::Describer).and_then(|m| match m {
                    Model::Florence(f) => f.ground(&rgb, &phrase),
                    _ => bail!("not a describer"),
                }))),
                Job::Read(picture, reply) => drop(reply.send(self.model(Kind::Reader).and_then(|m| match m {
                    Model::Reader(r) => r.read(&picture),
                    _ => bail!("not a text reader"),
                }))),
                Job::Caption(text, reply) => drop(reply.send(self.model(Kind::CapText).and_then(|m| match m {
                    Model::Caption(c) => c.embed(&text),
                    _ => bail!("not a caption encoder"),
                }))),
                Job::Translate(text, reply) => drop(reply.send(self.model(Kind::Translator).and_then(|m| match m {
                    Model::Translator(t) => t.translate(&text),
                    _ => bail!("not a translator"),
                }))),
                Job::Load(kind, reply) => drop(reply.send(self.model(kind).map(|_| ()))),
                Job::Reference(kind, reply) => drop(reply.send(self.open(kind, Device::Cpu).and_then(|mut m| m.signature()))),
                Job::Unload(reply) => {
                    self.models.clear();
                    self.failed.clear();
                    self.shared.status.lock().unwrap().retain(|k, _| !self.handles(*k));
                    drop(reply.send(Ok(())));
                }
                Job::Release(kinds, reply) => {
                    self.models.retain(|k, _| !kinds.contains(k));
                    self.shared.status.lock().unwrap().retain(|k, _| !(kinds.contains(k) && self.handles(*k)));
                    drop(reply.send(Ok(())));
                }
            }
        }
    }

    fn handles(&self, kind: Kind) -> bool {
        std::thread::current().name() == Some(kind.thread())
    }

    fn vision(&mut self, kind: Kind, rgb: &[u8]) -> Result<Vec<f32>> {
        match self.model(kind)? {
            Model::Vision(v) => v.embed(rgb),
            _ => bail!("not a picture encoder"),
        }
    }

    fn runtime(&self) -> Result<&'static Runtime> {
        crate::runtime(&self.shared.config.runtime_library)
    }

    fn open(&self, kind: Kind, device: Device) -> Result<Model> {
        let c = &self.shared.config;
        let manifest = Manifest::bundled();
        let file = manifest.file(kind.id(), c.profile)?;
        // The path of one of the model's files, which must be installed.
        let part = |id: &str| -> Result<PathBuf> {
            let f = manifest.file(id, c.profile)?;
            anyhow::ensure!(installed(&c.models_dir, f), "The model files are not downloaded yet.");
            Ok(c.models_dir.join(&f.local))
        };
        let optional = |id: &str| manifest.file(id, c.profile).ok().filter(|f| installed(&c.models_dir, f)).map(|f| c.models_dir.join(&f.local));
        let (rt, path) = (self.runtime()?, part(kind.id())?);
        Ok(match kind {
            Kind::Describer => {
                let files = FlorenceFiles {
                    vision: path,
                    embed: part("cap-embed")?,
                    encoder: part("cap-encoder")?,
                    decoder: part("cap-decoder")?,
                    split: optional("cap-dec-first").zip(optional("cap-dec-cache")),
                    tokenizer: part("cap-tokenizer")?,
                };
                // Whether the writing part is quicker on this card is found once and kept.
                let key = format!("{}|writer-on-card|{}", file.sha256, c.adapter);
                let known = self.shared.self_tests.lock().unwrap().get(&key).copied();
                let model = Florence::open(rt, &files, device, known)?;
                if let (None, Some(faster)) = (known, model.writer_faster_on_gpu) {
                    self.record(key, faster);
                }
                Model::Florence(model)
            }
            Kind::Reader => Model::Reader(Reader::open(rt, &part("text-det")?, &path, device)?),
            Kind::CapText => Model::Caption(CaptionEncoder::open(rt, &path, &part("cap-text-tokenizer")?, device)?),
            Kind::Translator => Model::Translator(Translator::open(rt, &path, &part("tr-decoder")?, &part("tr-tokenizer")?)?),
            Kind::SemImage => Model::Vision(Vision::sem(rt, &path, device)?),
            Kind::Inst => Model::Vision(Vision::inst(rt, &path, device)?),
            Kind::Detector => Model::Detector(Detector::open(rt, &path, device)?),
            Kind::SemText => {
                let tokenizer = Manifest::bundled().file("sem-tokenizer", c.profile)?;
                anyhow::ensure!(installed(&c.models_dir, tokenizer), "The model files are not downloaded yet.");
                Model::Text(Text::open(rt, &path, &c.models_dir.join(&tokenizer.local), device)?)
            }
        })
    }

    fn set_status(&self, kind: Kind, state: &str, device: Option<Device>, self_test: Option<bool>, note: Option<String>) {
        self.shared.status.lock().unwrap().insert(kind, EngineModel { name: kind.label().to_owned(), state: state.to_owned(), device: device.map(|d| d.name().to_owned()), self_test, note });
    }

    /// The model, loaded on first use. A model that prefers the graphics card is tried there
    /// first; if it fails to load there, or loads and fails the self-test, the processor
    /// takes over and Settings says so.
    fn model(&mut self, kind: Kind) -> Result<&mut Model> {
        match self.failed.get(&kind) {
            Some((_, Some(again))) if std::time::Instant::now() >= *again => drop(self.failed.remove(&kind)),
            Some((message, _)) => bail!("{message}"),
            None => {}
        }
        if !self.models.contains_key(&kind) {
            self.set_status(kind, "loading", None, None, None);
            match self.load(kind) {
                Ok((model, device, checked, note)) => {
                    self.set_status(kind, "ready", Some(device), checked, note);
                    self.models.insert(kind, model);
                }
                Err(e) => {
                    let raw = format!("{e:#}");
                    if out_of_memory(&raw) {
                        let message = format!("Not enough free memory to load {}. Close other programs; it is tried again by itself.", kind.label());
                        self.set_status(kind, "failed", None, None, Some(message.clone()));
                        self.failed.insert(kind, (message.clone(), Some(std::time::Instant::now() + MEMORY_RETRY)));
                        bail!("{message}");
                    }
                    self.set_status(kind, "failed", None, None, Some(raw.clone()));
                    self.failed.insert(kind, (raw, None));
                    return Err(e);
                }
            }
        }
        Ok(self.models.get_mut(&kind).expect("just loaded"))
    }

    fn load(&mut self, kind: Kind) -> Result<(Model, Device, Option<bool>, Option<String>)> {
        let c = self.shared.config.clone();
        let file = Manifest::bundled().file(kind.id(), c.profile)?;
        // SMRITI_FAIL_MEMORY=<model id> makes that model's first load in this run fail as it
        // does when the PC's memory is used up: the way to see the message and the retry.
        static FAILED_ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if std::env::var("SMRITI_FAIL_MEMORY").is_ok_and(|v| v == kind.id()) && !FAILED_ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
            bail!("load {}: bad allocation", file.local);
        }
        let reference = references().get(&file.sha256);
        let devices: &[Device] = if c.use_gpu && file.prefers_gpu() && self.runtime()?.gpu_provider { &[Device::Gpu, Device::Cpu] } else { &[Device::Cpu] };
        let mut note = None;
        for &device in devices {
            let last = device == Device::Cpu;
            let key = format!("{}|{}|{}", file.sha256, device.name(), if last { "" } else { c.adapter.as_str() });
            let known = self.shared.self_tests.lock().unwrap().get(&key).copied();
            if known == Some(false) && !last {
                note = Some("The self-test failed on the graphics card earlier, so this model runs on the processor.".to_owned());
                continue;
            }
            let mut model = match self.open(kind, device) {
                Ok(m) => m,
                Err(e) if !last => {
                    note = Some(format!("Could not load on the graphics card ({e:#}); running on the processor."));
                    continue;
                }
                Err(e) => return Err(e),
            };
            let passed = match (known, reference) {
                (Some(true), _) => Some(true),
                (_, None) => None,
                (_, Some(expected)) => {
                    // SMRITI_FAIL_GPU_SELFTEST=<model id> makes that model fail on the graphics
                    // card: the way to see the fallback work on a PC where nothing is wrong.
                    let forced = !last && std::env::var("SMRITI_FAIL_GPU_SELFTEST").is_ok_and(|v| v == kind.id());
                    let similarity = if forced { 0.0 } else { model.signature().map(|got| cosine(&got, expected)).unwrap_or(0.0) };
                    let passed = similarity >= SELF_TEST_COSINE;
                    self.record(key, passed);
                    if !passed {
                        if last {
                            bail!("{} failed its self-test on the processor (similarity {similarity:.4}). The model file may be damaged; download it again.", kind.label());
                        }
                        note = Some(format!("The self-test failed on the graphics card (similarity {similarity:.4}), so this model runs on the processor."));
                        continue;
                    }
                    Some(true)
                }
            };
            // Florence-2 is in two places at once: say where its second half is.
            if let Model::Florence(f) = &model {
                let writer = format!("the words are written on the {}", if f.writer == Device::Gpu { "graphics card" } else { "processor" });
                note = Some(note.map_or(writer.clone(), |n| format!("{n} {writer}")));
            }
            return Ok((model, device, passed, note));
        }
        bail!("{} could not be loaded", kind.label())
    }

    fn record(&self, key: String, passed: bool) {
        let mut all = self.shared.self_tests.lock().unwrap();
        all.insert(key, passed);
        if let Ok(text) = serde_json::to_string_pretty(&*all) {
            let _ = std::fs::write(&self.shared.config.self_test_file, text);
        }
    }
}

/// Reference answers by model file checksum, written by `smriti-cli selftest --write` from
/// runs on the processor.
fn references() -> &'static HashMap<String, Vec<f32>> {
    static REFERENCES: std::sync::OnceLock<HashMap<String, Vec<f32>>> = std::sync::OnceLock::new();
    REFERENCES.get_or_init(|| serde_json::from_str(include_str!("../selftest.json")).unwrap_or_default())
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_memory_failure_is_told_from_other_failures() {
        assert!(super::out_of_memory("load D:\\models\\text_model_fp16.onnx: Load model from D:\\models/text_model_fp16.onnx failed:bad allocation"));
        assert!(super::out_of_memory("Exception during initialization: 8007000E Not enough memory resources are available"));
        assert!(!super::out_of_memory("Protobuf parsing failed."));
        assert!(!super::out_of_memory("The model files are not downloaded yet."));
    }
}
