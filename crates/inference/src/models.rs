//! One struct per kind of model: its session, and the arithmetic before and after it.
use crate::{Device, Runtime, normalise, prep};
use anyhow::{Context, Result, bail};
use half::f16;
use ort::ep;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{DynValue, Tensor, TensorElementType};
use smriti_core::Detection;
use std::path::Path;

/// COCO labels by the detector's class index; the empty ones are ids COCO never used.
const LABELS: [&str; 91] = ["", "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant", "", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "", "backpack", "umbrella", "", "", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "", "dining table", "", "", "toilet", "", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"];

/// The length the SigLIP 2 text tower was trained with.
const TEXT_LENGTH: usize = 64;
const TEST_TEXT: &str = "a dog running on a beach, সৈকতে একটি কুকুর";

pub(crate) fn err(e: impl std::fmt::Display) -> anyhow::Error {
    anyhow::anyhow!("{e}")
}

/// The Processor setting: threads a session may use, 0 for the runtime's own choice. Read
/// when a model is loaded.
pub(crate) static CPU_THREADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The processor without the runtime's memory arena. The arena keeps every block it ever
/// asked for, sized for the largest input seen, and never gives one back: with the dozen
/// models of a scan loaded, that came to 16 GB of reserved memory on the development laptop
/// and the app was closed by Windows when the PC had less to give.
fn plain_cpu() -> ep::ExecutionProviderDispatch {
    ep::CPU::default().with_arena_allocator(false).build()
}

/// Open a model with every input dimension fixed. Phase 0: with free dimensions the graphics
/// card is barely faster than the processor, and below the full optimisation level one
/// model ran without error and gave a different vector.
pub(crate) fn open(rt: &Runtime, path: &Path, device: Device, dims: &[(&str, i64)]) -> Result<Session> {
    let mut b = Session::builder(&rt.env).map_err(err)?.with_optimization_level(GraphOptimizationLevel::Level3).map_err(err)?;
    let threads = CPU_THREADS.load(std::sync::atomic::Ordering::Relaxed);
    if threads > 0 {
        b = b.with_intra_threads(threads).map_err(err)?;
    }
    for (name, value) in dims {
        b = b.with_dimension_override(*name, *value).map_err(err)?;
    }
    if device == Device::Gpu {
        #[cfg(windows)]
        {
            b = b.with_memory_pattern(false).map_err(err)?.with_parallel_execution(false).map_err(err)?;
            let dml = ep::DirectML::default().with_performance_preference(ep::directml::PerformancePreference::HighPerformance).build().error_on_failure();
            b = b.with_execution_providers([dml, plain_cpu()]).map_err(|e| anyhow::anyhow!("the graphics card could not be used: {e}"))?;
        }
        #[cfg(not(windows))]
        bail!("no GPU provider on this platform yet");
    } else {
        b = b.with_execution_providers([plain_cpu()]).map_err(err)?;
    }
    b.commit_from_file(path).map_err(|e| anyhow::anyhow!("load {}: {e}", path.display()))
}

pub(crate) fn floats(v: &DynValue) -> Result<(Vec<i64>, Vec<f32>)> {
    Ok(match v.try_extract_tensor::<f32>() {
        Ok((shape, data)) => (shape.iter().copied().collect(), data.to_vec()),
        Err(_) => {
            let (shape, data) = v.try_extract_tensor::<f16>().map_err(err)?;
            (shape.iter().copied().collect(), data.iter().map(|x| x.to_f32()).collect())
        }
    })
}

/// Pixels as the model wants them: 0..1, normalised per channel, channel planes one after
/// another.
pub(crate) fn planes(rgb: &[u8], size: u32, mean: [f32; 3], std: [f32; 3]) -> Result<Vec<f32>> {
    let n = (size * size) as usize;
    anyhow::ensure!(rgb.len() == n * 3, "expected a {size} x {size} picture");
    let mut out = vec![0f32; 3 * n];
    for (i, p) in rgb.as_chunks::<3>().0.iter().enumerate() {
        for c in 0..3 {
            out[c * n + i] = (p[c] as f32 / 255.0 - mean[c]) / std[c];
        }
    }
    Ok(out)
}

struct PictureSession {
    session: Session,
    input: String,
    input_f16: bool,
    size: u32,
    mean: [f32; 3],
    std: [f32; 3],
}

impl PictureSession {
    fn open(rt: &Runtime, path: &Path, device: Device, size: u32, mean: [f32; 3], std: [f32; 3]) -> Result<PictureSession> {
        let session = open(rt, path, device, &[("batch_size", 1), ("num_channels", 3), ("height", size as i64), ("width", size as i64)])?;
        let first = session.inputs().first().context("the model has no input")?;
        let input_f16 = match first.dtype().tensor_type() {
            Some(TensorElementType::Float32) => false,
            Some(TensorElementType::Float16) => true,
            other => bail!("unexpected input type {other:?}"),
        };
        Ok(PictureSession { input: first.name().to_string(), session, input_f16, size, mean, std })
    }

    fn run(&mut self, rgb: &[u8]) -> Result<ort::session::SessionOutputs<'_>> {
        let data = planes(rgb, self.size, self.mean, self.std)?;
        let shape = [1usize, 3, self.size as usize, self.size as usize];
        let name = self.input.as_str();
        if self.input_f16 {
            let half: Vec<f16> = data.iter().map(|&x| f16::from_f32(x)).collect();
            self.session.run(ort::inputs![name => Tensor::from_array((shape, half)).map_err(err)?]).map_err(err)
        } else {
            self.session.run(ort::inputs![name => Tensor::from_array((shape, data)).map_err(err)?]).map_err(err)
        }
    }
}

/// A picture to one vector: SigLIP 2's image tower or DINOv2.
pub(crate) struct Vision {
    inner: PictureSession,
    output: String,
}

impl Vision {
    pub fn sem(rt: &Runtime, path: &Path, device: Device) -> Result<Vision> {
        Ok(Vision { inner: PictureSession::open(rt, path, device, prep::SEM_SIZE, [0.5; 3], [0.5; 3])?, output: "pooler_output".into() })
    }

    pub fn inst(rt: &Runtime, path: &Path, device: Device) -> Result<Vision> {
        Ok(Vision { inner: PictureSession::open(rt, path, device, prep::INST_SIZE, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])?, output: "last_hidden_state".into() })
    }

    /// The pooled vector, or the first token of a token sequence (DINOv2's class token),
    /// at unit length.
    pub fn embed(&mut self, rgb: &[u8]) -> Result<Vec<f32>> {
        let outputs = self.inner.run(rgb)?;
        let (shape, flat) = floats(&outputs[self.output.as_str()])?;
        let dim = *shape.last().context("the model returned nothing")? as usize;
        let mut v = flat[..dim].to_vec();
        anyhow::ensure!(v.iter().all(|x| x.is_finite()), "the model returned numbers that are not finite");
        normalise(&mut v);
        Ok(v)
    }
}

pub(crate) struct Detector {
    inner: PictureSession,
}

impl Detector {
    pub fn open(rt: &Runtime, path: &Path, device: Device) -> Result<Detector> {
        // This export takes pixels in 0..1 without the usual normalisation.
        Ok(Detector { inner: PictureSession::open(rt, path, device, prep::DETECTOR_SIZE, [0.0; 3], [1.0; 3])? })
    }

    /// Score and class of every query, and the boxes as x1, y1, x2, y2 in 0..1.
    fn raw(&mut self, rgb: &[u8]) -> Result<Vec<(f32, usize, [f32; 4])>> {
        let outputs = self.inner.run(rgb)?;
        let (shape, logits) = floats(&outputs["logits"])?;
        let (_, boxes) = floats(&outputs["pred_boxes"])?;
        let (queries, classes) = (shape[1] as usize, shape[2] as usize);
        Ok((0..queries)
            .map(|q| {
                let row = &logits[q * classes..(q + 1) * classes];
                let (class, &logit) = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).expect("at least one class");
                let b = &boxes[q * 4..q * 4 + 4];
                let clamp = |x: f32| x.clamp(0.0, 1.0);
                (1.0 / (1.0 + (-logit).exp()), class, [clamp(b[0] - b[2] / 2.0), clamp(b[1] - b[3] / 2.0), clamp(b[0] + b[2] / 2.0), clamp(b[1] + b[3] / 2.0)])
            })
            .collect())
    }

    /// Everything found with a score of 0.4 or more.
    pub fn detect(&mut self, rgb: &[u8]) -> Result<Vec<Detection>> {
        Ok(self
            .raw(rgb)?
            .into_iter()
            .filter(|(score, class, _)| *score >= smriti_core::MIN_DETECTION_SCORE && LABELS.get(*class).is_some_and(|l| !l.is_empty()))
            .map(|(score, class, bbox)| Detection { class_name: LABELS[class].to_owned(), score, bbox })
            .collect())
    }
}

pub(crate) struct Text {
    session: Session,
    tokenizer: tokenizers::Tokenizer,
    inputs: Vec<String>,
}

impl Text {
    pub fn open(rt: &Runtime, path: &Path, tokenizer: &Path, device: Device) -> Result<Text> {
        let session = open(rt, path, device, &[("batch_size", 1), ("sequence_length", TEXT_LENGTH as i64)])?;
        let tokenizer = tokenizers::Tokenizer::from_file(tokenizer).map_err(|e| anyhow::anyhow!("load {}: {e}", tokenizer.display()))?;
        let inputs = session.inputs().iter().map(|i| i.name().to_string()).collect();
        Ok(Text { session, tokenizer, inputs })
    }

    /// `text` is expected already lower-cased (see `normalise_query`). It is cut or padded
    /// with token 0 to the 64 tokens the model was trained with.
    pub fn embed(&mut self, text: &str) -> Result<Vec<f32>> {
        let encoded = self.tokenizer.encode(text, true).map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
        let mut ids: Vec<i64> = encoded.get_ids().iter().map(|&x| x as i64).collect();
        let real = ids.len().min(TEXT_LENGTH);
        ids.resize(TEXT_LENGTH, 0);
        let mut inputs: Vec<(std::borrow::Cow<str>, ort::session::SessionInputValue)> = Vec::new();
        for name in &self.inputs {
            let values = match name.as_str() {
                "input_ids" => ids.clone(),
                "attention_mask" => (0..TEXT_LENGTH).map(|k| (k < real) as i64).collect(),
                "token_type_ids" => vec![0; TEXT_LENGTH],
                other => bail!("unexpected model input {other}"),
            };
            inputs.push((name.clone().into(), Tensor::from_array(([1usize, TEXT_LENGTH], values)).map_err(err)?.into()));
        }
        let outputs = self.session.run(inputs).map_err(err)?;
        let (shape, flat) = floats(&outputs["pooler_output"])?;
        let dim = *shape.last().context("the model returned nothing")? as usize;
        let mut v = flat[..dim].to_vec();
        anyhow::ensure!(v.iter().all(|x| x.is_finite()), "the model returned numbers that are not finite");
        normalise(&mut v);
        Ok(v)
    }
}

// At most seven of these exist, for the life of the process.
#[allow(clippy::large_enum_variant)]
pub(crate) enum Model {
    Vision(Vision),
    Detector(Detector),
    Text(Text),
    Florence(crate::text_models::Florence),
    Reader(crate::text_models::Reader),
    Caption(crate::text_models::CaptionEncoder),
    Translator(crate::text_models::Translator),
}

impl Model {
    /// The model's answer to a fixed input, for the self-test: the same numbers on every PC
    /// where the model runs correctly.
    pub fn signature(&mut self) -> Result<Vec<f32>> {
        match self {
            Model::Vision(v) => v.embed(&prep::test_picture(v.inner.size)),
            Model::Text(t) => t.embed(TEST_TEXT),
            Model::Florence(f) => f.signature(),
            Model::Reader(r) => r.signature(),
            Model::Caption(c) => c.signature(),
            Model::Translator(t) => t.signature(),
            Model::Detector(d) => {
                let raw = d.raw(&prep::test_picture(prep::DETECTOR_SIZE))?;
                // Compared by direction, so put the scores and the boxes on one scale.
                Ok(raw.iter().flat_map(|(score, _, b)| [*score * 4.0, b[0], b[1], b[2], b[3]]).collect())
            }
        }
    }
}
