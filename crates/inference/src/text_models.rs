//! The models of the text side of an index: Florence-2 (a caption, and the Latin text in a
//! picture), the text finder and reader for Bengali and Latin lettering, and BGE-M3, which
//! turns a caption or a query into a vector.
use crate::models::{err, floats, open};
use crate::{Device, Runtime, normalise, prep};
use anyhow::{Context, Result, bail};
use fast_image_resize as fr;
use half::f16;
use image::RgbImage;
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Tensor, TensorElementType};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokenizers::Tokenizer;

type Inputs<'a> = Vec<(Cow<'a, str>, SessionInputValue<'a>)>;
/// A tensor's shape and its numbers.
type Blob = (Vec<usize>, Vec<f32>);

/// A session, and which of its inputs take 16-bit floats.
struct Net {
    session: Session,
    half_inputs: HashSet<String>,
    inputs: Vec<String>,
    outputs: Vec<String>,
}

impl Net {
    fn open(rt: &Runtime, path: &Path, device: Device, dims: &[(&str, i64)]) -> Result<Net> {
        let session = open(rt, path, device, dims)?;
        let half_inputs = session.inputs().iter().filter(|i| i.dtype().tensor_type() == Some(TensorElementType::Float16)).map(|i| i.name().to_string()).collect();
        let inputs = session.inputs().iter().map(|i| i.name().to_string()).collect();
        let outputs = session.outputs().iter().map(|o| o.name().to_string()).collect();
        Ok(Net { session, half_inputs, inputs, outputs })
    }

    /// Numbers as the named input wants them: 32-bit floats, or 16-bit for a model exported so.
    fn value(&self, name: &str, shape: &[usize], data: &[f32]) -> Result<DynValue> {
        Ok(if self.half_inputs.contains(name) {
            Tensor::from_array((shape.to_vec(), data.iter().map(|&x| f16::from_f32(x)).collect::<Vec<f16>>())).map_err(err)?.into_dyn()
        } else {
            Tensor::from_array((shape.to_vec(), data.to_vec())).map_err(err)?.into_dyn()
        })
    }
}

fn blob(v: &DynValue) -> Result<Blob> {
    let (shape, data) = floats(v)?;
    Ok((shape.iter().map(|&x| x as usize).collect(), data))
}

fn tokenizer(path: &Path) -> Result<Tokenizer> {
    Tokenizer::from_file(path).map_err(|e| anyhow::anyhow!("load {}: {e}", path.display()))
}

// ---- Florence-2 ----------------------------------------------------------------------------

pub const FLORENCE_SIZE: u32 = 768;
const CAPTION_PROMPT: &str = "What does the image describe?";
const TEXT_PROMPT: &str = "What is the text in the image?";
/// A short caption is 8 to 20 tokens; the cut only stops a model that will not end.
const CAPTION_TOKENS: usize = 48;
const TEXT_TOKENS: usize = 192;
const GROUND_PROMPT: &str = "Locate the phrases in the caption: ";
/// A phrase and four numbers per box: room for a handful of boxes.
const GROUND_TOKENS: usize = 64;

/// The boxes in Florence-2's answer to a grounding question. It writes each as four
/// tokens, <loc_x1><loc_y1><loc_x2><loc_y2>, in thousandths of the picture's width and height.
pub(crate) fn boxes(answer: &str) -> Vec<[f32; 4]> {
    let numbers: Vec<Option<f32>> = answer.split("<loc_").skip(1).map(|part| part.split('>').next().and_then(|n| n.parse::<f32>().ok())).collect();
    let mut out: Vec<[f32; 4]> = Vec::new();
    for four in numbers.as_chunks::<4>().0 {
        if let [Some(x1), Some(y1), Some(x2), Some(y2)] = *four {
            let b = [x1 / 1000.0, y1 / 1000.0, (x2 / 1000.0).min(1.0), (y2 / 1000.0).min(1.0)];
            if b[2] > b[0] && b[3] > b[1] && !out.contains(&b) {
                out.push(b);
            }
        }
    }
    out
}
/// Both the first and the end-of-text token of this model.
const EOS: i64 = 2;

pub struct FlorenceFiles {
    pub vision: PathBuf,
    pub embed: PathBuf,
    pub encoder: PathBuf,
    /// The decoder as published: both branches in one file. Correct on the processor only.
    pub decoder: PathBuf,
    /// The same decoder cut in two, which is what DirectML runs correctly. Used when both are there.
    pub split: Option<(PathBuf, PathBuf)>,
    pub tokenizer: PathBuf,
}

enum Decoder {
    Merged(Net),
    Split(Net, Net),
}

pub(crate) struct Florence {
    vision: Net,
    embed: Net,
    encoder: Net,
    decoder: Decoder,
    tokenizer: Tokenizer,
    /// Where the part that writes the words runs, and why, for Settings.
    pub writer: Device,
    pub writer_faster_on_gpu: Option<bool>,
}

impl Florence {
    /// `device` is where the picture part runs. The part that writes the words runs on the
    /// processor unless the cut decoder files are installed, give the same words on the
    /// graphics card, and are faster there; `known` is that answer from an earlier run.
    pub fn open(rt: &Runtime, files: &FlorenceFiles, device: Device, known: Option<bool>) -> Result<Florence> {
        let size = FLORENCE_SIZE as i64;
        let vision = Net::open(rt, &files.vision, device, &[("batch_size", 1), ("height", size), ("width", size)])?;
        let embed = Net::open(rt, &files.embed, Device::Cpu, &[])?;
        let encoder = Net::open(rt, &files.encoder, Device::Cpu, &[("batch_size", 1)])?;
        let merged = |rt| Net::open(rt, &files.decoder, Device::Cpu, &[("batch_size", 1)]).map(Decoder::Merged);
        let forced = std::env::var("SMRITI_DESCRIBER_WRITER").ok();
        let try_gpu = device == Device::Gpu && files.split.is_some() && forced.as_deref() != Some("cpu") && (known != Some(false) || forced.as_deref() == Some("gpu"));
        let mut model = Florence { vision, embed, encoder, decoder: merged(rt)?, tokenizer: tokenizer(&files.tokenizer)?, writer: Device::Cpu, writer_faster_on_gpu: None };
        if !try_gpu {
            return Ok(model);
        }
        let (first, cache) = files.split.as_ref().expect("checked above");
        let split = (|| Ok::<_, anyhow::Error>(Decoder::Split(Net::open(rt, first, Device::Gpu, &[("batch_size", 1)])?, Net::open(rt, cache, Device::Gpu, &[("batch_size", 1)])?)))();
        let Ok(split) = split else {
            model.writer_faster_on_gpu = Some(false);
            return Ok(model);
        };
        // The same picture through both: the words must be the same, and the card must be quicker.
        let features = model.features(&prep::test_picture(FLORENCE_SIZE))?;
        let timed = |m: &mut Florence| -> Result<(Vec<i64>, f64)> {
            m.generate(&features, CAPTION_PROMPT, 4)?;
            let t = Instant::now();
            Ok((m.generate(&features, CAPTION_PROMPT, 24)?, t.elapsed().as_secs_f64()))
        };
        let (cpu_ids, cpu_s) = timed(&mut model)?;
        let on_cpu = std::mem::replace(&mut model.decoder, split);
        let faster = match timed(&mut model) {
            Ok((gpu_ids, gpu_s)) => gpu_ids == cpu_ids && (gpu_s < cpu_s || forced.as_deref() == Some("gpu")),
            Err(_) => false,
        };
        model.writer_faster_on_gpu = Some(faster);
        if faster {
            model.writer = Device::Gpu;
        } else {
            model.decoder = on_cpu;
        }
        Ok(model)
    }

    /// What the picture part makes of a 768 x 768 RGB picture (see `prep::florence`).
    fn features(&mut self, rgb: &[u8]) -> Result<Blob> {
        let size = FLORENCE_SIZE as usize;
        let data = crate::models::planes(rgb, FLORENCE_SIZE, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])?;
        let input = self.vision.value("pixel_values", &[1, 3, size, size], &data)?;
        let out = self.vision.session.run(ort::inputs!["pixel_values" => input]).map_err(err)?;
        blob(&out["image_features"])
    }

    fn embed(&mut self, ids: &[i64]) -> Result<Blob> {
        let out = self.embed.session.run(ort::inputs!["input_ids" => Tensor::from_array(([1usize, ids.len()], ids.to_vec())).map_err(err)?]).map_err(err)?;
        blob(&out["inputs_embeds"])
    }

    /// The token ids the model writes for a prompt about a picture: greedy, with its rule
    /// that no three tokens are written twice.
    fn generate(&mut self, features: &Blob, prompt: &str, max_new: usize) -> Result<Vec<i64>> {
        let ids: Vec<i64> = self.tokenizer.encode(prompt, true).map_err(|e| anyhow::anyhow!("tokenize: {e}"))?.get_ids().iter().map(|&x| x as i64).collect();
        let words = self.embed(&ids)?;
        // The encoder reads the picture's tokens followed by the prompt's.
        let seq = features.0[1] + words.0[1];
        let width = features.0[2];
        let mut joined = features.1.clone();
        joined.extend_from_slice(&words.1);
        let mask = vec![1i64; seq];
        let memory = {
            let input = self.encoder.value("inputs_embeds", &[1, seq, width], &joined)?;
            let out = self.encoder.session.run(ort::inputs!["inputs_embeds" => input, "attention_mask" => Tensor::from_array(([1usize, seq], mask.clone())).map_err(err)?]).map_err(err)?;
            blob(&out["last_hidden_state"])?
        };

        let mut out_ids: Vec<i64> = Vec::new();
        let mut last = EOS;
        // The decoder's memory of its own earlier steps, by input name; and the entries about
        // the encoder's output, which are made by the first step and never change.
        let mut past: HashMap<String, Blob> = HashMap::new();
        let mut fixed: HashMap<String, DynValue> = HashMap::new();
        let mask_value = Tensor::from_array(([1usize, seq], mask)).map_err(err)?.into_dyn();
        let mut memory_values: Vec<Option<DynValue>> = vec![None, None];
        for step in 0..max_new {
            let word = self.embed(&[last])?;
            let (which, net) = match &mut self.decoder {
                Decoder::Merged(net) => (0, net),
                Decoder::Split(first, cache) => {
                    if step == 0 {
                        (0, first)
                    } else {
                        (1, cache)
                    }
                }
            };
            if memory_values[which].is_none() {
                memory_values[which] = Some(net.value("encoder_hidden_states", &memory.0, &memory.1)?);
            }
            let mut inputs: Inputs = Vec::new();
            for name in &net.inputs {
                let value: SessionInputValue = match name.as_str() {
                    "inputs_embeds" => net.value(name, &word.0, &word.1)?.into(),
                    "encoder_hidden_states" => memory_values[which].as_ref().expect("made above").view().into(),
                    "encoder_attention_mask" => mask_value.view().into(),
                    "use_cache_branch" => Tensor::from_array(([1usize], vec![step > 0])).map_err(err)?.into_dyn().into(),
                    x if fixed.contains_key(x) => fixed[x].view().into(),
                    x if x.starts_with("past_key_values") => match past.get(x) {
                        Some(b) => net.value(x, &b.0, &b.1)?.into(),
                        // Before the first step there is no memory: twelve heads of nothing.
                        None => net.value(x, &[1, 12, 0, 64], &[])?.into(),
                    },
                    x => bail!("unexpected decoder input {x}"),
                };
                inputs.push((name.clone().into(), value));
            }
            let outputs = net.session.run(inputs).map_err(err)?;
            let (shape, logits) = blob(&outputs["logits"])?;
            let vocab = *shape.last().context("the decoder returned nothing")?;
            let row = &logits[logits.len() - vocab..];
            let mut banned: Vec<usize> = Vec::new();
            if let [.., p, q] = out_ids[..] {
                banned.extend(out_ids.windows(3).filter(|w| w[0] == p && w[1] == q).map(|w| w[2] as usize));
            }
            let best = row.iter().enumerate().filter(|(k, _)| !banned.contains(k)).max_by(|a, b| a.1.total_cmp(b.1)).map(|(k, _)| k as i64).context("the decoder returned nothing")?;
            for name in &net.outputs {
                let Some(rest) = name.strip_prefix("present") else { continue };
                let about_encoder = rest.contains("encoder");
                // After the first step the entries about the encoder come back empty.
                if about_encoder && step > 0 {
                    continue;
                }
                let key = format!("past_key_values{rest}");
                let b = blob(&outputs[name.as_str()])?;
                if about_encoder {
                    fixed.insert(key, Tensor::from_array((b.0, b.1)).map_err(err)?.into_dyn());
                } else {
                    past.insert(key, b);
                }
            }
            drop(outputs);
            // The cut files may take the fixed entries as 16-bit floats: made again for them.
            if step == 0
                && let Decoder::Split(_, cache) = &self.decoder
                && !cache.half_inputs.is_empty()
            {
                for (name, value) in fixed.iter_mut().filter(|(n, _)| cache.half_inputs.contains(*n)) {
                    let b = blob(value)?;
                    *value = cache.value(name, &b.0, &b.1)?;
                }
            }
            last = best;
            if last == EOS && step > 0 {
                break;
            }
            out_ids.push(last);
        }
        Ok(out_ids)
    }

    fn text_of(&self, ids: &[i64]) -> Result<String> {
        let ids: Vec<u32> = ids.iter().map(|&x| x as u32).collect();
        let raw = self.tokenizer.decode(&ids, false).map_err(|e| anyhow::anyhow!("decode: {e}"))?;
        Ok(raw.replace("<s>", "").replace("</s>", "").replace("<pad>", "").trim().to_owned())
    }

    /// A one-sentence caption of a 768 x 768 picture and, when asked, the text seen in it.
    /// The picture part runs once for both.
    pub fn describe(&mut self, rgb: &[u8], read_text: bool) -> Result<(String, Option<String>)> {
        let features = self.features(rgb)?;
        let ids = self.generate(&features, CAPTION_PROMPT, CAPTION_TOKENS)?;
        let caption = self.text_of(&ids)?;
        let text = if read_text {
            let ids = self.generate(&features, TEXT_PROMPT, TEXT_TOKENS)?;
            Some(self.text_of(&ids)?)
        } else {
            None
        };
        Ok((caption, text))
    }

    /// Where in a 768 x 768 picture the thing a phrase names is: boxes as x1, y1, x2, y2 in
    /// 0..1. English phrases only. Empty when the model points at nothing.
    pub fn ground(&mut self, rgb: &[u8], phrase: &str) -> Result<Vec<[f32; 4]>> {
        let features = self.features(rgb)?;
        let ids = self.generate(&features, &format!("{GROUND_PROMPT}{}", phrase.trim()), GROUND_TOKENS)?;
        Ok(boxes(&self.text_of(&ids)?))
    }

    /// The picture part's answer to the test picture, averaged over its tokens.
    pub fn signature(&mut self) -> Result<Vec<f32>> {
        let (shape, data) = self.features(&prep::test_picture(FLORENCE_SIZE))?;
        let (tokens, width) = (shape[1], shape[2]);
        let mut mean = vec![0f32; width];
        for row in data.chunks_exact(width) {
            for (m, x) in mean.iter_mut().zip(row) {
                *m += x / tokens as f32;
            }
        }
        Ok(mean)
    }
}

// ---- Text in a picture ---------------------------------------------------------------------

/// The finder sees the picture scaled so that its longer side is at most this.
const FINDER_SIDE: f64 = 960.0;
/// A region lower than this in the picture's own pixels is not read: it comes back as noise.
const MIN_LINE_HEIGHT: f64 = 16.0;
/// Regions read per picture, the largest first. A page of small print has hundreds.
const MAX_LINES: usize = 40;
/// Widths the reader is loaded for on the graphics card; a line is padded to the next one.
const GPU_WIDTHS: [usize; 3] = [256, 512, 1024];
const LINE_HEIGHT: usize = 64;

/// One line of text found in a picture.
#[derive(Clone, Debug)]
pub struct TextLine {
    pub text: String,
    /// 0 to 1: the mean certainty over the characters read.
    pub confidence: f32,
    /// x1 y1 x2 y2 in 0..1.
    pub bbox: [f32; 4],
}

pub(crate) struct Reader {
    rt: &'static Runtime,
    finder: Session,
    reader_path: PathBuf,
    device: Device,
    /// Reader sessions by input width; 0 is the one that takes any width (the processor's).
    readers: HashMap<usize, Session>,
    chars: Vec<char>,
}

/// Python's round(): halves go to the even neighbour. The models were tested with it.
fn round_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 { r - x.signum() } else { r }
}

/// Boxes (x0, y0, x1, y1, pixel count) of the connected regions of a map.
fn components(mask: &[bool], w: usize, h: usize) -> Vec<(usize, usize, usize, usize, usize)> {
    let mut seen = vec![false; mask.len()];
    let mut out = Vec::new();
    for start in 0..mask.len() {
        if !mask[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        let mut stack = vec![start];
        let (mut x0, mut x1, mut y0, mut y1, mut n) = (start % w, start % w, start / w, start / w, 0usize);
        while let Some(p) = stack.pop() {
            let (cx, cy) = (p % w, p / w);
            n += 1;
            (x0, x1, y0, y1) = (x0.min(cx), x1.max(cx), y0.min(cy), y1.max(cy));
            let mut push = |q: usize| {
                if mask[q] && !seen[q] {
                    seen[q] = true;
                    stack.push(q);
                }
            };
            if cy + 1 < h {
                push(p + w);
            }
            if cy > 0 {
                push(p - w);
            }
            if cx + 1 < w {
                push(p + 1);
            }
            if cx > 0 {
                push(p - 1);
            }
        }
        out.push((x0, y0, x1 + 1, y1 + 1, n));
    }
    out
}

impl Reader {
    pub fn open(rt: &'static Runtime, finder: &Path, reader: &Path, device: Device) -> Result<Reader> {
        // The table is read code point by code point: normalising it would split three letters.
        let chars: Vec<char> = include_str!("bengali_chars.txt").chars().collect();
        anyhow::ensure!(chars.len() == 169, "the character table has {} characters, expected 169", chars.len());
        let mut r = Reader { rt, finder: open(rt, finder, device, &[])?, reader_path: reader.to_path_buf(), device, readers: HashMap::new(), chars };
        r.reader(if device == Device::Gpu { GPU_WIDTHS[0] } else { 0 })?;
        Ok(r)
    }

    fn reader(&mut self, width: usize) -> Result<&mut Session> {
        if !self.readers.contains_key(&width) {
            let dims: &[(&str, i64)] = if width == 0 { &[] } else { &[("batch_size", 1), ("width", width as i64)] };
            self.readers.insert(width, open(self.rt, &self.reader_path, self.device, dims)?);
        }
        Ok(self.readers.get_mut(&width).expect("just opened"))
    }

    /// The finder's map for a picture already at a size it takes (multiples of 32).
    fn map(&mut self, rgb: &[u8], w: usize, h: usize) -> Result<Vec<f32>> {
        // The model wants blue, green, red; the mean and deviation are applied in that order.
        let (mean, std) = ([0.485f32, 0.456, 0.406], [0.229f32, 0.224, 0.225]);
        let n = w * h;
        let mut data = vec![0f32; 3 * n];
        for k in 0..n {
            for c in 0..3 {
                data[c * n + k] = (rgb[k * 3 + 2 - c] as f32 / 255.0 - mean[c]) / std[c];
            }
        }
        let name = self.finder.inputs()[0].name().to_string();
        let outputs = self.finder.run(ort::inputs![name.as_str() => Tensor::from_array(([1usize, 3, h, w], data)).map_err(err)?]).map_err(err)?;
        Ok(floats(&outputs[0])?.1)
    }

    /// Text regions as x0 y0 x1 y1 in the picture's own pixels.
    fn find(&mut self, img: &RgbImage) -> Result<Vec<[f64; 4]>> {
        let (w, h) = (img.width() as f64, img.height() as f64);
        let s = (FINDER_SIDE / w.max(h)).min(1.0);
        let nw = (round_even(w * s / 32.0) * 32.0).max(32.0) as usize;
        let nh = (round_even(h * s / 32.0) * 32.0).max(32.0) as usize;
        let small = prep::resize(img, nw as u32, nh as u32, fr::FilterType::Bilinear);
        let prob = self.map(small.as_raw(), nw, nh)?;
        let mask: Vec<bool> = prob.iter().map(|&p| p > 0.3).collect();
        let mut boxes = Vec::new();
        for (x0, y0, x1, y1, count) in components(&mask, nw, nh) {
            let (bw, bh) = ((x1 - x0) as f64, (y1 - y0) as f64);
            let sum: f64 = (y0..y1).map(|y| prob[y * nw + x0..y * nw + x1].iter().map(|&p| p as f64).sum::<f64>()).sum();
            if count < 20 || sum / (bw * bh) < 0.5 {
                continue;
            }
            // The map is the text region shrunk; grow each box back by the same rule.
            let d = bw * bh * 1.5 / (2.0 * (bw + bh));
            let (fx, fy) = (w / nw as f64, h / nh as f64);
            boxes.push([((x0 as f64 - d) * fx).max(0.0), ((y0 as f64 - d) * fy).max(0.0), ((x1 as f64 + d) * fx).min(w), ((y1 as f64 + d) * fy).min(h)]);
        }
        Ok(boxes)
    }

    /// The reader's answer for a grey strip 64 pixels high: per step, the best class and how
    /// sure the model is of it.
    fn steps(&mut self, strip: &[u8], width: usize) -> Result<Vec<(usize, f32)>> {
        let session_width = if self.device == Device::Gpu { GPU_WIDTHS.into_iter().find(|&g| g >= width).unwrap_or(GPU_WIDTHS[2]) } else { 0 };
        let full = if session_width == 0 { width } else { session_width };
        // On the right, the strip's last column is repeated up to the session's width.
        let mut data = vec![0f32; LINE_HEIGHT * full];
        for y in 0..LINE_HEIGHT {
            for x in 0..full {
                data[y * full + x] = (strip[y * width + x.min(width - 1)] as f32 / 255.0 - 0.5) / 0.5;
            }
        }
        let outputs = self.reader(session_width)?.run(ort::inputs!["input" => Tensor::from_array(([1usize, 1, LINE_HEIGHT, full], data)).map_err(err)?]).map_err(err)?;
        let (shape, p) = floats(&outputs[0])?;
        let (steps, classes) = (shape[1] as usize, shape[2] as usize);
        // Steps that belong to the padding are left out.
        let steps = if full > width { (steps * width).div_ceil(full) } else { steps };
        Ok((0..steps)
            .map(|t| {
                let row = &p[t * classes..(t + 1) * classes];
                let (best, top) = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(k, v)| (k, *v)).expect("at least one class");
                // The model gives scores; the share of the best one is its certainty.
                let total: f32 = row.iter().map(|v| (v - top).exp()).sum();
                (best, 1.0 / total)
            })
            .collect())
    }

    /// The text of one region, with its certainty.
    fn read_region(&mut self, img: &RgbImage, b: &[f64; 4]) -> Result<(String, f32)> {
        let (x0, y0, x1, y1) = (b[0] as u32, b[1] as u32, b[2] as u32, b[3] as u32);
        let (cw, ch) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
        if cw == 0 || ch == 0 {
            return Ok((String::new(), 0.0));
        }
        // Grey as Pillow's "L", which the model was tested with.
        let mut grey = Vec::with_capacity((cw * ch) as usize);
        for y in y0..y1 {
            for x in x0..x1 {
                let p = img.get_pixel(x, y);
                grey.push(((19595 * p[0] as u32 + 38470 * p[1] as u32 + 7471 * p[2] as u32 + 0x8000) >> 16) as u8);
            }
        }
        let limit = if self.device == Device::Gpu { GPU_WIDTHS[2] } else { 2048 };
        let width = (round_even(cw as f64 * LINE_HEIGHT as f64 / ch as f64).max(16.0) as usize).min(limit);
        let src = fr::images::ImageRef::new(cw, ch, &grey, fr::PixelType::U8).map_err(err)?;
        let mut dst = fr::images::Image::new(width as u32, LINE_HEIGHT as u32, fr::PixelType::U8);
        fr::Resizer::new().resize(&src, &mut dst, &fr::ResizeOptions::new().resize_alg(fr::ResizeAlg::Convolution(fr::FilterType::CatmullRom))).map_err(err)?;
        let steps = self.steps(dst.buffer(), width)?;
        let (mut text, mut last, mut sure, mut letters) = (String::new(), 0usize, 0f32, 0u32);
        for (best, certainty) in steps {
            if best != 0 && best != last {
                text.push(self.chars[best - 1]);
                sure += certainty;
                letters += 1;
            }
            last = best;
        }
        Ok((text.trim().to_owned(), if letters == 0 { 0.0 } else { sure / letters as f32 }))
    }

    /// Every line of text found in the picture, top to bottom. Nothing is filtered by
    /// certainty here; the caller decides what is worth keeping.
    pub fn read(&mut self, img: &RgbImage) -> Result<Vec<TextLine>> {
        let mut boxes: Vec<[f64; 4]> = self.find(img)?.into_iter().filter(|b| b[3] - b[1] >= MIN_LINE_HEIGHT).collect();
        boxes.sort_by(|a, b| ((b[2] - b[0]) * (b[3] - b[1])).total_cmp(&((a[2] - a[0]) * (a[3] - a[1]))));
        boxes.truncate(MAX_LINES);
        boxes.sort_by(|a, b| (round_even(a[1] / 20.0), a[0]).partial_cmp(&(round_even(b[1] / 20.0), b[0])).unwrap_or(std::cmp::Ordering::Equal));
        let (w, h) = (img.width() as f64, img.height() as f64);
        let mut lines = Vec::new();
        for b in boxes {
            let (text, confidence) = self.read_region(img, &b)?;
            if !text.is_empty() {
                lines.push(TextLine { text, confidence, bbox: [(b[0] / w) as f32, (b[1] / h) as f32, (b[2] / w) as f32, (b[3] / h) as f32] });
            }
        }
        Ok(lines)
    }

    /// The finder's map of the test picture in coarse blocks, then the reader's certainties
    /// for a drawn strip: each part at unit length, so that both count.
    pub fn signature(&mut self) -> Result<Vec<f32>> {
        let size = 512usize;
        let map = self.map(&prep::test_picture(size as u32), size, size)?;
        let mut blocks = vec![0f32; 32 * 32];
        for (i, p) in map.iter().take(size * size).enumerate() {
            blocks[(i / size / 16) * 32 + (i % size) / 16] += p;
        }
        // A constant is added so that an empty map still has a direction to compare.
        blocks.push(256.0);
        normalise(&mut blocks);
        let width = GPU_WIDTHS[0];
        let strip: Vec<u8> = (0..LINE_HEIGHT * width)
            .map(|i| {
                let (x, y) = (i % width, i / width);
                if (x / 12 + y / 20) % 3 == 0 || (x % 40 < 6 && y > 10 && y < 54) { 20 } else { 235 }
            })
            .collect();
        let mut certainty: Vec<f32> = self.steps(&strip, width)?.into_iter().flat_map(|(best, sure)| [sure, best as f32 / 169.0]).collect();
        normalise(&mut certainty);
        blocks.extend(certainty);
        Ok(blocks)
    }
}

// ---- BGE-M3 --------------------------------------------------------------------------------

/// Tokens read from a caption or a query on the processor, where any length runs.
const CAPTION_LENGTH: usize = 256;
/// The one length the graphics card's session is loaded for.
const CAPTION_LENGTH_GPU: usize = 128;
const PAD: i64 = 1;
const TEST_TEXT: &str = "A dog running on a beach. সৈকতে একটি কুকুর দৌড়াচ্ছে।";

pub(crate) struct CaptionEncoder {
    session: Session,
    tokenizer: Tokenizer,
    inputs: Vec<String>,
    /// Set on the graphics card: every text is cut or padded to this many tokens.
    fixed: Option<usize>,
}

impl CaptionEncoder {
    pub fn open(rt: &Runtime, path: &Path, tokenizer_path: &Path, device: Device) -> Result<CaptionEncoder> {
        let fixed = (device == Device::Gpu).then_some(CAPTION_LENGTH_GPU);
        let dims: Vec<(&str, i64)> = fixed.map(|n| vec![("batch_size", 1), ("sequence_length", n as i64)]).unwrap_or_default();
        let session = open(rt, path, device, &dims)?;
        let inputs = session.inputs().iter().map(|i| i.name().to_string()).collect();
        Ok(CaptionEncoder { session, tokenizer: tokenizer(tokenizer_path)?, inputs, fixed })
    }

    /// A caption or a query to a vector of unit length: the first token of the last layer.
    pub fn embed(&mut self, text: &str) -> Result<Vec<f32>> {
        let encoded = self.tokenizer.encode(text, true).map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
        let mut ids: Vec<i64> = encoded.get_ids().iter().map(|&x| x as i64).collect();
        let limit = self.fixed.unwrap_or(CAPTION_LENGTH);
        if ids.len() > limit {
            // Keep the closing token the model expects at the end.
            let end = *ids.last().expect("longer than the limit");
            ids.truncate(limit);
            ids[limit - 1] = end;
        }
        let real = ids.len();
        if let Some(n) = self.fixed {
            ids.resize(n, PAD);
        }
        let n = ids.len();
        let mut inputs: Inputs = Vec::new();
        for name in &self.inputs {
            let values: Vec<i64> = match name.as_str() {
                "input_ids" => ids.clone(),
                "attention_mask" => (0..n).map(|k| (k < real) as i64).collect(),
                "token_type_ids" => vec![0; n],
                other => bail!("unexpected model input {other}"),
            };
            inputs.push((name.clone().into(), Tensor::from_array(([1usize, n], values)).map_err(err)?.into()));
        }
        let outputs = self.session.run(inputs).map_err(err)?;
        let (shape, flat) = floats(&outputs[0])?;
        let dim = *shape.last().context("the model returned nothing")? as usize;
        let mut v = flat[..dim].to_vec();
        anyhow::ensure!(v.iter().all(|x| x.is_finite()), "the model returned numbers that are not finite");
        normalise(&mut v);
        Ok(v)
    }

    pub fn signature(&mut self) -> Result<Vec<f32>> {
        self.embed(TEST_TEXT)
    }
}

// ---- Bengali to English --------------------------------------------------------------------

/// opus-mt-bn-en (Marian): the token every answer starts from, which is never an answer
/// itself, and the token that ends one. From the model's config.json.
const TR_START: i64 = 63596;
const TR_EOS: i64 = 0;
const TR_HEADS: usize = 8;
const TR_HEAD_WIDTH: usize = 64;
/// A query is a few words. The cuts only stop a text that is not a query.
const TR_TOKENS_IN: usize = 96;
const TR_TOKENS_OUT: usize = 64;
const TR_TEST_TEXT: &str = "সৈকতে একটি কুকুর দৌড়াচ্ছে";

/// A Bengali query to English, on the processor: the 8-bit files answer in tens of
/// milliseconds there.
pub(crate) struct Translator {
    encoder: Session,
    decoder: Session,
    tokenizer: Tokenizer,
    /// The decoder's inputs that hold its memory of earlier steps.
    pasts: Vec<String>,
}

impl Translator {
    pub fn open(rt: &Runtime, encoder: &Path, decoder: &Path, tokenizer_path: &Path) -> Result<Translator> {
        // This export's tokenizer.json has an empty "Precompiled" normaliser, which the
        // tokenizers crate refuses. NFKC stands in for SentencePiece's own normalisation.
        let mut json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(tokenizer_path).with_context(|| format!("read {}", tokenizer_path.display()))?)?;
        if json["normalizer"]["precompiled_charsmap"].is_null() {
            json["normalizer"] = serde_json::json!({"type": "NFKC"});
        }
        let tokenizer = Tokenizer::from_bytes(serde_json::to_vec(&json)?).map_err(|e| anyhow::anyhow!("load {}: {e}", tokenizer_path.display()))?;
        let encoder = open(rt, encoder, Device::Cpu, &[])?;
        let decoder = open(rt, decoder, Device::Cpu, &[])?;
        let pasts = decoder.inputs().iter().map(|i| i.name().to_string()).filter(|n| n.starts_with("past_key_values")).collect();
        Ok(Translator { encoder, decoder, tokenizer, pasts })
    }

    /// What the encoder makes of a text, and how many tokens the text is.
    fn read(&mut self, text: &str) -> Result<(DynValue, usize)> {
        let mut ids: Vec<i64> = self.tokenizer.encode(text.trim(), true).map_err(|e| anyhow::anyhow!("tokenize: {e}"))?.get_ids().iter().map(|&x| x as i64).collect();
        ids.retain(|&id| id != TR_EOS);
        ids.truncate(TR_TOKENS_IN - 1);
        ids.push(TR_EOS);
        let n = ids.len();
        let mut out = self.encoder.run(ort::inputs!["input_ids" => Tensor::from_array(([1usize, n], ids)).map_err(err)?, "attention_mask" => Tensor::from_array(([1usize, n], vec![1i64; n])).map_err(err)?]).map_err(err)?;
        Ok((out.remove("last_hidden_state").context("the translation encoder returned nothing")?, n))
    }

    /// The English for a Bengali text, without a closing full stop.
    pub fn translate(&mut self, text: &str) -> Result<String> {
        let (memory, n) = self.read(text)?;
        let mask = Tensor::from_array(([1usize, n], vec![1i64; n])).map_err(err)?.into_dyn();
        let mut past: HashMap<String, DynValue> = HashMap::new();
        for name in &self.pasts {
            past.insert(name.clone(), Tensor::<f32>::from_array(([1usize, TR_HEADS, 0, TR_HEAD_WIDTH], Vec::<f32>::new())).map_err(err)?.into_dyn());
        }
        let (mut written, mut last) = (Vec::<u32>::new(), TR_START);
        for step in 0..TR_TOKENS_OUT {
            let mut inputs: Inputs = vec![
                ("input_ids".into(), Tensor::from_array(([1usize, 1], vec![last])).map_err(err)?.into_dyn().into()),
                ("encoder_attention_mask".into(), mask.view().into()),
                ("encoder_hidden_states".into(), memory.view().into()),
                ("use_cache_branch".into(), Tensor::from_array(([1usize], vec![step > 0])).map_err(err)?.into_dyn().into()),
            ];
            for name in &self.pasts {
                inputs.push((name.clone().into(), past[name].view().into()));
            }
            let mut outputs = self.decoder.run(inputs).map_err(err)?;
            let best = {
                let (shape, logits) = floats(&outputs["logits"])?;
                let vocab = *shape.last().context("the translation decoder returned nothing")? as usize;
                let row = &logits[logits.len() - vocab..];
                // Three tokens the same in a row is a model that will not stop.
                let stuck = matches!(written[..], [.., a, b] if a == b).then(|| written[written.len() - 1] as usize);
                row.iter().enumerate().filter(|(k, _)| *k as i64 != TR_START && Some(*k) != stuck).max_by(|a, b| a.1.total_cmp(b.1)).map(|(k, _)| k as i64).context("the translation decoder returned nothing")?
            };
            let mut fresh = Vec::new();
            for name in &self.pasts {
                // What the decoder keeps about the Bengali text is made by the first step
                // and comes back empty afterwards.
                if step > 0 && name.contains(".encoder.") {
                    continue;
                }
                let made = name.replace("past_key_values", "present");
                fresh.push((name.clone(), outputs.remove(made.as_str()).with_context(|| format!("the translation decoder gave no {made}"))?));
            }
            drop(outputs);
            past.extend(fresh);
            if best == TR_EOS {
                break;
            }
            written.push(best as u32);
            last = best;
        }
        let english = self.tokenizer.decode(&written, true).map_err(|e| anyhow::anyhow!("decode: {e}"))?;
        Ok(english.trim().trim_end_matches(['.', '!', '?', '\u{964}']).trim().to_owned())
    }

    /// The encoder's answer to the test text, averaged over its tokens.
    pub fn signature(&mut self) -> Result<Vec<f32>> {
        let (memory, _) = self.read(TR_TEST_TEXT)?;
        let (shape, data) = blob(&memory)?;
        let (tokens, width) = (shape[1], shape[2]);
        let mut mean = vec![0f32; width];
        for row in data.chunks_exact(width) {
            for (m, x) in mean.iter_mut().zip(row) {
                *m += x / tokens as f32;
            }
        }
        Ok(mean)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boxes_are_read_from_location_tokens() {
        assert_eq!(boxes("a woman<loc_100><loc_250><loc_600><loc_999>gold earring<loc_300><loc_310><loc_340><loc_370>"), [[0.1, 0.25, 0.6, 0.999], [0.3, 0.31, 0.34, 0.37]]);
        // A box cut short, one with no area and a repeated one are left out.
        assert_eq!(boxes("x<loc_1><loc_2><loc_3>"), Vec::<[f32; 4]>::new());
        assert_eq!(boxes("x<loc_500><loc_500><loc_500><loc_900>y<loc_0><loc_0><loc_10><loc_10>z<loc_0><loc_0><loc_10><loc_10>"), [[0.0, 0.0, 0.01, 0.01]]);
        assert!(boxes("no boxes here").is_empty());
    }
}
