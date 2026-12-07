//! Phase 0 spike: Florence-2 from Rust on raw `ort`: vision encoder, token
//! embedding, encoder, and a greedy decoding loop with the key/value cache.
//!
//! florence <onnxruntime.dll> <model_dir> <image> <task> [--text phrase] [--vision dml|cpu]
//!          [--rest dml|cpu] [--max N] [--suffix _fp16]
//! task: caption | detailed | more | ocr | ground (needs --text) | od

use anyhow::{Context, Result, bail};
use half::f16;
use image::imageops::FilterType;
use ort::environment::Environment;
use ort::ep;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue};
use ort::value::Tensor;
use std::borrow::Cow;
use std::collections::HashMap;
use std::time::Instant;
use tokenizers::Tokenizer;

type Inputs<'a> = Vec<(Cow<'a, str>, SessionInputValue<'a>)>;
type Blob = (Vec<usize>, Vec<f32>);

fn e<T, E: std::fmt::Display>(r: std::result::Result<T, E>) -> Result<T> {
    r.map_err(|x| anyhow::anyhow!("{x}"))
}

fn open(env: &Environment, path: &str, provider: &str, dims: &[(&str, i64)], threads: usize) -> Result<Session> {
    let mut b = e(e(Session::builder(env))?.with_optimization_level(GraphOptimizationLevel::Level3))?;
    if threads > 0 {
        b = e(b.with_intra_threads(threads))?;
    }
    if provider == "dml" {
        b = e(b.with_memory_pattern(false))?;
        b = e(b.with_parallel_execution(false))?;
        for (n, v) in dims {
            b = e(b.with_dimension_override(*n, *v))?;
        }
        let dml = ep::DirectML::default().with_performance_preference(ep::directml::PerformancePreference::HighPerformance).build().error_on_failure();
        b = e(b.with_execution_providers([dml]))?;
    }
    if provider == "cuda" {
        b = e(b.with_execution_providers([ep::CUDA::default().build().error_on_failure()]))?;
    }
    e(b.commit_from_file(path)).with_context(|| format!("load {path}"))
}

fn blob(v: &ort::value::DynValue) -> Result<Blob> {
    match v.try_extract_tensor::<f32>() {
        Ok((sh, d)) => Ok((sh.iter().map(|&x| x as usize).collect(), d.to_vec())),
        Err(_) => {
            let (sh, d) = v.try_extract_tensor::<f16>()?;
            Ok((sh.iter().map(|&x| x as usize).collect(), d.iter().map(|x| x.to_f32()).collect()))
        }
    }
}

fn tensor(b: &Blob) -> Result<SessionInputValue<'static>> {
    Ok(Tensor::from_array((b.0.clone(), b.1.clone()))?.into())
}

fn embed(s: &mut Session, ids: &[i64]) -> Result<Blob> {
    let out = s.run(ort::inputs!["input_ids" => Tensor::from_array(([1usize, ids.len()], ids.to_vec()))?])?;
    blob(&out["inputs_embeds"])
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 4 {
        bail!("usage: florence <dll> <model_dir> <image> <task> [--text phrase] [--vision dml|cpu] [--rest dml|cpu] [--max N] [--suffix _fp16]");
    }
    let (dll, dir, image_path, task) = (&a[0], &a[1], &a[2], a[3].as_str());
    let (mut text, mut vis_ep, mut rest_ep, mut max_new, mut suffix) = (String::new(), "dml".to_string(), "cpu".to_string(), 128usize, "_fp16".to_string());
    let mut dec = String::new();
    // --past-file: steps after the first use this separate "with past" decoder (no merged If node).
    let (mut past_file, mut enc_ep, mut dec_ep) = (String::new(), String::new(), String::new());
    let (mut enc_file, mut dec_file, mut emb_file, mut threads) = (String::new(), String::new(), String::new(), 0usize);
    let mut i = 4;
    while i < a.len() {
        let v = a.get(i + 1).cloned().unwrap_or_default();
        match a[i].as_str() {
            "--text" => text = v,
            "--vision" => vis_ep = v,
            "--rest" => rest_ep = v,
            "--max" => max_new = v.parse()?,
            "--suffix" => suffix = v,
            "--dec" => dec = v,
            // Full file names inside onnx/, to mix variants (e.g. --dec-file decoder_model_merged_q4.onnx).
            "--enc-file" => enc_file = v,
            "--dec-file" => dec_file = v,
            "--emb-file" => emb_file = v,
            "--threads" => threads = v.parse()?,
            "--past-file" => past_file = v,
            "--enc-ep" => enc_ep = v,
            "--dec-ep" => dec_ep = v,
            x => bail!("unknown option {x}"),
        }
        i += 2;
    }
    let dec = dec.as_str();
    let enc_ep = if enc_ep.is_empty() { rest_ep.clone() } else { enc_ep };
    let dec_ep = if dec_ep.is_empty() { rest_ep.clone() } else { dec_ep };
    let prompt = match task {
        "caption" => "What does the image describe?".to_string(),
        "detailed" => "Describe in detail what is shown in the image.".to_string(),
        "more" => "Describe with a paragraph what is shown in the image.".to_string(),
        "ocr" => "What is the text in the image?".to_string(),
        "od" => "Locate the objects with category name in the image.".to_string(),
        "ground" => format!("Locate the phrases in the caption: {text}"),
        x => bail!("unknown task {x}"),
    };

    let env = e(ort::init_from(dll))?.with_name("smriti-florence").build()?;
    let t0 = Instant::now();
    let mut vision = open(&env, &format!("{dir}/onnx/vision_encoder{suffix}.onnx"), &vis_ep, &[("batch_size", 1), ("height", 768), ("width", 768)], threads)?;
    let pick = |given: &str, default: String| if given.is_empty() { format!("{dir}/onnx/{default}") } else { format!("{dir}/onnx/{given}") };
    let mut embed_s = open(&env, &pick(&emb_file, format!("embed_tokens{suffix}.onnx")), "cpu", &[], threads)?;
    let mut encoder = open(&env, &pick(&enc_file, format!("encoder_model{suffix}.onnx")), &enc_ep, &[("batch_size", 1)], threads)?;
    let mut decoder = open(&env, &pick(&dec_file, format!("decoder_model_merged{dec}{suffix}.onnx")), &dec_ep, &[("batch_size", 1)], threads)?;
    let mut decoder2 = if past_file.is_empty() { None } else { Some(open(&env, &format!("{dir}/onnx/{past_file}"), &dec_ep, &[("batch_size", 1)], threads)?) };
    let load_ms = t0.elapsed().as_millis();
    let tok = e(Tokenizer::from_file(format!("{dir}/tokenizer.json")))?;

    // Image: squash to 768 x 768 (bicubic), 0..1, ImageNet mean and std, CHW.
    let t = Instant::now();
    let img = image::open(image_path).with_context(|| format!("open {image_path}"))?.to_rgb8();
    let (w0, h0) = img.dimensions();
    let r = image::imageops::resize(&img, 768, 768, FilterType::CatmullRom);
    let n = 768 * 768;
    let (mean, std) = ([0.485f32, 0.456, 0.406], [0.229f32, 0.224, 0.225]);
    let mut px = vec![0f32; 3 * n];
    for (k, p) in r.pixels().enumerate() {
        for c in 0..3 {
            px[c * n + k] = (p[c] as f32 / 255.0 - mean[c]) / std[c];
        }
    }
    let prep_ms = t.elapsed().as_secs_f64() * 1000.0;

    let t = Instant::now();
    let img_feat = {
        let out = vision.run(ort::inputs!["pixel_values" => Tensor::from_array(([1usize, 3, 768, 768], px))?])?;
        blob(&out["image_features"])?
    };
    let vision_ms = t.elapsed().as_secs_f64() * 1000.0;

    // Encoder input: image tokens followed by the prompt tokens.
    let t = Instant::now();
    let ids: Vec<i64> = e(tok.encode(prompt.as_str(), true))?.get_ids().iter().map(|&x| x as i64).collect();
    let txt = embed(&mut embed_s, &ids)?;
    let seq = img_feat.0[1] + txt.0[1];
    let mut joined = img_feat.1.clone();
    joined.extend_from_slice(&txt.1);
    let enc_in: Blob = (vec![1, seq, 768], joined);
    let enc_mask = vec![1i64; seq];
    let enc_out = {
        let out = encoder.run(ort::inputs![
            "inputs_embeds" => Tensor::from_array((enc_in.0.clone(), enc_in.1.clone()))?,
            "attention_mask" => Tensor::from_array(([1usize, seq], enc_mask.clone()))?
        ])?;
        blob(&out["last_hidden_state"])?
    };
    let encoder_ms = t.elapsed().as_secs_f64() * 1000.0;

    // Greedy decoding with the cache. The first step runs without it.
    let in_names: Vec<String> = decoder.inputs().iter().map(|x| x.name().to_string()).collect();
    let out_names: Vec<String> = decoder.outputs().iter().map(|x| x.name().to_string()).collect();
    let in_names2: Vec<String> = decoder2.as_ref().map(|d| d.inputs().iter().map(|x| x.name().to_string()).collect()).unwrap_or_default();
    let out_names2: Vec<String> = decoder2.as_ref().map(|d| d.outputs().iter().map(|x| x.name().to_string()).collect()).unwrap_or_default();
    // Cache entries of the first-step decoder; the "with past" decoder may name more inputs.
    let mut all_past: Vec<String> = in_names.iter().chain(in_names2.iter()).filter(|x| x.starts_with("past_key_values")).cloned().collect();
    all_past.sort();
    all_past.dedup();
    let mut past: HashMap<String, Blob> = HashMap::new();
    for name in all_past.iter() {
        past.insert(name.clone(), (vec![1, 12, 0, 64], Vec::new()));
    }
    // Values that never change during decoding are made once and passed by reference.
    let enc_out_t = Tensor::from_array((enc_out.0.clone(), enc_out.1.clone()))?;
    let mask_t = Tensor::from_array(([1usize, seq], enc_mask.clone()))?;
    let mut fixed: HashMap<String, Tensor<f32>> = HashMap::new();
    let mut run_ms = 0.0;
    let (start, eos) = (2i64, 2i64);
    let mut out_ids: Vec<i64> = Vec::new();
    let mut last = start;
    let t = Instant::now();
    let mut first_step_ms = 0.0;
    for step in 0..max_new {
        let ts = Instant::now();
        let emb = embed(&mut embed_s, &[last])?;
        let mut inputs: Inputs = Vec::new();
        let second = step > 0 && decoder2.is_some();
        let (in_names, out_names) = if second { (&in_names2, &out_names2) } else { (&in_names, &out_names) };
        for name in in_names {
            let v: SessionInputValue = match name.as_str() {
                "inputs_embeds" => tensor(&emb)?,
                "encoder_hidden_states" => enc_out_t.view().into(),
                "encoder_attention_mask" => mask_t.view().into(),
                x if fixed.contains_key(x) => fixed[x].view().into(),
                "use_cache_branch" => Tensor::from_array(([1usize], vec![step > 0]))?.into(),
                x => tensor(past.get(x).with_context(|| format!("unexpected decoder input {x}"))?)?,
            };
            inputs.push((name.clone().into(), v));
        }
        let tr = Instant::now();
        let out = if second { decoder2.as_mut().unwrap().run(inputs)? } else { decoder.run(inputs)? };
        run_ms += tr.elapsed().as_secs_f64() * 1000.0;
        let (sh, logits) = blob(&out["logits"])?;
        let vocab = sh[2];
        let row = &logits[logits.len() - vocab..];
        // no_repeat_ngram_size = 3, as in the model's generation config.
        let mut banned: Vec<i64> = Vec::new();
        if out_ids.len() >= 2 {
            let (p, q) = (out_ids[out_ids.len() - 2], out_ids[out_ids.len() - 1]);
            for wnd in out_ids.windows(3) {
                if wnd[0] == p && wnd[1] == q {
                    banned.push(wnd[2]);
                }
            }
        }
        let mut best = (0usize, f32::MIN);
        for (k, &v) in row.iter().enumerate() {
            if v > best.1 && !banned.contains(&(k as i64)) {
                best = (k, v);
            }
        }
        for name in out_names {
            if let Some(rest) = name.strip_prefix("present") {
                // With the cache on, the encoder entries come back empty: keep the first ones.
                if step > 0 && rest.contains("encoder") {
                    continue;
                }
                let b = blob(&out[name.as_str()])?;
                if rest.contains("encoder") {
                    past.remove(&format!("past_key_values{rest}"));
                    fixed.insert(format!("past_key_values{rest}"), Tensor::from_array((b.0, b.1))?);
                } else {
                    past.insert(format!("past_key_values{rest}"), b);
                }
            }
        }
        if step == 0 {
            first_step_ms = ts.elapsed().as_secs_f64() * 1000.0;
        }
        last = best.0 as i64;
        if last == eos && step > 0 {
            break;
        }
        out_ids.push(last);
    }
    let decode_ms = t.elapsed().as_secs_f64() * 1000.0;

    let ids32: Vec<u32> = out_ids.iter().map(|&x| x as u32).collect();
    let raw = e(tok.decode(&ids32, false))?;
    let clean = raw.replace("<s>", "").replace("</s>", "").replace("<pad>", "");
    println!("task {task}  prompt {prompt:?}");
    println!("output {:?}", clean.trim());
    // Location tokens: phrase<loc_x1><loc_y1><loc_x2><loc_y2>, each 0..999 of the image size.
    if clean.contains("<loc_") {
        let mut label = String::new();
        let mut locs: Vec<f32> = Vec::new();
        let mut rest = clean.as_str();
        while !rest.is_empty() {
            if let Some(tail) = rest.strip_prefix("<loc_") {
                let end = tail.find('>').unwrap_or(0);
                locs.push(tail[..end].parse::<f32>().unwrap_or(0.0));
                rest = &tail[end + 1..];
                if locs.len() == 4 {
                    println!("  box {:?}  x1 {:.0} y1 {:.0} x2 {:.0} y2 {:.0}  (image {w0} x {h0})", label.trim(), locs[0] / 1000.0 * w0 as f32, locs[1] / 1000.0 * h0 as f32, locs[2] / 1000.0 * w0 as f32, locs[3] / 1000.0 * h0 as f32);
                    locs.clear();
                }
            } else {
                let next = rest.find("<loc_").unwrap_or(rest.len());
                if next > 0 {
                    label = rest[..next].to_string();
                }
                rest = &rest[next..];
            }
        }
    }
    println!(
        "load {load_ms} ms  preprocess {prep_ms:.0} ms  vision({vis_ep}) {vision_ms:.0} ms  encoder({rest_ep}) {encoder_ms:.0} ms  decode({rest_ep}) {decode_ms:.0} ms for {} tokens = {:.1} ms per token (first step {first_step_ms:.0} ms; in the model {run_ms:.0} ms)  total {:.0} ms",
        out_ids.len(),
        decode_ms / out_ids.len().max(1) as f64,
        prep_ms + vision_ms + encoder_ms + decode_ms
    );
    Ok(())
}
