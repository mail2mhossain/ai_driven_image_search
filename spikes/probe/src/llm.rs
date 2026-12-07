//! Phase 0 part B spike: the optional in-app language model. Gemma 3 4B (4-bit ONNX) on the
//! CPU through `ort`, greedy decoding with the key/value cache. The loop follows Dobhashi's.
//! Each line of the prompt file is one request ("\n" in a line becomes a newline).
//!
//! llm <onnxruntime.dll> <gemma_dir> <prompts.txt> [--max N] [--threads N]

use anyhow::{Context, Result, bail};
use half::f16;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue, SessionInputs};
use ort::value::{DynValue, Tensor, TensorElementType};
use std::collections::HashMap;
use std::time::Instant;
use tokenizers::Tokenizer;

fn e<T, E: std::fmt::Display>(r: std::result::Result<T, E>) -> Result<T> {
    r.map_err(|x| anyhow::anyhow!("{x}"))
}

struct Past {
    name: String,
    f16: bool,
    dims: Vec<usize>,
}

fn empty(p: &Past) -> Result<DynValue> {
    Ok(if p.f16 { Tensor::<f16>::from_array((p.dims.clone(), Vec::<f16>::new()))?.into_dyn() } else { Tensor::<f32>::from_array((p.dims.clone(), Vec::<f32>::new()))?.into_dyn() })
}

fn argmax(v: &DynValue) -> Result<i64> {
    let pick = |it: &mut dyn Iterator<Item = f32>| it.enumerate().fold((0usize, f32::MIN), |b, (i, x)| if x > b.1 { (i, x) } else { b }).0 as i64;
    if let Ok((sh, d)) = v.try_extract_tensor::<f32>() {
        let vocab = *sh.last().context("logits")? as usize;
        return Ok(pick(&mut d[d.len() - vocab..].iter().copied()));
    }
    let (sh, d) = v.try_extract_tensor::<f16>()?;
    let vocab = *sh.last().context("logits")? as usize;
    Ok(pick(&mut d[d.len() - vocab..].iter().map(|x| x.to_f32())))
}

/// Gemma 3 preprocessing: squash to 896 x 896 (bilinear), scale to -1..1, CHW. Returns the
/// image tokens the vision encoder produces, flattened (256 x hidden).
fn image_features(vis: &mut Session, path: &str) -> Result<Vec<f32>> {
    const S: u32 = 896;
    let img = image::open(path).with_context(|| format!("open {path}"))?.to_rgb8();
    let img = image::imageops::resize(&img, S, S, image::imageops::FilterType::Triangle);
    let n = (S * S) as usize;
    let mut px = vec![0f32; 3 * n];
    for (i, p) in img.pixels().enumerate() {
        for c in 0..3 {
            px[c * n + i] = p[c] as f32 / 255.0 * 2.0 - 1.0;
        }
    }
    let name = vis.inputs()[0].name().to_string();
    let shape = [1usize, 3, S as usize, S as usize];
    let out = if vis.inputs()[0].dtype().tensor_type() == Some(TensorElementType::Float16) {
        vis.run(ort::inputs![name.as_str() => Tensor::from_array((shape, px.iter().map(|&x| f16::from_f32(x)).collect::<Vec<f16>>()))?])?
    } else {
        vis.run(ort::inputs![name.as_str() => Tensor::from_array((shape, px))?])?
    };
    let v = &out[0];
    Ok(match v.try_extract_tensor::<f32>() {
        Ok((_, d)) => d.to_vec(),
        Err(_) => v.try_extract_tensor::<f16>()?.1.iter().map(|x| x.to_f32()).collect(),
    })
}

/// Replace the embeddings at the image placeholder positions with the image tokens.
fn splice(emb: &DynValue, ids: &[i64], soft_id: i64, feat: &[f32], hidden: usize) -> Result<DynValue> {
    let put = |row: usize, k: usize| (row * hidden, k * hidden);
    let slots: Vec<usize> = ids.iter().enumerate().filter(|&(_, &t)| t == soft_id).map(|(i, _)| i).collect();
    if slots.len() * hidden != feat.len() {
        bail!("{} image placeholders but {} image tokens", slots.len(), feat.len() / hidden);
    }
    if let Ok((sh, d)) = emb.try_extract_tensor::<f32>() {
        let mut v = d.to_vec();
        for (k, &row) in slots.iter().enumerate() {
            let (a, b) = put(row, k);
            v[a..a + hidden].copy_from_slice(&feat[b..b + hidden]);
        }
        return Ok(Tensor::from_array((sh.iter().map(|&x| x as usize).collect::<Vec<_>>(), v))?.into_dyn());
    }
    let (sh, d) = emb.try_extract_tensor::<f16>()?;
    let mut v = d.to_vec();
    for (k, &row) in slots.iter().enumerate() {
        let (a, b) = put(row, k);
        for j in 0..hidden {
            v[a + j] = f16::from_f32(feat[b + j]);
        }
    }
    Ok(Tensor::from_array((sh.iter().map(|&x| x as usize).collect::<Vec<_>>(), v))?.into_dyn())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 3 {
        bail!("usage: llm <dll> <gemma_dir> <prompts.txt> [--max N] [--threads N]");
    }
    let (mut max_new, mut threads) = (200usize, 8usize);
    let (mut vision_path, mut vision_ep) = (String::new(), "cpu".to_string());
    let mut ep_name = "cpu".to_string();
    let mut i = 3;
    while i < a.len() {
        match a[i].as_str() {
            "--vision" => vision_path = a[i + 1].clone(),
            "--vision-ep" => vision_ep = a[i + 1].clone(),
            "--max" => max_new = a[i + 1].parse()?,
            "--threads" => threads = a[i + 1].parse()?,
            "--ep" => ep_name = a[i + 1].clone(),
            x => bail!("unknown option {x}"),
        }
        i += 2;
    }
    let dir = &a[1];
    let env = e(ort::init_from(&a[0]))?.with_name("smriti-llm").build()?;
    let open = |p: String| -> Result<Session> {
        let mut b = e(e(e(e(Session::builder(&env))?.with_optimization_level(GraphOptimizationLevel::Level3))?.with_intra_threads(threads))?.with_config_entry("session.disable_quant_qdq", "1"))?;
        match ep_name.as_str() {
            "dml" => {
                b = e(e(b.with_memory_pattern(false))?.with_parallel_execution(false))?;
                b = e(b.with_execution_providers([ort::ep::DirectML::default().build().error_on_failure()]))?;
            }
            "cuda" => b = e(b.with_execution_providers([ort::ep::CUDA::default().build().error_on_failure()]))?,
            _ => {}
        }
        e(b.commit_from_file(&p)).with_context(|| format!("load {p}"))
    };
    let t0 = Instant::now();
    let tok = e(Tokenizer::from_file(format!("{dir}/tokenizer.json")))?;
    let mut embed = open(format!("{dir}/onnx/embed_tokens_q4.onnx"))?;
    let mut dec = open(format!("{dir}/onnx/decoder_model_merged_q4.onnx"))?;
    println!("load {:.1} s", t0.elapsed().as_secs_f64());
    let mut vision: Option<Session> = None;
    if !vision_path.is_empty() {
        let t = Instant::now();
        let mut b = e(e(e(Session::builder(&env))?.with_optimization_level(GraphOptimizationLevel::Level3))?.with_intra_threads(threads))?;
        match vision_ep.as_str() {
            "dml" => {
                b = e(e(b.with_memory_pattern(false))?.with_parallel_execution(false))?;
                b = e(b.with_execution_providers([ort::ep::DirectML::default().build().error_on_failure()]))?;
            }
            "cuda" => b = e(b.with_execution_providers([ort::ep::CUDA::default().build().error_on_failure()]))?,
            _ => {}
        }
        vision = Some(e(b.commit_from_file(&vision_path)).with_context(|| format!("load {vision_path}"))?);
        println!("vision encoder on {vision_ep}: load {:.1} s", t.elapsed().as_secs_f64());
    }
    let soft_id = i64::from(tok.token_to_id("<image_soft_token>").context("no <image_soft_token>")?);
    // Width of one embedding, read from the decoder's own input.
    let hidden = dec.inputs().iter().find(|o| o.name() == "inputs_embeds").and_then(|o| o.dtype().tensor_shape().map(|s| *s.last().unwrap_or(&0) as usize)).filter(|&h| h > 0).unwrap_or(2560);
    let names: Vec<String> = dec.inputs().iter().map(|o| o.name().to_string()).collect();
    let pasts: Vec<Past> = dec
        .inputs()
        .iter()
        .filter(|o| o.name().starts_with("past_key_values"))
        .map(|o| {
            let ty = o.dtype();
            let sh = ty.tensor_shape().unwrap();
            Past { name: o.name().to_string(), f16: ty.tensor_type() == Some(TensorElementType::Float16), dims: sh.iter().enumerate().map(|(i, d)| match i { 0 => 1, 2 => 0, _ => *d as usize }).collect() }
        })
        .collect();
    let stops: Vec<i64> = ["<end_of_turn>", "<eos>"].iter().filter_map(|s| tok.token_to_id(s)).map(i64::from).collect();

    for line in std::fs::read_to_string(&a[2])?.lines().filter(|l| !l.trim().is_empty()) {
        // "@image <path>|<request>" puts one photo in front of the request.
        let (img_path, ask) = match line.strip_prefix("@image ") {
            Some(rest) => {
                let (p, q) = rest.split_once('|').context("@image <path>|<request>")?;
                (Some(p.trim()), q)
            }
            None => (None, line),
        };
        let ask = ask.replace("\\n", "\n");
        let t_img = Instant::now();
        let mut img_feat: Option<Vec<f32>> = None;
        let mut img_part = String::new();
        if let Some(p) = img_path {
            let vis = vision.as_mut().context("this line has an image; pass --vision <vision_encoder.onnx>")?;
            let feat = image_features(vis, p)?;
            img_part = format!("\n\n<start_of_image>{}<end_of_image>\n\n", "<image_soft_token>".repeat(feat.len() / hidden));
            img_feat = Some(feat);
        }
        let img_ms = t_img.elapsed().as_secs_f64() * 1e3;
        let prompt = format!("<bos><start_of_turn>user\n{img_part}{ask}<end_of_turn>\n<start_of_turn>model\n");
        let ids: Vec<i64> = e(tok.encode(prompt.as_str(), false))?.get_ids().iter().map(|&x| i64::from(x)).collect();
        let ids0 = ids.clone();
        let n_in = ids.len();
        let mut past: HashMap<String, DynValue> = HashMap::new();
        for p in &pasts {
            past.insert(p.name.clone(), empty(p)?);
        }
        let (mut out_ids, mut next, mut pos) = (Vec::<u32>::new(), ids, 0usize);
        let t = Instant::now();
        let mut first_ms = 0.0;
        for step in 0..max_new {
            let k = next.len();
            let mut inp: Vec<(String, SessionInputValue)> = Vec::new();
            {
                let mut eo = embed.run(SessionInputs::from(vec![("input_ids", Tensor::from_array(([1usize, k], next.clone()))?.into_dyn())]))?;
                let key = eo.keys().next().context("embedding output")?.to_string();
                let mut emb = eo.remove(&key).context("embedding output")?;
                if step == 0 {
                    if let Some(feat) = &img_feat {
                        emb = splice(&emb, &ids0, soft_id, feat, hidden)?;
                    }
                }
                inp.push(("inputs_embeds".into(), emb.into()));
            }
            if names.iter().any(|n| n == "attention_mask") {
                inp.push(("attention_mask".into(), Tensor::from_array(([1usize, pos + k], vec![1i64; pos + k]))?.into_dyn().into()));
            }
            if names.iter().any(|n| n == "num_logits_to_keep") {
                inp.push(("num_logits_to_keep".into(), Tensor::from_array((Vec::<usize>::new(), vec![1i64]))?.into_dyn().into()));
            }
            if names.iter().any(|n| n == "position_ids") {
                inp.push(("position_ids".into(), Tensor::from_array(([1usize, k], (pos as i64..(pos + k) as i64).collect::<Vec<i64>>()))?.into_dyn().into()));
            }
            for p in &pasts {
                inp.push((p.name.clone(), past.remove(&p.name).context("cache")?.into()));
            }
            let mut out = dec.run(SessionInputs::from(inp))?;
            let tkn = argmax(&out["logits"])?;
            for p in &pasts {
                let pres = p.name.replace("past_key_values", "present");
                past.insert(p.name.clone(), out.remove(&pres).with_context(|| format!("no {pres}"))?);
            }
            drop(out);
            if step == 0 {
                first_ms = t.elapsed().as_secs_f64() * 1e3;
            }
            pos += k;
            if stops.contains(&tkn) {
                break;
            }
            out_ids.push(tkn as u32);
            next = vec![tkn];
        }
        let total = t.elapsed().as_secs_f64();
        let text = e(tok.decode(&out_ids, true))?;
        println!("---\nASK  {}\nOUT  {}", ask.lines().last().unwrap_or(""), text.trim().replace('\n', " "));
        if img_path.is_some() {
            println!("     image encoder {img_ms:.0} ms");
        }
        println!("     {n_in} tokens in ({first_ms:.0} ms to first token), {} out, {:.0} ms per token after that, {total:.1} s in all", out_ids.len(), (total * 1e3 - first_ms) / out_ids.len().max(1) as f64);
    }
    Ok(())
}
