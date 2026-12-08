//! Phase 0 part B spike: the optional in-app language model. Gemma 3 4B (4-bit ONNX) on the
//! CPU through `ort`, greedy decoding with the key/value cache. The loop follows Dobhashi's.
//! Each line of the prompt file is one request ("\n" in a line becomes a newline).
//!
//! llm <onnxruntime.dll> <gemma_dir> <prompts.txt> [--max N] [--threads N]

use anyhow::{Context, Result, bail};
use half::f16;
use ort::memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType};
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

/// A cache of `len` slots filled with zeros (`len` 0: the empty cache of a growing one).
fn empty(p: &Past, len: usize) -> Result<DynValue> {
    let mut p = Past { name: p.name.clone(), f16: p.f16, dims: p.dims.clone() };
    p.dims[2] = len;
    let n: usize = p.dims.iter().product();
    if n > 0 {
        return Ok(if p.f16 { Tensor::<f16>::from_array((p.dims.clone(), vec![f16::ZERO; n]))?.into_dyn() } else { Tensor::<f32>::from_array((p.dims.clone(), vec![0f32; n]))?.into_dyn() });
    }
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

/// One decoding step through the decoder's parts in order. `pool` holds the step's inputs and
/// the cache by input name; the cache in it is replaced by the new one. Returns the token.
/// With `bind` the cache and the values passed between parts stay on the graphics card and
/// only the logits come back.
fn decode_step(decs: &mut [Session], pool: &mut HashMap<String, DynValue>, bind: bool, cpu_mem: &MemoryInfo, gpu_mem: &MemoryInfo) -> Result<i64> {
    if !bind {
        if decs.len() != 1 {
            bail!("a decoder in parts needs --bind");
        }
        let dec = &mut decs[0];
        let names: Vec<String> = dec.inputs().iter().map(|o| o.name().to_string()).collect();
        let mut inp: Vec<(String, SessionInputValue)> = Vec::new();
        for n in &names {
            inp.push((n.clone(), pool.remove(n).with_context(|| format!("no input {n}"))?.into()));
        }
        let mut out = dec.run(SessionInputs::from(inp))?;
        let tkn = argmax(&out["logits"])?;
        let keys: Vec<String> = out.keys().filter(|k| k.starts_with("present")).map(|k| k.to_string()).collect();
        for k in keys {
            let v = out.remove(&k).context("cache output")?;
            pool.insert(k.replace("present", "past_key_values"), v);
        }
        return Ok(tkn);
    }
    let mut tkn = None;
    let mut cache: Vec<(String, DynValue)> = Vec::new();
    for dec in decs.iter_mut() {
        let ins: Vec<String> = dec.inputs().iter().map(|o| o.name().to_string()).collect();
        let outs: Vec<String> = dec.outputs().iter().map(|o| o.name().to_string()).collect();
        let mut passed: Vec<(String, DynValue)> = Vec::new();
        {
            let mut b = dec.create_binding()?;
            for n in &ins {
                b.bind_input(n.as_str(), pool.get(n).with_context(|| format!("no input {n}"))?)?;
            }
            for o in &outs {
                b.bind_output_to_device(o.as_str(), if o == "logits" { cpu_mem } else { gpu_mem })?;
            }
            let mut out = dec.run_binding(&b)?;
            for o in &outs {
                let v = out.remove(o.as_str()).with_context(|| format!("no output {o}"))?;
                if o == "logits" {
                    tkn = Some(argmax(&v)?);
                } else if o.starts_with("present") {
                    cache.push((o.replace("present", "past_key_values"), v));
                } else {
                    passed.push((o.clone(), v));
                }
            }
        }
        pool.extend(passed);
    }
    pool.extend(cache);
    tkn.context("no logits output")
}

/// DirectML keeps its fast path for the shapes of a session's first run. With a fixed-size
/// cache, one throw-away single-token run makes the decoding step that first shape.
#[allow(clippy::too_many_arguments)]
fn warm(decs: &mut [Session], embed: &mut Session, names: &[String], pasts: &[Past], cache_len: usize, bind: bool, cpu_mem: &MemoryInfo, gpu_mem: &MemoryInfo) -> Result<()> {
    if cache_len == 0 || std::env::var("SMRITI_NO_WARM").is_ok() {
        return Ok(());
    }
    let tw = Instant::now();
    let mut pool: HashMap<String, DynValue> = HashMap::new();
    let mut eo = embed.run(SessionInputs::from(vec![("input_ids", Tensor::from_array(([1usize, 1], vec![2i64]))?.into_dyn())]))?;
    let key = eo.keys().next().context("embedding output")?.to_string();
    pool.insert("inputs_embeds".into(), eo.remove(&key).context("embedding output")?);
    let mask: Vec<i64> = (0..cache_len).map(|j| (j < 1) as i64).collect();
    pool.insert("attention_mask".into(), Tensor::from_array(([1usize, cache_len], mask))?.into_dyn());
    if names.iter().any(|n| n == "num_logits_to_keep") {
        pool.insert("num_logits_to_keep".into(), Tensor::from_array((Vec::<usize>::new(), vec![1i64]))?.into_dyn());
    }
    for p in pasts {
        pool.insert(p.name.clone(), empty(p, cache_len)?);
    }
    decode_step(decs, &mut pool, bind, cpu_mem, gpu_mem)?;
    println!("warm-up step {:.1} s", tw.elapsed().as_secs_f64());
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 3 {
        bail!("usage: llm <dll> <gemma_dir> <prompts.txt> [--max N] [--threads N] [--ep cpu|dml|cuda] [--dec <decoder file in onnx/, or its parts in order with commas>] [--cache-len N] [--bind] [--vision <file>] [--vision-ep cpu|dml|cuda] [--swap] [--keep]");
    }
    let (mut max_new, mut threads) = (200usize, 8usize);
    let (mut vision_path, mut vision_ep) = (String::new(), "cpu".to_string());
    let mut ep_name = "cpu".to_string();
    let mut dec_file = "decoder_model_merged_q4.onnx".to_string();
    // 0: the cache grows a token a step. N: a decoder made with rewrite_gqa.py --static, N slots.
    let mut cache_len = 0usize;
    // Keep the cache in the graphics card's memory between steps (DirectML or CUDA).
    let mut bind = false;
    // The decoder is loaded first, as in a running app; for a photo it is closed, the image
    // encoder takes its turn on the card, and the decoder is loaded again.
    let mut swap = false;
    // Like --swap, but the decoder stays on the card while the image encoder has its turn. For
    // an image encoder small enough to fit beside it (rewrite_mha.py).
    let mut keep = false;
    let mut i = 3;
    while i < a.len() {
        match a[i].as_str() {
            "--vision" => vision_path = a[i + 1].clone(),
            "--vision-ep" => vision_ep = a[i + 1].clone(),
            "--max" => max_new = a[i + 1].parse()?,
            "--threads" => threads = a[i + 1].parse()?,
            "--ep" => ep_name = a[i + 1].clone(),
            "--dec" => dec_file = a[i + 1].clone(),
            "--cache-len" => cache_len = a[i + 1].parse()?,
            "--bind" => {
                bind = true;
                i -= 1;
            }
            "--swap" => {
                swap = true;
                i -= 1;
            }
            "--keep" => {
                swap = true;
                keep = true;
                i -= 1;
            }
            x => bail!("unknown option {x}"),
        }
        i += 2;
    }
    let dir = &a[1];
    let env = e(ort::init_from(&a[0]))?.with_name("smriti-llm").build()?;
    let open = |p: String, gpu: bool| -> Result<Session> {
        // SMRITI_OPT=0..3: optimisation level, to see what it costs at load time.
        let level = match std::env::var("SMRITI_OPT").ok().as_deref() {
            Some("0") => GraphOptimizationLevel::Disable,
            Some("1") => GraphOptimizationLevel::Level1,
            Some("2") => GraphOptimizationLevel::Level2,
            _ => GraphOptimizationLevel::Level3,
        };
        let mut b = e(e(Session::builder(&env))?.with_optimization_level(level))?;
        if std::env::var("SMRITI_DML_NOFUSION").is_ok() {
            b = e(b.with_config_entry("ep.dml.disable_graph_fusion", "1"))?;
        }
        if std::env::var("SMRITI_BARE").is_err() {
            b = e(e(b.with_intra_threads(threads))?.with_config_entry("session.disable_quant_qdq", "1"))?;
        }
        match if gpu { ep_name.as_str() } else { "cpu" } {
            "dml" => {
                b = e(e(b.with_memory_pattern(false))?.with_parallel_execution(false))?;
                b = e(b.with_execution_providers([ort::ep::DirectML::default().build().error_on_failure()]))?;
            }
            "cuda" => b = e(b.with_execution_providers([ort::ep::CUDA::default().build().error_on_failure()]))?,
            _ => {}
        }
        e(b.commit_from_file(&p)).with_context(|| format!("load {p}"))
    };
    // The image encoder runs first, for every photo in the prompt file, and is closed before
    // the decoder is loaded: on DirectML it needs 1.9 GB of the card for itself and the decoder
    // 2.6 to 3.0 GB, so the two cannot be on a 4 GB card together.
    let mut feats: HashMap<String, (Vec<f32>, f64)> = HashMap::new();
    let open_vision = || -> Result<Session> {
        let mut b = e(e(e(Session::builder(&env))?.with_optimization_level(GraphOptimizationLevel::Level3))?.with_intra_threads(threads))?;
        match vision_ep.as_str() {
            "dml" => {
                b = e(e(b.with_memory_pattern(false))?.with_parallel_execution(false))?;
                b = e(b.with_execution_providers([ort::ep::DirectML::default().build().error_on_failure()]))?;
            }
            "cuda" => b = e(b.with_execution_providers([ort::ep::CUDA::default().build().error_on_failure()]))?,
            _ => {}
        }
        e(b.commit_from_file(&vision_path)).with_context(|| format!("load {vision_path}"))
    };
    if !vision_path.is_empty() && !swap {
        let t = Instant::now();
        let mut vis = open_vision()?;
        println!("image encoder on {vision_ep}: load {:.1} s", t.elapsed().as_secs_f64());
        for line in std::fs::read_to_string(&a[2])?.lines() {
            if let Some((p, _)) = line.strip_prefix("@image ").and_then(|r| r.split_once('|')) {
                if !feats.contains_key(p.trim()) {
                    let t = Instant::now();
                    let f = image_features(&mut vis, p.trim())?;
                    feats.insert(p.trim().to_string(), (f, t.elapsed().as_secs_f64() * 1e3));
                }
            }
        }
        drop(vis);
        println!("image encoder closed after {} photo(s), {:.1} s in all", feats.len(), t.elapsed().as_secs_f64());
    }
    let t0 = Instant::now();
    let tok = e(Tokenizer::from_file(format!("{dir}/tokenizer.json")))?;
    let mut embed = open(format!("{dir}/onnx/embed_tokens_q4.onnx"), std::env::var("SMRITI_EMBED_CPU").is_err())?;
    let t_embed = t0.elapsed().as_secs_f64();
    // The decoder may come in parts (split_decoder.py), run one after the other.
    let dec_files: Vec<&str> = dec_file.split(',').collect();
    let mut decs: Vec<Session> = Vec::new();
    for f in &dec_files {
        decs.push(open(format!("{dir}/onnx/{f}"), true)?);
    }
    println!("load {:.1} s (tokenizer and embeddings {:.1}, decoder {:.1})", t0.elapsed().as_secs_f64(), t_embed, t0.elapsed().as_secs_f64() - t_embed);
    let soft_id = i64::from(tok.token_to_id("<image_soft_token>").context("no <image_soft_token>")?);
    // Width of one embedding, read from the decoder's own input.
    let hidden = decs[0].inputs().iter().find(|o| o.name() == "inputs_embeds").and_then(|o| o.dtype().tensor_shape().map(|s| *s.last().unwrap_or(&0) as usize)).filter(|&h| h > 0).unwrap_or(2560);
    let names: Vec<String> = decs.iter().flat_map(|d| d.inputs().iter().map(|o| o.name().to_string())).collect();
    let pasts: Vec<Past> = decs
        .iter()
        .flat_map(|d| d.inputs().iter())
        .filter(|o| o.name().starts_with("past_key_values"))
        .map(|o| {
            let ty = o.dtype();
            let sh = ty.tensor_shape().unwrap();
            Past { name: o.name().to_string(), f16: ty.tensor_type() == Some(TensorElementType::Float16), dims: sh.iter().enumerate().map(|(i, d)| match i { 0 => 1, 2 => 0, _ => *d as usize }).collect() }
        })
        .collect();
    let cpu_mem = MemoryInfo::new(AllocationDevice::CPU, 0, AllocatorType::Arena, MemoryType::Default)?;
    let gpu_mem = MemoryInfo::new(if ep_name == "cuda" { AllocationDevice::CUDA } else { AllocationDevice::DIRECTML }, 0, AllocatorType::Device, MemoryType::Default)?;
    let stops: Vec<i64> = ["<end_of_turn>", "<eos>"].iter().filter_map(|s| tok.token_to_id(s)).map(i64::from).collect();

    warm(&mut decs, &mut embed, &names, &pasts, cache_len, bind, &cpu_mem, &gpu_mem)?;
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
        let mut img_ms = 0.0f64;
        let mut img_feat: Option<Vec<f32>> = None;
        let mut img_part = String::new();
        if let Some(p) = img_path {
            if swap && !feats.contains_key(p) {
                let t = Instant::now();
                // Only the last part of the decoder leaves the card; with one part, all of it.
                if !keep {
                    drop(decs.pop());
                }
                let t_close = t.elapsed().as_secs_f64();
                let mut vis = open_vision()?;
                let t_vload = t.elapsed().as_secs_f64();
                let f = image_features(&mut vis, p)?;
                let t_vrun = t.elapsed().as_secs_f64();
                drop(vis);
                let t_vclose = t.elapsed().as_secs_f64();
                if !keep {
                    decs.push(open(format!("{dir}/onnx/{}", dec_files[dec_files.len() - 1]), true)?);
                }
                let t_dload = t.elapsed().as_secs_f64();
                if !keep {
                    warm(&mut decs, &mut embed, &names, &pasts, cache_len, bind, &cpu_mem, &gpu_mem)?;
                }
                let t_all = t.elapsed().as_secs_f64();
                println!(
                    "photo turn {:.1} s: close decoder part {:.1}, load image encoder {:.1}, run it {:.1}, close it {:.1}, load decoder part {:.1}, warm-up {:.1}",
                    t_all, t_close, t_vload - t_close, t_vrun - t_vload, t_vclose - t_vrun, t_dload - t_vclose, t_all - t_dload
                );
                feats.insert(p.to_string(), (f, t_all * 1e3));
            }
            let (feat, ms) = feats.get(p).cloned().context("this line has an image; pass --vision <vision_encoder.onnx>")?;
            img_ms = ms;
            img_part = format!("\n\n<start_of_image>{}<end_of_image>\n\n", "<image_soft_token>".repeat(feat.len() / hidden));
            img_feat = Some(feat);
        }
        let prompt = format!("<bos><start_of_turn>user\n{img_part}{ask}<end_of_turn>\n<start_of_turn>model\n");
        let ids: Vec<i64> = e(tok.encode(prompt.as_str(), false))?.get_ids().iter().map(|&x| i64::from(x)).collect();
        // SMRITI_ONE=1 (diagnosis only, wrong text): the prompt is cut to its first token, so
        // every step has the same shapes from the start.
        let ids: Vec<i64> = if std::env::var("SMRITI_ONE").is_ok() { ids[..1].to_vec() } else { ids };
        let ids0 = ids.clone();
        let n_in = ids.len();
        let mut pool: HashMap<String, DynValue> = HashMap::new();
        for p in &pasts {
            pool.insert(p.name.clone(), empty(p, cache_len)?);
        }
        let (mut out_ids, mut next, mut pos) = (Vec::<u32>::new(), ids, 0usize);
        let t = Instant::now();
        let mut first_ms = 0.0;
        let (mut embed_ms, mut dec_ms) = (0.0f64, 0.0f64);
        for step in 0..max_new {
            let k = next.len();
            let mut inp: Vec<(String, DynValue)> = Vec::new();
            {
                let te = Instant::now();
                let mut eo = embed.run(SessionInputs::from(vec![("input_ids", Tensor::from_array(([1usize, k], next.clone()))?.into_dyn())]))?;
                let key = eo.keys().next().context("embedding output")?.to_string();
                let mut emb = eo.remove(&key).context("embedding output")?;
                if step == 0 {
                    if let Some(feat) = &img_feat {
                        emb = splice(&emb, &ids0, soft_id, feat, hidden)?;
                    }
                }
                inp.push(("inputs_embeds".into(), emb.into()));
                if step > 0 {
                    embed_ms += te.elapsed().as_secs_f64() * 1e3;
                }
            }
            if names.iter().any(|n| n == "attention_mask") {
                let len = if cache_len > 0 { cache_len } else { pos + k };
                if pos + k > len {
                    println!("     stopped: the cache of {len} slots is full");
                    break;
                }
                let mask: Vec<i64> = (0..len).map(|j| (j < pos + k) as i64).collect();
                inp.push(("attention_mask".into(), Tensor::from_array(([1usize, len], mask))?.into_dyn().into()));
            }
            if names.iter().any(|n| n == "num_logits_to_keep") {
                inp.push(("num_logits_to_keep".into(), Tensor::from_array((Vec::<usize>::new(), vec![1i64]))?.into_dyn().into()));
            }
            if names.iter().any(|n| n == "position_ids") {
                inp.push(("position_ids".into(), Tensor::from_array(([1usize, k], (pos as i64..(pos + k) as i64).collect::<Vec<i64>>()))?.into_dyn().into()));
            }
            pool.extend(inp);
            let td = Instant::now();
            let tkn = decode_step(&mut decs, &mut pool, bind, &cpu_mem, &gpu_mem)?;
            if step > 0 {
                dec_ms += td.elapsed().as_secs_f64() * 1e3;
            }
            if step == 0 {
                first_ms = t.elapsed().as_secs_f64() * 1e3;
            }
            // SMRITI_FREEZE=1 (diagnosis only, wrong text): the position stops advancing after
            // the second step, to see whether a changing position costs time on the GPU.
            if step < 2 || std::env::var("SMRITI_FREEZE").is_err() {
                pos += k;
            }
            if stops.contains(&tkn) {
                break;
            }
            out_ids.push(tkn as u32);
            next = vec![tkn];
        }
        let total = t.elapsed().as_secs_f64();
        let text = e(tok.decode(&out_ids, true))?;
        println!("---\nASK  {}\nOUT  {}", ask.lines().last().unwrap_or(""), text.trim().replace('\n', " "));
        let steps = out_ids.len().max(1) as f64;
        println!("     per step after the first: embedding {:.0} ms, decoder {:.0} ms", embed_ms / steps, dec_ms / steps);
        if img_path.is_some() {
            println!("     image encoder {img_ms:.0} ms");
        }
        println!("     {n_in} tokens in ({first_ms:.0} ms to first token), {} out, {:.0} ms per token after that, {total:.1} s in all", out_ids.len(), (total * 1e3 - first_ms) / out_ids.len().max(1) as f64);
    }
    Ok(())
}
