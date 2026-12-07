//! Phase 0 spike: run a text encoder (SigLIP 2 text tower, BGE-M3) on one string.
//!
//! textprobe <onnxruntime.dll> <model.onnx> <tokenizer.json> <dml|cpu> <out.json> <text>
//!           [--len N] [--pad-id N] [--lower] [--out name] [--iters N] [--no-pad]

use anyhow::{Context, Result, bail};
use half::f16;
use ort::ep;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use std::time::Instant;
use tokenizers::Tokenizer;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 6 {
        bail!("usage: textprobe <dll> <model> <tokenizer.json> <dml|cpu> <out.json> <text> [options]");
    }
    let (dll, model, tok_path, provider, out, mut text) = (&a[0], &a[1], &a[2], &a[3], &a[4], a[5].clone());
    let (mut len, mut pad_id, mut lower, mut want, mut iters, mut pad) = (64usize, 0i64, false, String::new(), 10usize, true);
    let mut opt = 3u8;
    let mut i = 6;
    while i < a.len() {
        match a[i].as_str() {
            "--len" => { len = a[i + 1].parse()?; i += 2; }
            "--pad-id" => { pad_id = a[i + 1].parse()?; i += 2; }
            "--out" => { want = a[i + 1].clone(); i += 2; }
            "--iters" => { iters = a[i + 1].parse()?; i += 2; }
            "--opt" => { opt = a[i + 1].parse()?; i += 2; }
            "--lower" => { lower = true; i += 1; }
            "--no-pad" => { pad = false; i += 1; }
            x => bail!("unknown option {x}"),
        }
    }
    if lower {
        text = text.to_lowercase();
    }
    let tok = Tokenizer::from_file(tok_path).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
    let enc = tok.encode(text.as_str(), true).map_err(|e| anyhow::anyhow!("encode: {e}"))?;
    let mut ids: Vec<i64> = enc.get_ids().iter().map(|&x| x as i64).collect();
    println!("text {:?}\ntokens {:?}\nids {:?}", text, enc.get_tokens(), ids);
    let real = ids.len().min(len);
    ids.truncate(len);
    if pad {
        ids.resize(len, pad_id);
    }
    let n = ids.len();
    let mask: Vec<i64> = (0..n).map(|k| if k < real { 1 } else { 0 }).collect();

    let t0 = Instant::now();
    let env = ort::init_from(dll).map_err(|e| anyhow::anyhow!("load {dll}: {e}"))?.with_name("smriti-textprobe").build()?;
    let mut b = Session::builder(&env).map_err(|e| anyhow::anyhow!("{e}"))?
        .with_optimization_level(match opt { 0 => GraphOptimizationLevel::Disable, 1 => GraphOptimizationLevel::Level1, 2 => GraphOptimizationLevel::Level2, _ => GraphOptimizationLevel::Level3 }).map_err(|e| anyhow::anyhow!("{e}"))?;
    if provider == "dml" {
        b = b.with_memory_pattern(false).map_err(|e| anyhow::anyhow!("{e}"))?;
        b = b.with_parallel_execution(false).map_err(|e| anyhow::anyhow!("{e}"))?;
        b = b.with_dimension_override("batch_size", 1).map_err(|e| anyhow::anyhow!("{e}"))?;
        b = b.with_dimension_override("sequence_length", n as i64).map_err(|e| anyhow::anyhow!("{e}"))?;
        let dml = ep::DirectML::default().with_performance_preference(ep::directml::PerformancePreference::HighPerformance).build().error_on_failure();
        b = b.with_execution_providers([dml]).map_err(|e| anyhow::anyhow!("DirectML did not register: {e}"))?;
    }
    if provider == "cuda" {
        b = b.with_execution_providers([ep::CUDA::default().build().error_on_failure()]).map_err(|e| anyhow::anyhow!("CUDA did not register: {e}"))?;
    }
    let mut session = b.commit_from_file(model).map_err(|e| anyhow::anyhow!("load {model}: {e}"))?;
    let load_ms = t0.elapsed().as_millis();
    for x in session.inputs() { println!("input  {} {:?}", x.name(), x.dtype()); }
    for x in session.outputs() { println!("output {} {:?}", x.name(), x.dtype()); }
    let in_names: Vec<String> = session.inputs().iter().map(|x| x.name().to_string()).collect();
    let out_names: Vec<String> = session.outputs().iter().map(|x| x.name().to_string()).collect();
    let want = if want.is_empty() { out_names[0].clone() } else { out_names.iter().find(|x| x.contains(&want)).cloned().context("no such output")? };

    let mut times = Vec::new();
    let mut emb: Vec<f32> = Vec::new();
    let mut shape: Vec<i64> = Vec::new();
    for it in 0..iters + 1 {
        let t = Instant::now();
        let mut inputs: Vec<(std::borrow::Cow<str>, ort::session::SessionInputValue)> = Vec::new();
        for name in &in_names {
            let v = match name.as_str() {
                "input_ids" => ids.clone(),
                "attention_mask" => mask.clone(),
                "token_type_ids" => vec![0i64; n],
                x => bail!("unexpected input {x}"),
            };
            inputs.push((name.clone().into(), Tensor::from_array(([1usize, n], v))?.into()));
        }
        let outputs = session.run(inputs)?;
        let v = &outputs[want.as_str()];
        let (sh, flat): (Vec<i64>, Vec<f32>) = match v.try_extract_tensor::<f32>() {
            Ok((sh, d)) => (sh.iter().copied().collect(), d.to_vec()),
            Err(_) => { let (sh, d) = v.try_extract_tensor::<f16>()?; (sh.iter().copied().collect(), d.iter().map(|x| x.to_f32()).collect()) }
        };
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        if it == 0 {
            println!("first run {ms:.1} ms");
            let dim = *sh.last().unwrap() as usize;
            emb = flat[..dim].to_vec();   // [1, D] pooled, or token 0 of [1, T, D]
            shape = sh;
        } else { times.push(ms); }
    }
    let norm = emb.iter().map(|x| x * x).sum::<f32>().sqrt();
    let emb: Vec<f32> = emb.iter().map(|x| x / norm).collect();
    times.sort_by(|x, y| x.partial_cmp(y).unwrap());
    println!("provider {provider}  load {load_ms} ms  output {want} {shape:?}  median {:.1} ms  dim {}  first 4 {:?}", times[times.len() / 2], emb.len(), &emb[..4]);
    std::fs::write(out, serde_json::to_string(&emb)?)?;
    Ok(())
}
