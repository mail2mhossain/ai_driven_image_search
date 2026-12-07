//! Phase 0 part B spike: a small Bengali to English translation model (Marian,
//! opus-mt-bn-en, 8-bit ONNX) on the CPU. Greedy decoding with the key/value cache.
//! Each line of the input file is one query.
//!
//! mt <onnxruntime.dll> <model_dir> <queries.txt> [--threads N] [--max N]

use anyhow::{Context, Result, bail};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue, SessionInputs};
use ort::value::{DynValue, Tensor};
use std::collections::HashMap;
use std::time::Instant;
use tokenizers::Tokenizer;

fn e<T, E: std::fmt::Display>(r: std::result::Result<T, E>) -> Result<T> {
    r.map_err(|x| anyhow::anyhow!("{x}"))
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 3 {
        bail!("usage: mt <dll> <model_dir> <queries.txt> [--threads N] [--max N]");
    }
    let (mut threads, mut max_new) = (4usize, 64usize);
    let mut ep_name = "cpu".to_string();
    let mut suffix = "_quantized".to_string();
    // --no-cache: every step re-reads all tokens so far through the decoder's first branch.
    let mut no_cache = false;
    let mut opt = 3u32;
    // --with-past <ep>: steps after the first use the separate decoder_with_past_model on <ep>.
    let mut with_past = String::new();
    let mut i = 3;
    while i < a.len() {
        match a[i].as_str() {
            "--threads" => threads = a[i + 1].parse()?,
            "--ep" => ep_name = a[i + 1].clone(),
            "--suffix" => suffix = if a[i + 1] == "none" { String::new() } else { a[i + 1].clone() },
            "--max" => max_new = a[i + 1].parse()?,
            "--opt" => opt = a[i + 1].parse()?,
            "--with-past" => with_past = a[i + 1].clone(),
            "--no-cache" => {
                no_cache = true;
                i += 1;
                continue;
            }
            x => bail!("unknown option {x}"),
        }
        i += 2;
    }
    let dir = &a[1];
    let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/config.json"))?)?;
    let start = cfg["decoder_start_token_id"].as_i64().context("decoder_start_token_id")?;
    let eos = cfg["eos_token_id"].as_i64().context("eos_token_id")?;
    let heads = cfg["decoder_attention_heads"].as_u64().context("heads")? as usize;
    let dim = cfg["d_model"].as_u64().context("d_model")? as usize / heads;

    let env = e(ort::init_from(&a[0]))?.with_name("smriti-mt").build()?;
    // --ep takes one provider for both parts, or "encoder,decoder" (for example dml,cpu).
    let (enc_ep, dec_ep) = ep_name.split_once(',').unwrap_or((ep_name.as_str(), ep_name.as_str()));
    let open = |p: String, ep_name: &str| -> Result<Session> {
        let mut b = e(e(e(Session::builder(&env))?.with_optimization_level(match opt { 0 => GraphOptimizationLevel::Disable, 1 => GraphOptimizationLevel::Level1, 2 => GraphOptimizationLevel::Level2, _ => GraphOptimizationLevel::Level3 }))?.with_intra_threads(threads))?;
        match ep_name {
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
    // This export's tokenizer.json has an empty "Precompiled" normaliser, which the Rust
    // tokenizers crate refuses. NFKC stands in for SentencePiece's own normalisation.
    let mut tj: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/tokenizer.json"))?)?;
    if tj["normalizer"]["precompiled_charsmap"].is_null() {
        tj["normalizer"] = serde_json::json!({"type": "NFKC"});
    }
    let tok = e(Tokenizer::from_bytes(serde_json::to_vec(&tj)?))?;
    let mut enc = open(format!("{dir}/onnx/encoder_model{suffix}.onnx"), enc_ep)?;
    let mut dec = open(format!("{dir}/onnx/decoder_model_merged{suffix}.onnx"), dec_ep)?;
    let mut dec2 = if with_past.is_empty() { None } else { Some(open(format!("{dir}/onnx/decoder_with_past_model{suffix}.onnx"), with_past.as_str())?) };
    let dec2_inputs: Vec<String> = dec2.as_ref().map(|d| d.inputs().iter().map(|o| o.name().to_string()).collect()).unwrap_or_default();
    println!("load {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    let pasts: Vec<String> = dec.inputs().iter().map(|o| o.name().to_string()).filter(|n| n.starts_with("past_key_values")).collect();

    let mut times = Vec::new();
    for line in std::fs::read_to_string(&a[2])?.lines().filter(|l| !l.trim().is_empty()) {
        let t = Instant::now();
        let mut ids: Vec<i64> = e(tok.encode(line.trim(), true))?.get_ids().iter().map(|&x| i64::from(x)).collect();
        if ids.last() != Some(&eos) {
            ids.push(eos);
        }
        let n = ids.len();
        let mask = || Tensor::from_array(([1usize, n], vec![1i64; n]));
        let mut eo = enc.run(ort::inputs!["input_ids" => Tensor::from_array(([1usize, n], ids.clone()))?, "attention_mask" => mask()?])?;
        let hidden = eo.remove("last_hidden_state").context("encoder output")?;

        let mut past: HashMap<String, DynValue> = HashMap::new();
        for p in &pasts {
            past.insert(p.clone(), Tensor::<f32>::from_array(([1usize, heads, 0, dim], Vec::<f32>::new()))?.into_dyn());
        }
        let (mut out_ids, mut next) = (Vec::<u32>::new(), start);
        for step in 0..max_new {
            let mut inp: Vec<(String, SessionInputValue)> = vec![
                ("input_ids".into(), if no_cache { let mut all = vec![start]; all.extend(out_ids.iter().map(|&x| i64::from(x))); Tensor::from_array(([1usize, all.len()], all))?.into_dyn().into() } else { Tensor::from_array(([1usize, 1], vec![next]))?.into_dyn().into() }),
                ("encoder_attention_mask".into(), mask()?.into_dyn().into()),
                ("encoder_hidden_states".into(), SessionInputValue::from(hidden.view())),
                ("use_cache_branch".into(), Tensor::from_array(([1usize], vec![step > 0 && !no_cache]))?.into_dyn().into()),
            ];
            for p in &pasts {
                inp.push((p.clone(), SessionInputValue::from(past[p].view())));
            }
            let mut out = match dec2.as_mut() {
                Some(d2) if step > 0 => {
                    inp.retain(|(n, _)| dec2_inputs.contains(n));
                    d2.run(SessionInputs::from(inp))?
                }
                _ => dec.run(SessionInputs::from(inp))?,
            };
            let tkn = {
                let (sh, d) = out["logits"].try_extract_tensor::<f32>()?;
                let vocab = *sh.last().context("logits")? as usize;
                let row = &d[d.len() - vocab..];
                // The start/pad token is never a valid output (bad_words_ids in the config).
                (0..vocab).filter(|&j| j as i64 != start).fold((0usize, f32::MIN), |b, j| if row[j] > b.1 { (j, row[j]) } else { b }).0 as i64
            };
            let mut fresh = Vec::new();
            for p in &pasts {
                // After the first step the cross-attention cache does not change; the cached
                // branch returns placeholders for it, so the first step's values are kept.
                if no_cache || (step > 0 && p.contains(".encoder.")) {
                    continue;
                }
                let pres = p.replace("past_key_values", "present");
                fresh.push((p.clone(), out.remove(&pres).with_context(|| format!("no {pres}"))?));
            }
            drop(out);
            past.extend(fresh);
            if tkn == eos {
                break;
            }
            out_ids.push(tkn as u32);
            next = tkn;
        }
        let ms = t.elapsed().as_secs_f64() * 1e3;
        times.push(ms);
        println!("{:>5.0} ms  {} in, {} out  {}  =>  {}", ms, n, out_ids.len(), line.trim(), e(tok.decode(&out_ids, true))?);
    }
    times.sort_by(|x, y| x.partial_cmp(y).unwrap());
    println!("median {:.0} ms, slowest {:.0} ms", times[times.len() / 2], times[times.len() - 1]);
    Ok(())
}
