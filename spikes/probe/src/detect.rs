//! Phase 0 spike: RF-DETR (or any DETR-style export with `logits` and `pred_boxes`).
//! detect <onnxruntime.dll> <model.onnx> <config.json> <image> <dml|cpu> [--size N] [--norm] [--thresh T] [--iters N]

use anyhow::{Context, Result, bail};
use half::f16;
use image::imageops::FilterType;
use ort::ep;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{Tensor, TensorElementType};
use std::time::Instant;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 5 {
        bail!("usage: detect <dll> <model> <config.json> <image> <dml|cpu> [options]");
    }
    let (dll, model, config, image_path, provider) = (&a[0], &a[1], &a[2], &a[3], &a[4]);
    let (mut size, mut norm, mut thresh, mut iters) = (512u32, false, 0.4f32, 20usize);
    let (mut opt, mut cfgs, mut fix) = (3u8, Vec::<(String, String)>::new(), true);
    let mut i = 5;
    while i < a.len() {
        match a[i].as_str() {
            "--size" => { size = a[i + 1].parse()?; i += 2; }
            "--thresh" => { thresh = a[i + 1].parse()?; i += 2; }
            "--iters" => { iters = a[i + 1].parse()?; i += 2; }
            "--norm" => { norm = true; i += 1; }
            "--opt" => { opt = a[i + 1].parse()?; i += 2; }
            "--nofix" => { fix = false; i += 1; }
            "--cfg" => { let (k, v) = a[i + 1].split_once('=').context("--cfg k=v")?; cfgs.push((k.into(), v.into())); i += 2; }
            x => bail!("unknown option {x}"),
        }
    }
    let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(config)?)?;
    let label = |c: usize| cfg["id2label"][c.to_string()].as_str().unwrap_or("?").to_string();

    let img = image::open(image_path)?.to_rgb8();
    let (w, h) = img.dimensions();
    let r = image::imageops::resize(&img, size, size, FilterType::Triangle);
    let n = (size * size) as usize;
    let (mean, std) = ([0.485f32, 0.456, 0.406], [0.229f32, 0.224, 0.225]);
    let mut data = vec![0f32; 3 * n];
    for (k, p) in r.pixels().enumerate() {
        for c in 0..3 {
            let v = p[c] as f32 / 255.0;
            data[c * n + k] = if norm { (v - mean[c]) / std[c] } else { v };
        }
    }

    let t0 = Instant::now();
    let env = ort::init_from(dll).map_err(|e| anyhow::anyhow!("load {dll}: {e}"))?.with_name("smriti-detect").build()?;
    let mut b = Session::builder(&env).map_err(|e| anyhow::anyhow!("{e}"))?
        .with_optimization_level(match opt { 0 => GraphOptimizationLevel::Disable, 1 => GraphOptimizationLevel::Level1, 2 => GraphOptimizationLevel::Level2, _ => GraphOptimizationLevel::Level3 }).map_err(|e| anyhow::anyhow!("{e}"))?;
    for (k, v) in &cfgs {
        b = b.with_config_entry(k.as_str(), v.as_str()).map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    for (name, v) in [("batch_size", 1i64), ("num_channels", 3), ("height", size as i64), ("width", size as i64)] {
        if fix {
            b = b.with_dimension_override(name, v).map_err(|e| anyhow::anyhow!("{e}"))?;
        }
    }
    if provider == "dml" {
        b = b.with_memory_pattern(false).map_err(|e| anyhow::anyhow!("{e}"))?;
        b = b.with_parallel_execution(false).map_err(|e| anyhow::anyhow!("{e}"))?;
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
    let in_name = session.inputs()[0].name().to_string();
    let in_type = session.inputs()[0].dtype().tensor_type().context("input")?;
    let shape = [1usize, 3, size as usize, size as usize];

    let get = |v: &ort::value::DynValue| -> Result<(Vec<i64>, Vec<f32>)> {
        Ok(match v.try_extract_tensor::<f32>() {
            Ok((sh, d)) => (sh.iter().copied().collect(), d.to_vec()),
            Err(_) => { let (sh, d) = v.try_extract_tensor::<f16>()?; (sh.iter().copied().collect(), d.iter().map(|x| x.to_f32()).collect()) }
        })
    };
    let mut times = Vec::new();
    let mut dets: Vec<(f32, String, [f32; 4])> = Vec::new();
    for it in 0..iters + 1 {
        let t = Instant::now();
        let outputs = match in_type {
            TensorElementType::Float32 => session.run(ort::inputs![in_name.as_str() => Tensor::from_array((shape, data.clone()))?])?,
            TensorElementType::Float16 => session.run(ort::inputs![in_name.as_str() => Tensor::from_array((shape, data.iter().map(|&x| f16::from_f32(x)).collect::<Vec<f16>>()))?])?,
            t => bail!("unsupported input type {t:?}"),
        };
        let (ls, logits) = get(&outputs["logits"])?;
        let (_, boxes) = get(&outputs["pred_boxes"])?;
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        if it == 0 {
            println!("first run {ms:.1} ms");
            let (q, c) = (ls[1] as usize, ls[2] as usize);
            for qi in 0..q {
                let row = &logits[qi * c..(qi + 1) * c];
                let (ci, &lg) = row.iter().enumerate().max_by(|x, y| x.1.partial_cmp(y.1).unwrap()).unwrap();
                let score = 1.0 / (1.0 + (-lg).exp());
                if score >= thresh {
                    let bx = &boxes[qi * 4..qi * 4 + 4];
                    let (cx, cy, bw, bh) = (bx[0], bx[1], bx[2], bx[3]);
                    dets.push((score, label(ci), [(cx - bw / 2.0) * w as f32, (cy - bh / 2.0) * h as f32, (cx + bw / 2.0) * w as f32, (cy + bh / 2.0) * h as f32]));
                }
            }
            println!("logits shape {ls:?}");
        } else { times.push(ms); }
    }
    times.sort_by(|x, y| x.partial_cmp(y).unwrap());
    dets.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap());
    println!("provider {provider}  load {load_ms} ms  median {:.1} ms  image {w}x{h}  detections >= {thresh}: {}", times[times.len() / 2], dets.len());
    for (s, l, b) in dets.iter().take(15) {
        println!("  {s:.2} {l:<14} [{:.0}, {:.0}, {:.0}, {:.0}]", b[0], b[1], b[2], b[3]);
    }
    Ok(())
}
