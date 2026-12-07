//! Phase 0 spike: load ONNX Runtime by full path, register DirectML or the
//! CPU, run one vision encoder on one image, time it, write the embedding.
//!
//! probe <onnxruntime.dll> <model.onnx> <image> <dml|cpu> <out.json> [--size N] [--resize N]
//!       [--mean r,g,b] [--std r,g,b] [--iters N] [--batch N] [--pool cls|pooler|first]

use anyhow::{Context, Result, bail};
use half::f16;
use image::imageops::FilterType;
use ort::ep;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{Tensor, TensorElementType};
use std::time::Instant;

struct Args {
    dll: String,
    model: String,
    image: String,
    ep: String,
    out: String,
    size: u32,
    resize: u32,
    mean: [f32; 3],
    std: [f32; 3],
    iters: usize,
    batch: usize,
    pool: String,
    squash: bool,
    dims: Vec<(String, i64)>,
    threads: usize,
    filter: FilterType,
}

fn triple(s: &str) -> Result<[f32; 3]> {
    let v: Vec<f32> = s.split(',').map(|x| x.trim().parse()).collect::<std::result::Result<_, _>>()?;
    if v.len() != 3 {
        bail!("expected r,g,b");
    }
    Ok([v[0], v[1], v[2]])
}

fn args() -> Result<Args> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 5 {
        bail!("usage: probe <onnxruntime.dll> <model.onnx> <image> <dml|cpu> <out.json> [options]");
    }
    let mut r = Args {
        dll: a[0].clone(),
        model: a[1].clone(),
        image: a[2].clone(),
        ep: a[3].clone(),
        out: a[4].clone(),
        size: 224,
        resize: 256,
        mean: [0.485, 0.456, 0.406],
        std: [0.229, 0.224, 0.225],
        iters: 20,
        batch: 1,
        pool: "cls".into(),
        squash: false,
        dims: Vec::new(),
        threads: 0,
        filter: FilterType::CatmullRom,
    };
    let mut i = 5;
    while i < a.len() {
        let v = a.get(i + 1).cloned().unwrap_or_default();
        match a[i].as_str() {
            "--size" => r.size = v.parse()?,
            "--resize" => r.resize = v.parse()?,
            "--mean" => r.mean = triple(&v)?,
            "--std" => r.std = triple(&v)?,
            "--iters" => r.iters = v.parse()?,
            "--batch" => r.batch = v.parse()?,
            "--pool" => r.pool = v,
            "--threads" => r.threads = v.parse()?,
            "--filter" => r.filter = if v == "bilinear" { FilterType::Triangle } else { FilterType::CatmullRom },
            // Fix a symbolic dimension at load, e.g. --dim batch_size=1 (DirectML is faster with static shapes).
            "--dim" => {
                let (n, x) = v.split_once('=').context("--dim name=value")?;
                r.dims.push((n.to_string(), x.parse()?));
            }
            // Resize straight to size x size, ignoring aspect ratio (SigLIP).
            "--squash" => {
                r.squash = true;
                i += 1;
                continue;
            }
            x => bail!("unknown option {x}"),
        }
        i += 2;
    }
    Ok(r)
}

/// Shortest edge to `resize` (bicubic), centre crop to `size`, scale to 0..1,
/// normalise, CHW. With `squash`: resize to size x size directly.
fn preprocess(path: &str, a: &Args) -> Result<Vec<f32>> {
    let img = image::open(path).with_context(|| format!("open {path}"))?.to_rgb8();
    let (w, h) = img.dimensions();
    let s = a.size;
    let crop = if a.squash {
        image::imageops::resize(&img, s, s, a.filter)
    } else {
        let (nw, nh) = if w < h {
            (a.resize, ((h as f64) * (a.resize as f64) / (w as f64)) as u32)
        } else {
            (((w as f64) * (a.resize as f64) / (h as f64)) as u32, a.resize)
        };
        let r = image::imageops::resize(&img, nw, nh, a.filter);
        let x0 = (nw - s) / 2;
        let y0 = (nh - s) / 2;
        image::imageops::crop_imm(&r, x0, y0, s, s).to_image()
    };
    let n = (s * s) as usize;
    let mut out = vec![0f32; 3 * n];
    for (i, p) in crop.pixels().enumerate() {
        for c in 0..3 {
            out[c * n + i] = (p[c] as f32 / 255.0 - a.mean[c]) / a.std[c];
        }
    }
    Ok(out)
}

fn main() -> Result<()> {
    let a = args()?;
    let t0 = Instant::now();
    let env = ort::init_from(&a.dll).map_err(|e| anyhow::anyhow!("load {}: {e}", a.dll))?.with_name("smriti-probe").build()?;
    let mut b = Session::builder(&env)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    for (n, x) in &a.dims {
        b = b.with_dimension_override(n.as_str(), *x).map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    if a.threads > 0 {
        b = b.with_intra_threads(a.threads).map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    match a.ep.as_str() {
        "dml" => {
            // DirectML needs memory patterns off and sequential execution.
            b = b.with_memory_pattern(false).map_err(|e| anyhow::anyhow!("{e}"))?;
            b = b.with_parallel_execution(false).map_err(|e| anyhow::anyhow!("{e}"))?;
            let dml = ep::DirectML::default().with_performance_preference(ep::directml::PerformancePreference::HighPerformance).build().error_on_failure();
            b = b.with_execution_providers([dml]).map_err(|e| anyhow::anyhow!("DirectML did not register: {e}"))?;
        }
        "cuda" => b = b.with_execution_providers([ep::CUDA::default().build().error_on_failure()]).map_err(|e| anyhow::anyhow!("CUDA did not register: {e}"))?,
        "cpu" => {}
        x => bail!("unknown provider {x}"),
    }
    let mut session = b.commit_from_file(&a.model).map_err(|e| anyhow::anyhow!("load {}: {e}", a.model))?;
    let load_ms = t0.elapsed().as_millis();

    for i in session.inputs() {
        println!("input  {} {:?}", i.name(), i.dtype());
    }
    for o in session.outputs() {
        println!("output {} {:?}", o.name(), o.dtype());
    }
    let in_name = session.inputs()[0].name().to_string();
    let in_type = session.inputs()[0].dtype().tensor_type().context("input is not a tensor")?;
    let out_names: Vec<String> = session.outputs().iter().map(|o| o.name().to_string()).collect();

    let one = preprocess(&a.image, &a)?;
    let mut data = Vec::with_capacity(one.len() * a.batch);
    for _ in 0..a.batch {
        data.extend_from_slice(&one);
    }
    let shape = [a.batch, 3, a.size as usize, a.size as usize];

    let mut times = Vec::new();
    let mut emb: Vec<f32> = Vec::new();
    let mut out_shape: Vec<i64> = Vec::new();
    let want = match a.pool.as_str() {
        "pooler" => out_names.iter().find(|n| n.contains("pooler")).cloned().context("no pooler output")?,
        "embeds" => out_names.iter().find(|n| n.contains("embeds")).cloned().context("no embeds output")?,
        _ => out_names[0].clone(),
    };
    for it in 0..a.iters + 1 {
        let t = Instant::now();
        let outputs = match in_type {
            TensorElementType::Float32 => session.run(ort::inputs![in_name.as_str() => Tensor::from_array((shape, data.clone()))?])?,
            TensorElementType::Float16 => {
                let d: Vec<f16> = data.iter().map(|&x| f16::from_f32(x)).collect();
                session.run(ort::inputs![in_name.as_str() => Tensor::from_array((shape, d))?])?
            }
            t => bail!("unsupported input type {t:?}"),
        };
        let v = &outputs[want.as_str()];
        let (sh, flat): (Vec<i64>, Vec<f32>) = match v.try_extract_tensor::<f32>() {
            Ok((sh, d)) => (sh.iter().copied().collect(), d.to_vec()),
            Err(_) => {
                let (sh, d) = v.try_extract_tensor::<f16>()?;
                (sh.iter().copied().collect(), d.iter().map(|x| x.to_f32()).collect())
            }
        };
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        if it == 0 {
            println!("first run {ms:.1} ms (includes warm-up)");
            // First item of the batch; a [B, T, D] output gives token 0 (CLS).
            let dim = *sh.last().unwrap() as usize;
            emb = flat[..dim].to_vec();
            out_shape = sh;
        } else {
            times.push(ms);
        }
    }
    let norm = emb.iter().map(|x| x * x).sum::<f32>().sqrt();
    let emb: Vec<f32> = emb.iter().map(|x| x / norm).collect();
    times.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let med = times[times.len() / 2];
    println!("provider {}  load {} ms  output {} {:?}", a.ep, load_ms, want, out_shape);
    println!("median {:.1} ms per batch of {}  = {:.1} ms per image  ({:.1} images/s)", med, a.batch, med / a.batch as f64, 1000.0 * a.batch as f64 / med);
    println!("embedding dim {}  raw norm {:.3}  first 4: {:?}", emb.len(), norm, &emb[..4]);
    std::fs::write(&a.out, serde_json::to_string(&emb)?)?;
    Ok(())
}
