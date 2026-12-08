//! Phase 0 part B: does a model give the same output on the GPU as on the CPU, and how fast?
//! Feeds every input the same pseudo-random values on both, compares the first output.
//!
//! same <onnxruntime.dll> <model.onnx> <dml|cuda> --in name=1,3,64,512 [--in ...] [--iters N]
//!
//! Inputs are float32 or float16 (taken from the model); integer inputs get ones.

use anyhow::{Context, Result, bail};
use half::f16;
use ort::environment::Environment;
use ort::ep;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue, SessionInputs};
use ort::value::{Tensor, TensorElementType};
use std::time::Instant;

fn e<T, E: std::fmt::Display>(r: std::result::Result<T, E>) -> Result<T> {
    r.map_err(|x| anyhow::anyhow!("{x}"))
}

fn open(env: &Environment, model: &str, provider: &str, shapes: &[(String, Vec<usize>)]) -> Result<Session> {
    // SMRITI_OPT=0..3 sets the optimisation level of the GPU session; SMRITI_DML_NOFUSION=1
    // makes DirectML run node by node instead of as one fused graph. Both are for diagnosis.
    let level = match (provider != "cpu").then(|| std::env::var("SMRITI_OPT").ok()).flatten().as_deref() {
        Some("0") => GraphOptimizationLevel::Disable,
        Some("1") => GraphOptimizationLevel::Level1,
        Some("2") => GraphOptimizationLevel::Level2,
        _ => GraphOptimizationLevel::Level3,
    };
    let mut b = e(e(Session::builder(env))?.with_optimization_level(level))?;
    if provider == "dml" && std::env::var("SMRITI_DML_NOFUSION").is_ok() {
        b = e(b.with_config_entry("ep.dml.disable_graph_fusion", "1"))?;
    }
    match provider {
        "dml" => {
            b = e(e(b.with_memory_pattern(false))?.with_parallel_execution(false))?;
            b = e(b.with_execution_providers([ep::DirectML::default().build().error_on_failure()]))?;
        }
        "cuda" => b = e(b.with_execution_providers([ep::CUDA::default().build().error_on_failure()]))?,
        "cpu" => {}
        x => bail!("unknown provider {x}"),
    }
    let _ = shapes;
    e(b.commit_from_file(model)).with_context(|| format!("load {model} on {provider}"))
}

fn run(s: &mut Session, shapes: &[(String, Vec<usize>)], iters: usize) -> Result<(Vec<f32>, f64)> {
    let kinds: Vec<(String, Option<TensorElementType>)> = s.inputs().iter().map(|i| (i.name().to_string(), i.dtype().tensor_type())).collect();
    let mut out = Vec::new();
    let mut times = Vec::new();
    for it in 0..iters + 1 {
        let mut inp: Vec<(String, SessionInputValue)> = Vec::new();
        for (name, ty) in &kinds {
            let shape = shapes.iter().find(|x| &x.0 == name).with_context(|| format!("no --in for {name}"))?.1.clone();
            let n: usize = shape.iter().product();
            // A fixed linear congruential sequence in -1..1, the same on every provider.
            let mut x = 12345u32;
            let vals: Vec<f32> = (0..n)
                .map(|_| {
                    x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                    (x >> 8) as f32 / 8388608.0 - 1.0
                })
                .collect();
            let v: SessionInputValue = match ty {
                Some(TensorElementType::Float32) => Tensor::from_array((shape, vals))?.into_dyn().into(),
                Some(TensorElementType::Float16) => Tensor::from_array((shape, vals.iter().map(|&v| f16::from_f32(v)).collect::<Vec<f16>>()))?.into_dyn().into(),
                Some(TensorElementType::Int64) => Tensor::from_array((shape, vec![1i64; n]))?.into_dyn().into(),
                t => bail!("input {name}: unsupported type {t:?}"),
            };
            inp.push((name.clone(), v));
        }
        let t = Instant::now();
        let o = s.run(SessionInputs::from(inp))?;
        let v = &o[0];
        let flat: Vec<f32> = match v.try_extract_tensor::<f32>() {
            Ok((_, d)) => d.to_vec(),
            Err(_) => v.try_extract_tensor::<f16>()?.1.iter().map(|x| x.to_f32()).collect(),
        };
        if it > 0 {
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
        out = flat;
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Ok((out, times[times.len() / 2]))
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 3 {
        bail!("usage: same <dll> <model.onnx> <dml|cuda> --in name=d0,d1,... [--iters N]");
    }
    let mut shapes: Vec<(String, Vec<usize>)> = Vec::new();
    let mut iters = 10usize;
    let mut i = 3;
    while i < a.len() {
        match a[i].as_str() {
            "--in" => {
                let (n, d) = a[i + 1].split_once('=').context("--in name=dims")?;
                shapes.push((n.to_string(), d.split(',').filter(|x| !x.is_empty()).map(|x| x.parse()).collect::<std::result::Result<_, _>>()?));
            }
            "--iters" => iters = a[i + 1].parse()?,
            x => bail!("unknown option {x}"),
        }
        i += 2;
    }
    let env = e(ort::init_from(&a[0]))?.with_name("smriti-same").build()?;
    let (cpu, cpu_ms) = run(&mut open(&env, &a[1], "cpu", &shapes)?, &shapes, iters.min(3))?;
    let (gpu, gpu_ms) = run(&mut open(&env, &a[1], &a[2], &shapes)?, &shapes, iters)?;
    if cpu.len() != gpu.len() {
        bail!("output sizes differ: {} and {}", cpu.len(), gpu.len());
    }
    let dot: f64 = cpu.iter().zip(&gpu).map(|(x, y)| *x as f64 * *y as f64).sum();
    let na: f64 = cpu.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = gpu.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let max = cpu.iter().zip(&gpu).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let scale = cpu.iter().map(|x| x.abs()).fold(0f32, f32::max);
    let nan = gpu.iter().filter(|x| !x.is_finite()).count();
    if nan > 0 {
        println!("{} of {} GPU numbers are not finite", nan, gpu.len());
    }
    println!("{}: cpu {cpu_ms:.1} ms, {} {gpu_ms:.1} ms; cosine {:.6}, largest difference {max:.4} (largest value {scale:.2}), {} numbers", a[1], a[2], dot / (na * nb), cpu.len());
    Ok(())
}
