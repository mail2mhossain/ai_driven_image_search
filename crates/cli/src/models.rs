//! Commands that load models: status, self-test, and timing of each model.
use anyhow::{Context, Result};
use smriti_core::Profile;
use smriti_inference::manifest::{Manifest, installed, models_dir};
use smriti_inference::{Engine, EngineConfig, Kind, Priority, prep};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The runtime library: `SMRITI_ORT_DLL`, beside this program, or the repository's copy.
fn runtime_library() -> Result<PathBuf> {
    let name = smriti_platform::RUNTIME_LIBRARY;
    let mut places: Vec<PathBuf> = std::env::var_os("SMRITI_ORT_DLL").map(PathBuf::from).into_iter().collect();
    places.extend(std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.join(name))));
    places.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../third_party/onnxruntime-directml").join(name));
    places.into_iter().find(|p| p.is_file()).with_context(|| format!("{name} was not found; set SMRITI_ORT_DLL"))
}

pub fn engine(profile: Profile, use_gpu: bool) -> Result<Engine> {
    let data = smriti_platform::data_dir()?;
    let library = runtime_library()?;
    let cards = smriti_platform::graphics_cards();
    let gpu = use_gpu && !cards.is_empty() && smriti_inference::gpu_provider_present(&library)?;
    Ok(Engine::start(EngineConfig {
        runtime_library: library,
        models_dir: models_dir(&data),
        profile,
        use_gpu: gpu,
        adapter: cards.first().map(|c| c.name.clone()).unwrap_or_default(),
        self_test_file: data.join("selftest.json"),
        cpu_threads: 0,
    }))
}

pub fn list(profile: Profile) -> Result<()> {
    let dir = models_dir(&smriti_platform::data_dir()?);
    println!("models folder: {}", dir.display());
    let mut missing = 0u64;
    for f in Manifest::bundled().needed(profile) {
        let here = installed(&dir, f);
        missing += if here { 0 } else { f.size };
        println!("{}  {:>7.1} MB  {:<14} {}", if here { "installed" } else { "missing  " }, f.size as f64 / 1e6, f.id, f.local);
    }
    println!("still to download: {:.1} MB", missing as f64 / 1e6);
    Ok(())
}

pub fn download(profile: Profile) -> Result<()> {
    let dir = models_dir(&smriti_platform::data_dir()?);
    for f in Manifest::bundled().needed(profile) {
        if installed(&dir, f) {
            continue;
        }
        println!("{} ({:.1} MB)", f.local, f.size as f64 / 1e6);
        let mut last = Instant::now();
        smriti_inference::download::download(f, &dir, &std::sync::atomic::AtomicBool::new(false), &mut |have| {
            if last.elapsed().as_secs() >= 5 {
                eprintln!("  {:.0} %", have as f64 * 100.0 / f.size as f64);
                last = Instant::now();
            }
        })?;
    }
    println!("all files of the {} profile are installed", profile.name());
    Ok(())
}

/// What the text side makes of single pictures: the lines the reader finds with their
/// certainty, then the caption and the text as an indexing run would store them.
pub fn describe(profile: Profile, use_gpu: bool, files: &[String]) -> Result<()> {
    let engine = engine(profile, use_gpu)?;
    let describer = smriti_pipeline::LocalDescriber::new(&engine, Priority::Search);
    for file in files {
        let path = Path::new(file);
        let kind = smriti_core::FileKind::of(path.extension().and_then(|e| e.to_str()).unwrap_or(""));
        let img = smriti_pipeline::decode::upright(&std::fs::read(path)?, path, kind).map_err(|_| anyhow::anyhow!("{file} could not be opened"))?;
        println!("{file}");
        let t = Instant::now();
        let lines = engine.read_text(Priority::Search, std::sync::Arc::new(img.clone()))?;
        println!("  reader: {} lines in {:.0} ms", lines.len(), t.elapsed().as_secs_f64() * 1e3);
        for l in &lines {
            println!("    {:.2}  {}", l.confidence, l.text);
        }
        let t = Instant::now();
        let d = smriti_core::roles::Describer::describe(&describer, &img).map_err(|e| anyhow::anyhow!("{e}"))?;
        println!("  described in {:.0} ms by {}/{}", t.elapsed().as_secs_f64() * 1e3, d.provenance.engine, d.provenance.model);
        println!("  caption: {}", d.caption);
        println!("  text: {}", d.text.replace('\n', " | "));
        let t = Instant::now();
        let v = engine.embed_caption(Priority::Search, &d.caption)?;
        println!("  caption vector: {} numbers in {:.0} ms", v.len(), t.elapsed().as_secs_f64() * 1e3);
    }
    for m in engine.status() {
        if let Some(device) = m.device {
            println!("{}: {device}{}", m.name, m.note.map(|n| format!(" ({n})")).unwrap_or_default());
        }
    }
    Ok(())
}

/// Load every model, which runs its self-test, and time it on the fixed test input.
/// With `write`, store the processor's answers as the references in `out`.
pub fn self_test(profile: Profile, use_gpu: bool, write: Option<&Path>) -> Result<()> {
    if let Some(out) = write {
        let mut all: std::collections::BTreeMap<String, Vec<f32>> = std::fs::read_to_string(out).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
        let engine = engine(profile, false)?;
        for kind in Kind::ALL {
            let file = Manifest::bundled().file(kind.id(), profile)?;
            let t = Instant::now();
            let answer = engine.reference(kind)?;
            println!("{:<30} {} numbers in {:.1} s", kind.label(), answer.len(), t.elapsed().as_secs_f64());
            all.insert(file.sha256.clone(), answer.iter().map(|x| (x * 1e5).round() / 1e5).collect());
        }
        std::fs::write(out, serde_json::to_string(&all)?)?;
        println!("references written to {}; build again to take them in", out.display());
        return Ok(());
    }
    let engine = engine(profile, use_gpu)?;
    for kind in Kind::ALL {
        let t = Instant::now();
        let loaded = engine.load(kind);
        let load = t.elapsed().as_secs_f64();
        let run = |n: usize| -> Result<f64> {
            let t = Instant::now();
            for _ in 0..n {
                match kind {
                    Kind::SemImage => drop(engine.embed_image(Priority::Search, prep::test_picture(prep::SEM_SIZE))?),
                    Kind::Inst => drop(engine.embed_instance(Priority::Search, prep::test_picture(prep::INST_SIZE))?),
                    Kind::Detector => drop(engine.detect(Priority::Search, prep::test_picture(prep::DETECTOR_SIZE))?),
                    Kind::SemText => drop(engine.embed_text("a dog running on a beach")?),
                    Kind::Describer => drop(engine.describe(Priority::Search, prep::test_picture(768), false)?),
                    Kind::Reader => drop(engine.read_text(Priority::Search, std::sync::Arc::new(image::RgbImage::from_raw(512, 512, prep::test_picture(512)).context("test picture")?))?),
                    Kind::CapText => drop(engine.embed_caption(Priority::Search, "a dog running on a beach")?),
                    Kind::Translator => drop(engine.translate("সৈকতে একটি কুকুর দৌড়াচ্ছে")?),
                }
            }
            Ok(t.elapsed().as_secs_f64() * 1e3 / n as f64)
        };
        let status = engine.status().into_iter().find(|m| m.name == kind.label()).context("status")?;
        match loaded.and_then(|_| run(1)).and_then(|_| run(if kind == Kind::Describer { 3 } else { 10 })) {
            Ok(ms) => println!(
                "{:<30} {:<4} self-test {:<8} load {load:>5.1} s  {ms:>7.1} ms a run{}",
                kind.label(),
                status.device.unwrap_or_default(),
                match status.self_test {
                    Some(true) => "passed",
                    Some(false) => "FAILED",
                    None => "not run",
                },
                status.note.map(|n| format!("  ({n})")).unwrap_or_default()
            ),
            Err(e) => println!("{:<30} FAILED: {e:#}", kind.label()),
        }
    }
    Ok(())
}
