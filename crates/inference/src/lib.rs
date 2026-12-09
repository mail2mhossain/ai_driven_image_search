//! ONNX Runtime, the model files and the threads that run them.
//!
//! `Engine` is what the rest of the app talks to. It owns two threads: one for the models
//! that work on pictures (they share the graphics card) and one for the text tower, so a
//! search never waits for a model to be loaded on the other side.
pub mod download;
mod engine;
pub mod manifest;
mod models;
pub mod prep;
mod text_models;

pub use engine::{Engine, EngineConfig, Kind, Priority};
pub use text_models::TextLine;

use anyhow::Result;
use ort::ep::ExecutionProvider;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Device {
    Gpu,
    Cpu,
}

impl Device {
    pub fn name(self) -> &'static str {
        match self {
            Device::Gpu => "gpu",
            Device::Cpu => "cpu",
        }
    }
}

pub struct Runtime {
    pub(crate) env: ort::environment::Environment,
    /// The runtime carries its GPU provider (DirectML on Windows).
    pub gpu_provider: bool,
}

/// Load the runtime library at `library`. It is loaded once per process; later calls return
/// the first answer, whatever path they give.
pub fn runtime(library: &Path) -> Result<&'static Runtime> {
    static RUNTIME: std::sync::OnceLock<std::result::Result<Runtime, String>> = std::sync::OnceLock::new();
    RUNTIME
        .get_or_init(|| {
            let env = ort::init_from(library.to_string_lossy().as_ref())
                .map_err(|e| format!("load {}: {e}", library.display()))?
                .with_name("smriti")
                .build()
                .map_err(|e| e.to_string())?;
            #[cfg(windows)]
            let present = ort::ep::DirectML::is_available();
            #[cfg(not(windows))]
            let present = ort::ep::CPU::is_available();
            Ok(Runtime { env, gpu_provider: present.map_err(|e| e.to_string())? })
        })
        .as_ref()
        .map_err(|e| anyhow::anyhow!("{e}"))
}

/// Whether the runtime at `library` carries its GPU provider.
pub fn gpu_provider_present(library: &Path) -> Result<bool> {
    Ok(runtime(library)?.gpu_provider)
}

pub fn normalise(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        v.iter_mut().for_each(|x| *x /= norm);
    }
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let (na, nb) = (a.iter().map(|x| x * x).sum::<f32>().sqrt(), b.iter().map(|x| x * x).sum::<f32>().sqrt());
    if a.len() != b.len() || na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na * nb) }
}

/// The text recipe SigLIP 2 needs: lower case and no closing punctuation. Phase 0 saw a final
/// full stop alone move the right picture from first place to sixth.
pub fn normalise_query(text: &str) -> String {
    text.trim().trim_end_matches(['.', '?', '!', '।', ',', ';', ':']).trim().to_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_text() {
        assert_eq!(normalise_query("  A Woman on a Rooftop. "), "a woman on a rooftop");
        assert_eq!(normalise_query("ছাদে বসে থাকা একজন নারী।"), "ছাদে বসে থাকা একজন নারী");
        assert!(cosine(&[1.0, 0.0], &[1.0, 0.0]) > 0.999 && cosine(&[1.0, 0.0], &[1.0]) == 0.0);
    }
}
