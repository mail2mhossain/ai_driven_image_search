//! ONNX Runtime sessions. In Phase 1 this holds only the start-up check: the runtime loads
//! and carries its GPU provider. Whether a session then runs correctly on the card is the
//! per-model self-test of Phase 2.
use anyhow::Result;
use ort::ep::ExecutionProvider;
use std::path::Path;

/// Load the runtime library at `library` and ask whether its GPU provider is present.
/// The runtime is loaded once per process; later calls return the first answer.
pub fn gpu_provider_present(library: &Path) -> Result<bool> {
    static ANSWER: std::sync::OnceLock<std::result::Result<bool, String>> = std::sync::OnceLock::new();
    ANSWER
        .get_or_init(|| {
            let env = ort::init_from(library.to_string_lossy().as_ref())
                .map_err(|e| format!("load {}: {e}", library.display()))?
                .with_name("smriti")
                .build()
                .map_err(|e| e.to_string())?;
            // The environment lives as long as the process.
            std::mem::forget(env);
            #[cfg(windows)]
            let present = ort::ep::DirectML::is_available();
            #[cfg(not(windows))]
            let present = ort::ep::CPU::is_available();
            present.map_err(|e| e.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)
}
