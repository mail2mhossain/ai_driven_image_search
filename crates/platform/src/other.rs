//! Placeholder for macOS (Phase 9): ImageIO for HEIC, Core ML as the GPU provider.
use super::{CodecError, Pixels};
use anyhow::{Context, Result};
use smriti_core::GraphicsCard;
use std::path::{Path, PathBuf};

pub const HEIC_HINT: &str = "";
pub const RUNTIME_LIBRARY: &str = "libonnxruntime.dylib";
pub const GPU_PROVIDER_NAME: &str = "Core ML";
pub const CASE_INSENSITIVE: bool = true;

pub fn data_dir() -> Result<PathBuf> {
    let home = std::env::var_os("HOME").context("HOME is not set")?;
    Ok(PathBuf::from(home).join("Library/Application Support").join(super::APP_ID))
}

pub fn decode_with_system_codec(_path: &Path) -> std::result::Result<Pixels, CodecError> {
    Err(CodecError::Missing("the system codec route is not written for this platform yet".into()))
}

pub fn drive_kind(_path: &Path) -> super::DriveKind {
    super::DriveKind::Unknown
}

pub fn free_bytes(_dir: &Path) -> Option<u64> {
    None
}

pub fn memory_mb() -> u32 {
    0
}

pub fn graphics_cards() -> Vec<GraphicsCard> {
    Vec::new()
}
