//! Everything that differs between Windows and macOS: where data lives, the system image
//! codecs, and the graphics card list. No Windows-only API is used outside this crate.
//! Credential storage joins it in Phase 3, with the API keys.
use anyhow::Result;
use smriti_core::GraphicsCard;
use std::path::{Path, PathBuf};

#[cfg(windows)]
mod windows;
#[cfg(windows)]
use windows as imp;

#[cfg(not(windows))]
mod other;
#[cfg(not(windows))]
use other as imp;

/// The reverse-DNS name the data directory and the Tauri bundle share.
pub const APP_ID: &str = "com.korpustech.smriti";

/// Where `app.db`, `settings.json` and the indexes live. `SMRITI_DATA_DIR` overrides it, for
/// tests and for the command-line tool.
pub fn data_dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("SMRITI_DATA_DIR") {
        return Ok(PathBuf::from(dir));
    }
    imp::data_dir()
}

/// A decoded image: 8-bit RGB, row by row.
pub struct Pixels {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

/// Why the system codec gave no pixels.
#[derive(Debug)]
pub enum CodecError {
    /// The operating system has no decoder for this format: the user can install one.
    Missing(String),
    /// The decoder exists and this file failed.
    Failed(String),
}

/// Decode with the operating system's codecs (HEIC). The first image of a multi-image file is
/// returned, already upright: the caller must not apply EXIF orientation again.
pub fn decode_with_system_codec(path: &Path) -> std::result::Result<Pixels, CodecError> {
    imp::decode_with_system_codec(path)
}

/// What the user installs when HEIC files cannot be decoded.
pub fn heic_codec_hint() -> &'static str {
    imp::HEIC_HINT
}

/// Hardware graphics cards, largest dedicated memory first.
pub fn graphics_cards() -> Vec<GraphicsCard> {
    imp::graphics_cards()
}

/// What kind of drive a path is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriveKind {
    Fixed,
    Removable,
    Network,
    Unknown,
}

/// The kind of drive `path` is on. The path need not exist.
pub fn drive_kind(path: &Path) -> DriveKind {
    imp::drive_kind(path)
}

/// Free space, in bytes, on the drive of an existing directory.
pub fn free_bytes(dir: &Path) -> Option<u64> {
    imp::free_bytes(dir)
}

/// The PC's memory in megabytes. 0: not known.
pub fn memory_mb() -> u32 {
    imp::memory_mb()
}

/// File name of the ONNX Runtime library and of the GPU provider it carries on this platform.
pub const RUNTIME_LIBRARY: &str = imp::RUNTIME_LIBRARY;
pub const GPU_PROVIDER_NAME: &str = imp::GPU_PROVIDER_NAME;

/// A path as a key for comparing folders: absolute, forward slashes, and case-folded where
/// the file system ignores case.
pub fn path_key(path: &Path) -> String {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let s = abs.to_string_lossy().replace('\\', "/");
    let s = s.trim_end_matches('/').to_owned();
    if imp::CASE_INSENSITIVE { s.to_lowercase() } else { s }
}
