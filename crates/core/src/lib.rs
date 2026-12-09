//! Pure domain types and rules. No I/O and no model code.
use serde::{Deserialize, Serialize};
use specta::Type;

/// A new asset whose perceptual hash is within this Hamming distance of an indexed one is
/// recorded as its alias.
pub const NEAR_DUPLICATE_DISTANCE: u32 = 3;
/// Long edge of a stored thumbnail, in pixels.
pub const THUMB_EDGE: u32 = 512;
pub const THUMB_QUALITY: u8 = 85;
/// Bumped when the decode or thumbnail stage changes what it writes.
pub const PIPELINE_VERSION: &str = "1";

/// What the scanner does with a file, decided from its extension alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileKind {
    Jpeg,
    Png,
    Bmp,
    Webp,
    Heic,
    /// Camera RAW: counted, not decoded.
    Raw,
    /// Video: counted, not decoded.
    Video,
    Other,
}

impl FileKind {
    pub fn of(extension: &str) -> FileKind {
        match extension.to_ascii_lowercase().as_str() {
            "jpg" | "jpeg" | "jpe" | "jfif" => FileKind::Jpeg,
            "png" => FileKind::Png,
            "bmp" => FileKind::Bmp,
            "webp" => FileKind::Webp,
            "heic" | "heif" | "hif" => FileKind::Heic,
            "cr2" | "cr3" | "nef" | "arw" | "dng" | "orf" | "rw2" | "raf" | "pef" | "srw" => FileKind::Raw,
            "mp4" | "mov" | "avi" | "mkv" | "m4v" | "3gp" | "wmv" | "webm" | "mts" => FileKind::Video,
            _ => FileKind::Other,
        }
    }

    pub fn is_image(self) -> bool {
        matches!(self, FileKind::Jpeg | FileKind::Png | FileKind::Bmp | FileKind::Webp | FileKind::Heic)
    }
}

pub fn hamming(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Two images are near-duplicates when their perceptual hashes are close and their shapes
/// agree. The hash is taken from a square reduction, so without the shape test a stretched or
/// re-cropped picture would pass as the same one.
pub fn near_duplicate(a: (u64, f32), b: (u64, f32)) -> bool {
    hamming(a.0, b.0) <= NEAR_DUPLICATE_DISTANCE && (a.1 - b.1).abs() <= 0.02 * a.1.max(b.1)
}

/// How folder `a` lies relative to folder `b`. Both are compared as given, component by
/// component; the caller passes paths already made absolute and case-folded for the platform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Overlap {
    Same,
    /// `a` is inside `b`.
    Inside,
    /// `a` contains `b`.
    Contains,
    Separate,
}

pub fn overlap(a: &str, b: &str) -> Overlap {
    let parts = |p: &str| p.split(['/', '\\']).filter(|c| !c.is_empty()).map(str::to_owned).collect::<Vec<_>>();
    let (a, b) = (parts(a), parts(b));
    let common = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    match (common == a.len(), common == b.len()) {
        (true, true) => Overlap::Same,
        (false, true) => Overlap::Inside,
        (true, false) => Overlap::Contains,
        (false, false) => Overlap::Separate,
    }
}

/// Rotation and mirroring that turns stored pixels upright, from the EXIF orientation value.
/// Returns (quarter turns clockwise, mirror horizontally first).
pub fn orientation_steps(exif_orientation: u32) -> (u8, bool) {
    match exif_orientation {
        2 => (0, true),
        3 => (2, false),
        4 => (2, true),
        5 => (1, true),
        6 => (1, false),
        7 => (3, true),
        8 => (3, false),
        _ => (0, false),
    }
}

// ---- Types that cross to the UI -----------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct Folder {
    pub id: String,
    pub path: String,
    pub display_name: String,
    /// Unix seconds.
    pub added_at: f64,
    pub last_indexed_at: Option<f64>,
    /// The folder's path does not exist right now (drive unplugged, folder moved).
    pub missing: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, Type)]
pub struct FolderStats {
    /// Image files present on disk at the last scan.
    pub files: u32,
    /// Distinct images (byte-identical copies share one).
    pub assets: u32,
    /// Assets recorded as a near-duplicate of another.
    pub aliases: u32,
    pub errors: u32,
    /// Files the scanner counted and did not decode, by type: "raw", "video", "heic".
    pub skipped: Vec<SkippedCount>,
    /// Bytes of the index directory.
    pub index_bytes: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct SkippedCount {
    pub kind: String,
    pub count: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct FileError {
    pub rel_path: String,
    pub message: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum RunState {
    Idle,
    Running,
    Paused,
    Cancelled,
    Done,
    Failed,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct Progress {
    pub folder_id: String,
    pub state: RunState,
    /// The folder walk is still finding files, so `found` is not final.
    pub scanning: bool,
    /// Image files found so far.
    pub found: u32,
    /// Files dealt with so far: `unchanged + linked + added + errors`.
    pub done: u32,
    /// Same path, size and time as last run: not read.
    pub unchanged: u32,
    /// Known content at a new path (a renamed, moved or copied file): no decode.
    pub linked: u32,
    /// New content: decoded and given a thumbnail.
    pub added: u32,
    pub errors: u32,
    pub message: Option<String>,
}

impl Progress {
    pub fn new(folder_id: &str) -> Progress {
        Progress { folder_id: folder_id.to_owned(), state: RunState::Idle, scanning: false, found: 0, done: 0, unchanged: 0, linked: 0, added: 0, errors: 0, message: None }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct GalleryItem {
    pub asset_id: u32,
    /// Path of one file with this content, relative to the folder.
    pub rel_path: String,
    /// Absolute path of the thumbnail file.
    pub thumb: String,
    pub width: u32,
    pub height: u32,
    /// Unix seconds, from EXIF; absent when the file has no date.
    pub taken_at: Option<f64>,
    pub place: Option<String>,
    /// How many files in the folder have this content.
    pub copies: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct GalleryPage {
    pub total: u32,
    pub offset: u32,
    pub items: Vec<GalleryItem>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct GraphicsCard {
    pub name: String,
    pub dedicated_mb: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct HardwareInfo {
    /// Hardware cards found, largest memory first. Software renderers are left out.
    pub cards: Vec<GraphicsCard>,
    /// The GPU provider of the bundled runtime registered. None: the runtime was not found.
    pub gpu_provider: Option<bool>,
    pub gpu_provider_name: String,
    pub cpu_threads: u32,
    /// What Auto resolves to on this PC.
    pub auto_uses_gpu: bool,
    pub note: Option<String>,
    /// What to install when HEIC files cannot be decoded on this PC.
    pub heic_hint: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum GraphicsUse {
    Auto,
    Off,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
#[serde(default)]
pub struct Settings {
    pub graphics_use: GraphicsUse,
    /// The folder the gallery shows.
    pub selected_folder: Option<String>,
    pub window: Option<WindowState>,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings { graphics_use: GraphicsUse::Auto, selected_folder: None, window: None }
    }
}

/// The main window as the user left it. Absent on first launch: the window opens maximized.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, Type)]
pub struct WindowState {
    pub maximized: bool,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_cases() {
        assert_eq!(overlap("d:/photos", "d:/photos"), Overlap::Same);
        assert_eq!(overlap("d:/photos/2024", "d:/photos"), Overlap::Inside);
        assert_eq!(overlap("d:/photos", "d:/photos/2024/"), Overlap::Contains);
        assert_eq!(overlap("d:/photos2", "d:/photos"), Overlap::Separate);
        assert_eq!(overlap("d:\\ছবি\\ঢাকা", "d:/ছবি"), Overlap::Inside);
    }

    #[test]
    fn kinds() {
        assert_eq!(FileKind::of("JPG"), FileKind::Jpeg);
        assert_eq!(FileKind::of("HEIC"), FileKind::Heic);
        assert!(!FileKind::of("cr2").is_image());
        assert_eq!(FileKind::of("txt"), FileKind::Other);
    }

    #[test]
    fn hamming_distance() {
        assert_eq!(hamming(0b1011, 0b0010), 2);
        assert!(near_duplicate((0b1011, 1.5), (0b0010, 1.51)));
        assert!(!near_duplicate((0b1011, 1.333), (0b1011, 1.778)));
    }
}
