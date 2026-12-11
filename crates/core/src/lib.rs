//! Pure domain types and rules. No I/O and no model code.
pub mod fusion;
pub mod keywords;
pub mod events;
pub mod query;
pub mod roles;
pub mod similar;

pub use roles::{Choice, Engines, Role};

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

/// The set of models a folder is indexed with. It fixes the vector sizes, so folders on
/// different profiles cannot be searched together.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum Profile {
    /// SigLIP 2 So400m: the better one, most of all for Bengali. Needs a graphics card.
    Standard,
    /// SigLIP 2 B/16: smaller downloads, usable without a graphics card.
    Light,
}

impl Profile {
    pub fn name(self) -> &'static str {
        match self {
            Profile::Standard => "standard",
            Profile::Light => "light",
        }
    }

    pub fn from_name(name: &str) -> Option<Profile> {
        match name {
            "standard" => Some(Profile::Standard),
            "light" => Some(Profile::Light),
            _ => None,
        }
    }
}

/// An object the detector found. The box is in 0..1 coordinates of the upright picture.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Type)]
pub struct Detection {
    pub class_name: String,
    pub score: f32,
    /// x1, y1, x2, y2.
    pub bbox: [f32; 4],
}

/// At most this many objects are kept per picture.
pub const MAX_OBJECTS: usize = 8;
pub const MIN_DETECTION_SCORE: f32 = 0.4;
/// A box smaller than this share of the picture is dropped.
pub const MIN_OBJECT_AREA: f32 = 0.02;

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let (w, h) = ((a[2].min(b[2]) - a[0].max(b[0])).max(0.0), (a[3].min(b[3]) - a[1].max(b[1])).max(0.0));
    let (inter, area) = (w * h, |r: &[f32; 4]| (r[2] - r[0]) * (r[3] - r[1]));
    if inter <= 0.0 { 0.0 } else { inter / (area(a) + area(b) - inter) }
}

/// Which detections become objects of a picture: confident ones, largest score first, without
/// tiny boxes and without a second box over the same thing, up to `cap`.
pub fn select_objects(mut found: Vec<Detection>, cap: usize) -> Vec<Detection> {
    found.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Detection> = Vec::new();
    for d in found {
        let area = (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]);
        if kept.len() < cap && d.score >= MIN_DETECTION_SCORE && area >= MIN_OBJECT_AREA && kept.iter().all(|k| iou(&k.bbox, &d.bbox) < 0.7) {
            kept.push(d);
        }
    }
    kept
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
    /// Assets with their whole-picture vector: what search by text covers.
    pub embedded: u32,
    /// Assets whose objects are recorded too: what search by image covers.
    pub with_objects: u32,
    /// Assets that can be embedded at all (decoded, not an alias).
    pub to_embed: u32,
    /// Assets with a caption (and their text read): what the words of a caption can find.
    pub described: u32,
    /// Assets that can have a caption.
    pub to_describe: u32,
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
    pub stage: Stage,
    /// Pictures with their whole-picture vector, of those that can have one. The total is 0
    /// until the folder walk has finished, or when the models are not installed.
    pub vectors_done: u32,
    pub vectors_total: u32,
    /// Pictures whose objects are recorded.
    pub objects_done: u32,
    pub objects_total: u32,
    /// Pictures with their caption and text.
    pub text_done: u32,
    pub text_total: u32,
    /// Vectors of the API embedding space being built.
    pub space_done: u32,
    pub space_total: u32,
}

/// What an indexing run is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    /// Finding files, making thumbnails, and (with the models installed) the whole-picture
    /// vector of each new picture.
    Catalogue,
    /// Whole-picture vectors for pictures catalogued earlier without one.
    Vectors,
    /// Objects in each picture, and the vectors that search by image needs.
    Objects,
    /// A caption for each picture and the text seen in it. The slow stage.
    Text,
    /// Sorting pictures into photos, screenshots, documents and graphics, from the vectors
    /// already made.
    Kinds,
    /// Grouping dated pictures into events.
    Events,
    /// Building an embedding space from an API: not part of a scan, started on its own.
    Space,
}

impl Progress {
    pub fn new(folder_id: &str) -> Progress {
        Progress { folder_id: folder_id.to_owned(), state: RunState::Idle, scanning: false, found: 0, done: 0, unchanged: 0, linked: 0, added: 0, errors: 0, message: None, stage: Stage::Catalogue, vectors_done: 0, vectors_total: 0, objects_done: 0, objects_total: 0, text_done: 0, text_total: 0, space_done: 0, space_total: 0 }
    }
}

/// What an embedding space from an API holds, one vector per picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum SpaceKind {
    /// The picture itself; a text query is compared with it directly.
    Pictures,
    /// The picture's caption.
    Captions,
}

impl SpaceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            SpaceKind::Pictures => "pictures",
            SpaceKind::Captions => "captions",
        }
    }

    pub fn parse(text: &str) -> Option<SpaceKind> {
        match text {
            "pictures" => Some(SpaceKind::Pictures),
            "captions" => Some(SpaceKind::Captions),
            _ => None,
        }
    }
}

/// The API embedding space a text search uses for each of its two vector lists.
/// None, the default: the models on this PC.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(default)]
pub struct ActiveSpaces {
    pub pictures: Option<String>,
    pub captions: Option<String>,
}

/// An API embedding space, and how far it is built in one folder.
#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct SpaceStatus {
    pub id: String,
    pub label: String,
    /// The API's name, and the model the vectors come from.
    pub api: String,
    pub model: String,
    pub kind: Option<SpaceKind>,
    pub dim: u32,
    /// The folder has this space, complete or not.
    pub exists: bool,
    /// Pictures with a vector, and pictures that would have one in a complete space.
    pub done: u32,
    pub total: u32,
    /// Why the space cannot be used or built as it is, when it cannot.
    pub stale: Option<String>,
    /// List price of the vectors still to make.
    pub estimate_usd: f64,
    pub key_saved: bool,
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

/// Pictures taken moments apart that look alike, in the order taken.
#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct SimilarSet {
    pub id: u32,
    pub items: Vec<GalleryItem>,
}

/// One page of a folder's sets of similar shots, the newest set first.
#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct SimilarPage {
    /// Sets in the folder, and the pictures in all of them.
    pub total: u32,
    pub pictures: u32,
    pub sets: Vec<SimilarSet>,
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
    /// The PC's memory in megabytes. 0: not known.
    pub memory_mb: u32,
    /// What Auto resolves to on this PC.
    pub auto_uses_gpu: bool,
    pub note: Option<String>,
    /// What to install when HEIC files cannot be decoded on this PC.
    pub heic_hint: String,
}

/// Why a result is in the list: where it stood in one of the lists that were combined.
#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct WhyMatched {
    /// "words" (the query text against pictures), "caption" (the query against what the
    /// captions say), "keywords" (the query's own words in a caption, in the text of a
    /// picture, in a file or place name), "scene" (same kind of picture) or "object" (the
    /// same object or place).
    pub list: String,
    pub rank: u32,
    pub score: f32,
    /// The detected object that matched, when it was not the whole picture.
    pub object: Option<String>,
    /// For "keywords": the passage that matched, the matched words between \u{2} and \u{3}.
    /// For "event": the title of the event.
    pub snippet: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct SearchHit {
    pub folder_id: String,
    pub asset_id: u32,
    pub rel_path: String,
    pub thumb: String,
    pub width: u32,
    pub height: u32,
    pub taken_at: Option<f64>,
    pub place: Option<String>,
    /// Other files holding the same or nearly the same picture.
    pub also: Vec<String>,
    pub score: f32,
    /// The matched object's box, x1 y1 x2 y2 in 0..1, when an object matched.
    pub bbox: Option<Vec<f32>>,
    pub object: Option<String>,
    pub why: Vec<WhyMatched>,
    /// What the describer wrote about the picture, the text read in it, and which model did.
    pub caption: Option<String>,
    pub text: Option<String>,
    pub text_model: Option<String>,
    /// The event the picture belongs to, if any.
    pub event_id: Option<u32>,
}

/// How much of a folder a search could look at.
#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct Coverage {
    pub folder_id: String,
    /// Pictures search by text covers, and how many there will be.
    pub embedded: u32,
    pub total: u32,
    /// Pictures search by image covers fully (objects recorded).
    pub with_objects: u32,
    /// Pictures with a caption.
    pub described: u32,
    /// Why the folder was left out of this search, if it was.
    pub excluded: Option<String>,
}

/// What a search is limited to. Every field is optional; an empty one limits nothing.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(default)]
pub struct Filters {
    /// Taken on or after this day (YYYY-MM-DD).
    pub after: Option<String>,
    /// Taken on or before this day.
    pub before: Option<String>,
    /// A city, region or country, as the index names it.
    pub place: Option<String>,
    /// A camera model.
    pub camera: Option<String>,
    /// Only this kind: photo, screenshot, document or graphic.
    pub kind: Option<String>,
    /// Leave this kind out.
    pub not_kind: Option<String>,
    /// Only the pictures of one event: "<folder id>:<event id>".
    pub event: Option<String>,
}

/// A group of pictures taken together: a party, a day out, a trip.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Type)]
pub struct EventInfo {
    pub folder_id: String,
    pub event_id: u32,
    /// Its dates and, when known, its place.
    pub title: String,
    pub place: Option<String>,
    /// How many pictures, and what their captions and objects mostly are.
    pub summary: String,
    pub count: u32,
    pub start: f64,
    pub end: f64,
    /// The thumbnail of one of its pictures.
    pub cover: String,
}

impl EventInfo {
    /// The value of `Filters::event` that limits a search to this event.
    pub fn key(&self) -> String {
        format!("{}:{}", self.folder_id, self.event_id)
    }
}

impl Filters {
    pub fn is_empty(&self) -> bool {
        *self == Filters::default()
    }
}

/// A filter a search ran with, for the chip the user can remove.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct AppliedFilter {
    /// "date", "place", "camera" or "kind".
    pub field: String,
    pub label: String,
    /// Read out of the typed query (true) or chosen in the filter bar (false).
    pub from_query: bool,
}

/// One value a filter can take, with how many pictures have it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct FacetValue {
    pub value: String,
    pub label: String,
    pub count: u32,
}

/// What the searched folders offer to filter by.
#[derive(Clone, Debug, Default, Serialize, Deserialize, Type)]
pub struct Facets {
    pub years: Vec<FacetValue>,
    pub places: Vec<FacetValue>,
    pub cameras: Vec<FacetValue>,
    pub kinds: Vec<FacetValue>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, Type)]
pub struct SearchResponse {
    pub hits: Vec<SearchHit>,
    pub coverage: Vec<Coverage>,
    pub took_ms: f64,
    /// What was searched for once the filters were taken out of the query.
    pub visual_query: String,
    pub filters: Vec<AppliedFilter>,
    /// Something the user should know about how the query was read.
    pub note: Option<String>,
    /// The English the query was also searched as, when it was not typed in English.
    pub english: Option<String>,
    /// The separate things the query was split into, when it was.
    pub parts: Vec<String>,
    /// Events whose summary has every word of the query.
    pub events: Vec<EventInfo>,
    /// The API embedding spaces that answered, by name. Empty: the models on this PC did.
    pub answered_by: Vec<String>,
}

/// The top results put in a new order by a model that looked at them.
#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct Reordered {
    /// Positions in the list that was given, best first.
    pub order: Vec<u32>,
    /// The model that looked.
    pub model: String,
    pub seconds: f64,
    /// Why the order is unchanged, when the model could not be asked.
    pub note: Option<String>,
}

/// Where the query picture of a search by image comes from.
#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct ImageQuery {
    /// A picture file anywhere on the PC.
    pub path: Option<String>,
    /// Or an indexed picture: its folder and asset.
    pub folder_id: Option<String>,
    pub asset_id: Option<u32>,
    /// Only this part of the picture is the query: x1 y1 x2 y2 in 0..1.
    pub region: Option<Vec<f32>>,
    /// 0 = the same object or place, 1 = the same kind of scene.
    pub scene_weight: f32,
}

/// A model file as Settings lists it.
#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct ModelFileStatus {
    pub label: String,
    pub bytes: f64,
    pub installed: bool,
}

/// Where the indexes are kept.
#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct IndexesFolder {
    pub path: String,
    /// True when a folder was chosen; false for the app's own.
    pub chosen: bool,
    pub default_path: String,
    /// The size of every index together.
    pub bytes: f64,
}

/// What moving the indexes to a folder would mean, worked out before anything is moved.
#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct IndexesMove {
    /// The folder the indexes would be in.
    pub target: String,
    /// "fixed", "removable", "network" or "unknown".
    pub drive: String,
    pub same_drive: bool,
    pub needed_bytes: f64,
    /// Free space on the target's drive, when it can be read.
    pub free_bytes: Option<f64>,
    /// Why the move is refused. None: it can go ahead.
    pub problem: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct DownloadProgress {
    pub state: RunState,
    /// The file being fetched.
    pub file: String,
    /// Bytes on disk of all the profile's files, and their total.
    pub done_bytes: f64,
    pub total_bytes: f64,
    pub message: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct ModelsStatus {
    pub profile: Profile,
    /// What this PC's graphics card suggests.
    pub proposed: Profile,
    pub files: Vec<ModelFileStatus>,
    pub missing_bytes: f64,
    /// The files search by text needs are installed.
    pub text_ready: bool,
    /// The files search by image needs are installed.
    pub image_ready: bool,
    pub models: Vec<EngineModel>,
    pub download: Option<DownloadProgress>,
}

/// The query picture of a search by image, as the window shows it.
#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct QueryPicture {
    pub name: String,
    /// A small copy the window can show whatever the file's format.
    pub preview: String,
    pub width: u32,
    pub height: u32,
    /// Objects found in it; one of them can be made the query.
    pub objects: Vec<Detection>,
}

/// One model as Settings shows it.
#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct EngineModel {
    pub name: String,
    /// "not downloaded", "not loaded", "loading", "ready" or "failed".
    pub state: String,
    /// "gpu" or "cpu", once loaded.
    pub device: Option<String>,
    /// The self-test on this PC: passed, or not run because there is no reference.
    pub self_test: Option<bool>,
    pub note: Option<String>,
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
    /// The model profile. Absent: the one proposed for this PC.
    pub profile: Option<Profile>,
    /// Objects kept per picture when a folder is indexed.
    pub max_objects: u32,
    /// The engine for each role. Every default runs on this PC.
    pub engines: Engines,
    /// A paid run whose estimate is above this many US dollars asks first.
    pub spending_limit_usd: f64,
    /// Processor threads a model may use. 0: all of them.
    pub cpu_threads: u32,
    /// Query text may be sent to the API chosen for query understanding.
    pub send_query_text: bool,
    /// Keep a picture's coordinates in the index. Off: only the place name is kept.
    pub store_gps: bool,
    /// Write a caption for each picture and read the text in it when a folder is indexed.
    pub describe: bool,
    /// The API embedding spaces search uses. Default: none.
    pub spaces: ActiveSpaces,
    /// Scan a folder again by itself when pictures in it are added, changed, moved or deleted.
    pub watch_folders: bool,
    /// The folder the model files are kept in and downloaded to. None: the `models` folder
    /// in the app's own data folder.
    pub models_folder: Option<String>,
    /// The folder every index is kept in. None: the `indexes` folder in the app's own data
    /// folder. Changed only by moving the indexes, never by saving the settings.
    pub indexes_folder: Option<String>,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings { graphics_use: GraphicsUse::Auto, selected_folder: None, window: None, profile: None, max_objects: MAX_OBJECTS as u32, engines: Engines::default(), spending_limit_usd: 5.0, cpu_threads: 0, send_query_text: false, store_gps: true, describe: true, spaces: ActiveSpaces::default(), watch_folders: true, models_folder: None, indexes_folder: None }
    }
}

impl Settings {
    /// Bring every number back into range, as after a hand-edited or older file.
    /// Engine choices are checked against the registry by the `providers` crate.
    pub fn in_range(mut self, processor_threads: u32) -> Settings {
        self.max_objects = self.max_objects.clamp(1, 16);
        self.spending_limit_usd = if self.spending_limit_usd.is_finite() { self.spending_limit_usd.clamp(0.0, 10_000.0) } else { 5.0 };
        if self.cpu_threads > processor_threads {
            self.cpu_threads = 0;
        }
        self
    }
}

/// What an API was used for on one day.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Type)]
pub struct UsageRow {
    /// Local date, YYYY-MM-DD.
    pub day: String,
    pub engine: String,
    pub model: String,
    pub requests: u32,
    pub input_tokens: f64,
    pub output_tokens: f64,
    /// Estimated from list prices.
    pub cost_usd: f64,
}

/// One entry of a role's picker in Settings.
#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct EngineOption {
    pub choice: Choice,
    pub label: String,
    /// Runs on this PC.
    pub local: bool,
    /// An API with a key saved, or a local engine this build has.
    pub ready: bool,
    pub note: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct RoleOptions {
    /// Absent for the roles that always run on this PC.
    pub role: Option<Role>,
    pub label: String,
    pub detail: String,
    pub options: Vec<EngineOption>,
}

/// An API as the key section of Settings shows it.
#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct ApiStatus {
    pub engine: String,
    pub name: String,
    pub has_key: bool,
    /// How long the provider keeps what is sent, shown beside the key field.
    pub retention: String,
    /// The model the Test button asks.
    pub test_model: String,
}

/// The reply to the Test button: the shipped sample picture, described by the API.
#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct KeyTest {
    pub model: String,
    pub caption: String,
    pub text: String,
    pub seconds: f64,
    pub usage: roles::Usage,
}

/// How a folder's pictures would be described on the next scan, for the Folders screen.
#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct DescribePlan {
    /// Describing is switched on in Settings.
    pub enabled: bool,
    /// The engine and model, as Settings shows them.
    pub engine: String,
    /// It runs on this PC: nothing is sent and nothing is paid.
    pub local: bool,
    /// The model files are installed, or the API has a key.
    pub ready: bool,
    /// Pictures still without a caption.
    pub pending: u32,
    /// For an API: sending this folder's pictures has been confirmed.
    pub confirmed: bool,
    /// For an API: what describing the pending pictures would cost, from list prices.
    pub estimate_usd: f64,
    pub limit_usd: f64,
    /// Who keeps what is sent and for how long, in the provider's words.
    pub retention: String,
}

/// What a paid run would cost, before it starts.
#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct SpendCheck {
    pub items: u32,
    pub estimate_usd: f64,
    pub limit_usd: f64,
    /// The estimate is over the limit: ask before starting.
    pub ask_first: bool,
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
    fn object_selection() {
        let d = |score: f32, b: [f32; 4]| Detection { class_name: "x".into(), score, bbox: b };
        let kept = select_objects(vec![d(0.5, [0.0, 0.0, 0.5, 0.5]), d(0.9, [0.02, 0.0, 0.5, 0.5]), d(0.8, [0.5, 0.5, 0.6, 0.6]), d(0.3, [0.5, 0.0, 1.0, 0.5]), d(0.6, [0.5, 0.5, 1.0, 1.0])], 8);
        // The 0.5 box overlaps the 0.9 one, the 0.8 box is tiny, the 0.3 one is unsure.
        assert_eq!(kept.iter().map(|k| k.score).collect::<Vec<_>>(), [0.9, 0.6]);
        assert_eq!(select_objects(vec![d(0.9, [0.0, 0.0, 0.5, 0.5]), d(0.6, [0.5, 0.5, 1.0, 1.0])], 1).len(), 1);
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
