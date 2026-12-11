//! `index.db`: everything known about one folder's images.
use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, params};
use smriti_core::{FileError, Filters, FolderStats, GalleryItem, GalleryPage, SkippedCount};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Schema of ARCHITECTURE.md section 4. `assets.event_id` is added by the migration that
/// creates the events table (Phase 5).
const MIGRATIONS: &[&str] = &["
-- content, keyed by hash: one row per distinct image, however many copies exist on disk
CREATE TABLE assets (
  id INTEGER PRIMARY KEY,
  file_hash TEXT UNIQUE NOT NULL,          -- BLAKE3
  phash INTEGER,                           -- 64-bit perceptual hash
  width INTEGER, height INTEGER, orientation INTEGER,
  taken_at INTEGER, camera_make TEXT, camera_model TEXT,          -- EXIF
  gps_lat REAL, gps_lon REAL, gps_alt REAL,
  place_city TEXT, place_region TEXT, place_country TEXT,         -- offline reverse geocoding
  canonical_asset_id INTEGER REFERENCES assets(id),   -- set = near-duplicate alias, not embedded
  caption TEXT, ocr_text TEXT, classes TEXT,          -- classes = distinct detector labels
  tags TEXT,                                          -- from an API describer, if any
  kind TEXT, kind_margin REAL,                        -- photo | screenshot | document | graphic
  cap_vec BLOB,                                       -- caption embedding, float32
  text_model TEXT,                                    -- which model wrote caption / ocr
  visual_status TEXT NOT NULL DEFAULT 'pending',      -- pending | done | alias | error
  text_status   TEXT NOT NULL DEFAULT 'pending',
  pipeline_version TEXT, error TEXT, indexed_at INTEGER
);
CREATE INDEX assets_taken ON assets(taken_at);
CREATE INDEX assets_place ON assets(place_country, place_region, place_city);

-- locations on disk: moving or copying a file never re-embeds
CREATE TABLE files (
  id INTEGER PRIMARY KEY,
  rel_path TEXT UNIQUE NOT NULL, size INTEGER, mtime INTEGER,   -- relative to the folder
  asset_id INTEGER REFERENCES assets(id), missing INTEGER DEFAULT 0
);
CREATE INDEX files_asset ON files(asset_id);

-- visual units: the whole image (obj_idx = -1) and each detected object
CREATE TABLE items (
  id INTEGER PRIMARY KEY, asset_id INTEGER REFERENCES assets(id) ON DELETE CASCADE,
  obj_idx INTEGER NOT NULL,                -- -1 = whole_image
  class_name TEXT NOT NULL,                -- 'whole_image' or detector class
  det_conf REAL,
  x1 REAL, y1 REAL, x2 REAL, y2 REAL,      -- bbox, relative 0..1
  sem_vec BLOB,                            -- SigLIP 2, float32, L2-normalised
  inst_vec BLOB,                           -- DINOv2, float32, L2-normalised
  UNIQUE(asset_id, obj_idx)
);

CREATE VIRTUAL TABLE assets_fts USING fts5(caption, ocr_text, classes, tags, file_name, place,
    tokenize=\"unicode61 categories 'L* N* Co Mn Mc'\");

CREATE TABLE spaces (name TEXT PRIMARY KEY, model TEXT, dim INTEGER, preprocessing TEXT);
-- vectors of optional API embedding spaces; the local spaces use the columns above
CREATE TABLE extra_vecs (
  space TEXT NOT NULL REFERENCES spaces(name),
  owner_id INTEGER NOT NULL,               -- items.id for a joint space, assets.id for a caption space
  vec BLOB NOT NULL, PRIMARY KEY (space, owner_id)
);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);   -- active profile, scan counts
", "
-- Phase 2. Vectors are stored as 16-bit floats: the encoders are 16-bit models, search uses
-- 16-bit vectors (Phase 0: same top result as 32-bit in 21 of 21 queries), and the index is
-- half the size. visual_status covers the whole-picture vector, object_status the objects.
ALTER TABLE assets ADD COLUMN object_status TEXT NOT NULL DEFAULT 'pending';   -- pending | done | error
-- Counting the vectors of a space reads these small indexes, not the rows with the vectors.
CREATE INDEX items_sem ON items(id) WHERE sem_vec IS NOT NULL;
CREATE INDEX items_inst ON items(id) WHERE inst_vec IS NOT NULL;
", "
-- A result lists the other files holding nearly the same picture: found by this index.
CREATE INDEX assets_canonical ON assets(canonical_asset_id) WHERE canonical_asset_id IS NOT NULL;
", "
-- Phase 5. An event's id is the asset id of its first picture, so regrouping after a few
-- new pictures leaves the ids of the other events as they were.
CREATE TABLE events (
  id INTEGER PRIMARY KEY,
  start_at INTEGER NOT NULL, end_at INTEGER NOT NULL, count INTEGER NOT NULL,
  title TEXT NOT NULL, place TEXT, summary TEXT NOT NULL,
  summary_model TEXT,                      -- NULL: made without a language model
  cover_asset INTEGER
);
ALTER TABLE assets ADD COLUMN event_id INTEGER;
CREATE INDEX assets_event ON assets(event_id) WHERE event_id IS NOT NULL;
CREATE VIRTUAL TABLE events_fts USING fts5(title, summary, place,
    tokenize=\"unicode61 categories 'L* N* Co Mn Mc'\");
", "
-- Phase 6. An API embedding space holds one vector per picture in extra_vecs: of the picture
-- itself ('pictures') or of its caption ('captions'). owner_id is the asset id for both.
-- kind is NULL for the spaces of the models on this PC.
ALTER TABLE spaces ADD COLUMN kind TEXT;
", "
-- Similar shots: pictures taken moments apart that look alike. A set is named by the asset id
-- of its first picture, as an event is.
ALTER TABLE assets ADD COLUMN similar_id INTEGER;
CREATE INDEX assets_similar ON assets(similar_id) WHERE similar_id IS NOT NULL;
"];

/// Held by the one process that writes an index. A second writer is refused.
pub struct WriterLock {
    _file: std::fs::File,
}

impl WriterLock {
    pub fn acquire(index_dir: &Path) -> Result<WriterLock> {
        std::fs::create_dir_all(index_dir)?;
        let file = std::fs::OpenOptions::new().create(true).write(true).truncate(false).open(index_dir.join("writer.lock"))?;
        file.try_lock().map_err(|_| anyhow::anyhow!("this folder is already being indexed, here or in another window"))?;
        Ok(WriterLock { _file: file })
    }
}

/// What the last scan recorded for a path.
pub struct KnownFile {
    pub size: i64,
    pub mtime: i64,
    pub asset_id: Option<i64>,
    pub missing: bool,
}

/// A decoded (or failed) image about to be recorded.
#[derive(Default)]
pub struct NewAsset {
    pub file_hash: String,
    pub phash: Option<u64>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub orientation: Option<u32>,
    pub taken_at: Option<i64>,
    pub camera_make: Option<String>,
    pub camera_model: Option<String>,
    pub gps: Option<(f64, f64, Option<f64>)>,
    /// City, region, country.
    pub place: Option<(String, String, String)>,
    /// Every name of the place, in each language the table has, for the keyword index.
    pub place_search: Option<String>,
    pub canonical_asset_id: Option<i64>,
    pub error: Option<String>,
    /// The whole picture's SigLIP 2 vector, when the model ran during the decode.
    pub sem_vec: Option<Vec<f32>>,
}

/// An item that lacks its vector in one space, with one place its picture can be read from.
pub struct MissingItem {
    pub item_id: i64,
    pub asset_id: i64,
    /// -1: the whole picture.
    pub obj_idx: i32,
    pub bbox: Option<[f32; 4]>,
    pub rel_path: String,
}

/// An asset waiting for a model, with one place it can be read from.
pub struct Pending {
    pub asset_id: i64,
    pub rel_path: String,
}

/// What a describer wrote about one picture.
pub struct TextRecord<'a> {
    pub caption: &'a str,
    /// Text read in the picture; empty when there is none.
    pub ocr_text: &'a str,
    /// Engine and model, as "local/florence-2-base".
    pub text_model: &'a str,
    /// More words for the keyword index only, beside the text as read.
    pub search_extra: &'a str,
}

/// A picture's caption and text as stored.
#[derive(Clone, Debug, Default)]
pub struct AssetText {
    pub caption: Option<String>,
    pub ocr_text: Option<String>,
    pub text_model: Option<String>,
}

/// A keyword hit: the asset, how well it matched (higher is better) and the passage.
pub struct KeywordHit {
    pub asset_id: i64,
    pub score: f32,
    pub snippet: String,
}

/// A detected object about to be recorded.
pub struct NewObject {
    pub class_name: String,
    pub score: f32,
    pub bbox: [f32; 4],
    pub sem_vec: Vec<f32>,
    pub inst_vec: Vec<f32>,
}

/// A visual unit as search shows it.
#[derive(Clone, Debug)]
pub struct ItemInfo {
    pub asset_id: i64,
    /// -1 for the whole picture.
    pub obj_idx: i64,
    pub class_name: String,
    pub bbox: Option<[f32; 4]>,
}

/// What a result tile needs about an asset.
#[derive(Clone, Debug)]
pub struct AssetInfo {
    pub rel_path: String,
    pub thumb: String,
    pub width: u32,
    pub height: u32,
    pub taken_at: Option<i64>,
    pub place: Option<String>,
    /// Other files with the same or nearly the same picture.
    pub also: Vec<String>,
    pub event_id: Option<i64>,
}

/// An event about to be recorded.
pub struct NewEvent {
    /// Its pictures in the order they were taken; the first one's id is the event's.
    pub assets: Vec<i64>,
    pub start_at: i64,
    pub end_at: i64,
    pub title: String,
    pub place: Option<String>,
    pub summary: String,
    /// Every name of the place, for the keyword index.
    pub place_names: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EventRow {
    pub id: i64,
    pub start_at: i64,
    pub end_at: i64,
    pub count: u32,
    pub title: String,
    pub place: Option<String>,
    pub summary: String,
    /// Path of the cover picture's thumbnail.
    pub cover: String,
}

/// One place of a folder: its three names, the line of names the keyword index holds for
/// it (the Bengali names are in there), and how many pictures were taken there.
#[derive(Clone, Debug, PartialEq)]
pub struct PlaceRow {
    pub city: String,
    pub region: String,
    pub country: String,
    pub names: String,
    pub count: u32,
}

/// What a folder's pictures can be filtered by, each value with its number of pictures.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FolderFacets {
    pub years: Vec<(i32, u32)>,
    pub places: Vec<PlaceRow>,
    pub cameras: Vec<(String, u32)>,
    pub kinds: Vec<(String, u32)>,
}

const EVENT_COLUMNS: &str = "SELECT e.id, e.start_at, e.end_at, e.count, e.title, e.place, e.summary, (SELECT file_hash FROM assets WHERE id = e.cover_asset) FROM events e";

/// Pictures a search may return: their file is still there.
const PRESENT: &str = "a.id IN (SELECT asset_id FROM files WHERE missing = 0)";

/// The spaces of the models on this PC, kept in columns of `items` and `assets`.
fn local_space(name: &str) -> bool {
    matches!(name, "sem" | "inst" | "cap")
}

/// An API embedding space as the index records it.
#[derive(Clone, Debug, PartialEq)]
pub struct SpaceRow {
    pub name: String,
    pub model: String,
    pub dim: usize,
    /// "pictures" or "captions".
    pub kind: String,
    /// Vectors it holds.
    pub count: usize,
}

pub fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| half::f16::from_f32(x).to_le_bytes()).collect()
}

pub struct IndexDb {
    db: Connection,
    dir: PathBuf,
}

/// Called with item id, asset id, object number and the vector's bytes.
pub type VectorVisitor<'a> = dyn FnMut(i64, i64, i64, &[u8]) -> Result<()> + 'a;

impl IndexDb {
    pub fn open(index_dir: &Path) -> Result<IndexDb> {
        std::fs::create_dir_all(index_dir).with_context(|| format!("create {}", index_dir.display()))?;
        let mut db = Connection::open(index_dir.join("index.db"))?;
        db.pragma_update(None, "journal_mode", "WAL")?;
        db.pragma_update(None, "synchronous", "NORMAL")?;
        db.pragma_update(None, "foreign_keys", true)?;
        db.busy_timeout(std::time::Duration::from_secs(10))?;
        crate::migrate(&mut db, MIGRATIONS)?;
        Ok(IndexDb { db, dir: index_dir.to_path_buf() })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn known_files(&self) -> Result<HashMap<String, KnownFile>> {
        let mut q = self.db.prepare("SELECT rel_path, size, mtime, asset_id, missing FROM files")?;
        let rows = q.query_map([], |r| Ok((r.get::<_, String>(0)?, KnownFile { size: r.get(1)?, mtime: r.get(2)?, asset_id: r.get(3)?, missing: r.get::<_, i64>(4)? != 0 })))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn known_hashes(&self) -> Result<HashMap<String, i64>> {
        let mut q = self.db.prepare("SELECT file_hash, id FROM assets")?;
        let rows = q.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Perceptual hash and width / height of the assets a new one may become an alias of.
    pub fn phashes(&self, pipeline_version: &str) -> Result<Vec<(i64, u64, f32)>> {
        let mut q = self.db.prepare("SELECT id, phash, CAST(width AS REAL) / height FROM assets WHERE phash IS NOT NULL AND height > 0 AND canonical_asset_id IS NULL AND pipeline_version = ?1")?;
        let rows = q.query_map([pipeline_version], |r| Ok((r.get(0)?, r.get::<_, i64>(1)? as u64, r.get(2)?)))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Record new content and the file it was found at, in one transaction.
    pub fn add_asset(&mut self, a: &NewAsset, pipeline_version: &str, rel_path: &str, size: i64, mtime: i64) -> Result<Added> {
        let tx = self.db.transaction()?;
        let embed = a.sem_vec.as_ref().filter(|_| a.error.is_none() && a.canonical_asset_id.is_none());
        let status = if a.error.is_some() { "error" } else if a.canonical_asset_id.is_some() { "alias" } else if embed.is_some() { "done" } else { "pending" };
        let place = a.place.as_ref();
        tx.execute(
            "INSERT INTO assets (file_hash, phash, width, height, orientation, taken_at, camera_make, camera_model,
                                 gps_lat, gps_lon, gps_alt, place_city, place_region, place_country, canonical_asset_id,
                                 visual_status, text_status, pipeline_version, error, indexed_at, object_status)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?20, ?17, ?18, ?19, ?21)",
            params![
                a.file_hash, a.phash.map(|p| p as i64), a.width, a.height, a.orientation, a.taken_at, a.camera_make, a.camera_model,
                a.gps.map(|g| g.0), a.gps.map(|g| g.1), a.gps.and_then(|g| g.2),
                place.map(|p| &p.0), place.map(|p| &p.1), place.map(|p| &p.2), a.canonical_asset_id,
                status, pipeline_version, a.error, crate::now(),
                if status == "done" { "pending" } else { status },
                if matches!(status, "error" | "alias") { status } else { "pending" }
            ],
        )?;
        let id = tx.last_insert_rowid();
        let file_name = rel_path.rsplit('/').next().unwrap_or(rel_path);
        tx.execute("INSERT INTO assets_fts (rowid, file_name, place) VALUES (?1, ?2, ?3)", params![id, file_name, a.place_search])?;
        link(&tx, rel_path, size, mtime, id)?;
        let whole_item = match embed {
            Some(v) => Some(whole_item(&tx, id, v)?),
            None => None,
        };
        tx.commit()?;
        Ok(Added { asset_id: id, whole_item })
    }

    /// Record the whole-picture vector of an asset catalogued earlier. Returns the item id.
    pub fn set_whole_vec(&mut self, asset_id: i64, sem_vec: &[f32]) -> Result<i64> {
        let tx = self.db.transaction()?;
        let item = whole_item(&tx, asset_id, sem_vec)?;
        tx.execute("UPDATE assets SET visual_status = 'done' WHERE id = ?1", [asset_id])?;
        tx.commit()?;
        Ok(item)
    }

    /// The asset could not be given its vectors (the file no longer decodes, for example).
    pub fn visual_failed(&self, asset_id: i64, objects: bool, message: &str) -> Result<()> {
        let column = if objects { "object_status" } else { "visual_status" };
        self.db.execute(&format!("UPDATE assets SET {column} = 'error', error = ?2 WHERE id = ?1"), params![asset_id, message])?;
        Ok(())
    }

    /// Record a picture's objects and the DINOv2 vectors, in one transaction. Returns the item
    /// ids: the whole picture's first, then one per object in the order given.
    pub fn add_objects(&mut self, asset_id: i64, whole_inst: &[f32], objects: &[NewObject]) -> Result<Vec<i64>> {
        let tx = self.db.transaction()?;
        let whole: i64 = tx.query_row("SELECT id FROM items WHERE asset_id = ?1 AND obj_idx = -1", [asset_id], |r| r.get(0))?;
        tx.execute("UPDATE items SET inst_vec = ?2 WHERE id = ?1", params![whole, f16_bytes(whole_inst)])?;
        tx.execute("DELETE FROM items WHERE asset_id = ?1 AND obj_idx >= 0", [asset_id])?;
        let mut ids = vec![whole];
        for (i, o) in objects.iter().enumerate() {
            tx.execute(
                "INSERT INTO items (asset_id, obj_idx, class_name, det_conf, x1, y1, x2, y2, sem_vec, inst_vec) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![asset_id, i as i64, o.class_name, o.score, o.bbox[0], o.bbox[1], o.bbox[2], o.bbox[3], f16_bytes(&o.sem_vec), f16_bytes(&o.inst_vec)],
            )?;
            ids.push(tx.last_insert_rowid());
        }
        let mut classes: Vec<&str> = objects.iter().map(|o| o.class_name.as_str()).collect();
        classes.sort();
        classes.dedup();
        let classes = classes.join(", ");
        tx.execute("UPDATE assets SET classes = ?2, object_status = 'done' WHERE id = ?1", params![asset_id, classes])?;
        tx.execute("UPDATE assets_fts SET classes = ?2 WHERE rowid = ?1", params![asset_id, classes])?;
        tx.commit()?;
        Ok(ids)
    }

    /// Assets that still need their whole-picture vector (`objects` false) or their objects
    /// (`objects` true), each with a file that is present.
    pub fn pending(&self, objects: bool) -> Result<Vec<Pending>> {
        let filter = if objects { "a.visual_status = 'done' AND a.object_status = 'pending'" } else { "a.visual_status = 'pending' AND a.width IS NOT NULL" };
        let mut q = self.db.prepare(&format!("SELECT a.id, (SELECT MIN(f.rel_path) FROM files f WHERE f.asset_id = a.id AND f.missing = 0) FROM assets a WHERE {filter} ORDER BY a.id"))?;
        let rows = q.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, Option<String>>(1)?)))?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?.into_iter().filter_map(|(asset_id, path)| path.map(|rel_path| Pending { asset_id, rel_path })).collect())
    }

    /// Assets that still need a caption, each with a file that is present.
    pub fn pending_text(&self) -> Result<Vec<Pending>> {
        let mut q = self.db.prepare(
            "SELECT a.id, (SELECT MIN(f.rel_path) FROM files f WHERE f.asset_id = a.id AND f.missing = 0) FROM assets a
             WHERE a.text_status = 'pending' AND a.width IS NOT NULL AND a.canonical_asset_id IS NULL ORDER BY a.id",
        )?;
        let rows = q.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, Option<String>>(1)?)))?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?.into_iter().filter_map(|(asset_id, path)| path.map(|rel_path| Pending { asset_id, rel_path })).collect())
    }

    /// Captions that have no vector yet: written before the caption encoder was installed,
    /// or with another one.
    pub fn captions_without_vector(&self) -> Result<Vec<(i64, String)>> {
        let mut q = self.db.prepare("SELECT id, caption FROM assets WHERE text_status = 'done' AND cap_vec IS NULL AND caption IS NOT NULL AND caption <> '' ORDER BY id")?;
        let rows = q.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Record a picture's caption and text, with the caption's vector when there is one,
    /// and enter both in the keyword index: one transaction.
    pub fn set_text(&mut self, asset_id: i64, text: &TextRecord, cap_vec: Option<&[f32]>) -> Result<()> {
        let tx = self.db.transaction()?;
        let ocr = Some(text.ocr_text).filter(|t| !t.is_empty());
        tx.execute(
            "UPDATE assets SET caption = ?2, ocr_text = ?3, text_model = ?4, cap_vec = ?5, text_status = 'done' WHERE id = ?1",
            params![asset_id, text.caption, ocr, text.text_model, cap_vec.map(f16_bytes)],
        )?;
        // A vector an API made of the caption before this one says nothing about it.
        tx.execute("DELETE FROM extra_vecs WHERE owner_id = ?1 AND space IN (SELECT name FROM spaces WHERE kind = 'captions')", [asset_id])?;
        let searched = ocr.map(|t| if text.search_extra.is_empty() { t.to_owned() } else { format!("{t}\n{}", text.search_extra) });
        tx.execute("UPDATE assets_fts SET caption = ?2, ocr_text = ?3 WHERE rowid = ?1", params![asset_id, smriti_core::keywords::fold(text.caption), searched.as_deref().map(smriti_core::keywords::fold)])?;
        tx.commit()?;
        Ok(())
    }

    pub fn set_cap_vec(&self, asset_id: i64, cap_vec: &[f32]) -> Result<()> {
        self.db.execute("UPDATE assets SET cap_vec = ?2 WHERE id = ?1", params![asset_id, f16_bytes(cap_vec)])?;
        Ok(())
    }

    /// The describer could not write about this picture; it is not tried again until the
    /// folder is described afresh.
    pub fn text_failed(&self, asset_id: i64) -> Result<()> {
        self.db.execute("UPDATE assets SET text_status = 'error' WHERE id = ?1", [asset_id])?;
        Ok(())
    }

    /// Forget every caption and text, so that the next run describes the folder again.
    /// The picture vectors and the objects are not touched.
    pub fn clear_text(&mut self) -> Result<()> {
        let tx = self.db.transaction()?;
        tx.execute("UPDATE assets SET caption = NULL, ocr_text = NULL, tags = NULL, cap_vec = NULL, text_model = NULL, text_status = 'pending' WHERE text_status IN ('done', 'error', 'pending')", [])?;
        tx.execute("UPDATE assets_fts SET caption = NULL, ocr_text = NULL, tags = NULL", [])?;
        tx.execute("DELETE FROM spaces WHERE name = 'cap'", [])?;
        // An API caption space stays, empty: it is built again from the new captions.
        tx.execute("DELETE FROM extra_vecs WHERE space IN (SELECT name FROM spaces WHERE kind = 'captions')", [])?;
        tx.commit()?;
        Ok(())
    }

    /// Forget the caption vectors only: the caption encoder changed.
    pub fn clear_caption_vectors(&self) -> Result<()> {
        self.db.execute("UPDATE assets SET cap_vec = NULL WHERE cap_vec IS NOT NULL", [])?;
        Ok(())
    }

    pub fn asset_text(&self, asset_id: i64) -> Result<AssetText> {
        Ok(self
            .db
            .query_row("SELECT caption, ocr_text, text_model FROM assets WHERE id = ?1", [asset_id], |r| Ok(AssetText { caption: r.get(0)?, ocr_text: r.get(1)?, text_model: r.get(2)? }))
            .optional()?
            .unwrap_or_default())
    }

    /// The best keyword matches of an FTS5 expression (see `smriti_core::keywords`), best
    /// first. Words in the text of a picture and in a place name count double, a file name half.
    pub fn keywords(&self, expression: &str, limit: usize) -> Result<Vec<KeywordHit>> {
        let mut q = self.db.prepare_cached(
            "SELECT rowid, -bm25(assets_fts, 1.0, 2.0, 1.0, 1.0, 0.5, 2.0) AS score, snippet(assets_fts, -1, char(2), char(3), ' … ', 14)
             FROM assets_fts WHERE assets_fts MATCH ?1 ORDER BY score DESC LIMIT ?2",
        )?;
        let rows = q.query_map(params![expression, limit as i64], |r| Ok(KeywordHit { asset_id: r.get(0)?, score: r.get::<_, f64>(1)? as f32, snippet: r.get(2)? }))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// The model and vector size a space was written with.
    pub fn space(&self, name: &str) -> Result<Option<(String, usize)>> {
        Ok(self.db.query_row("SELECT model, dim FROM spaces WHERE name = ?1", [name], |r| Ok((r.get(0)?, r.get::<_, i64>(1)? as usize))).optional()?)
    }

    pub fn set_space(&self, name: &str, model: &str, dim: usize) -> Result<()> {
        self.db.execute("INSERT INTO spaces (name, model, dim, preprocessing) VALUES (?1, ?2, ?3, 'f16') ON CONFLICT(name) DO UPDATE SET model = ?2, dim = ?3", params![name, model, dim as i64])?;
        Ok(())
    }

    /// Forget the vectors of one space of the models on this PC, "sem" or "inst": its model
    /// changed. The other space stays, and so do the objects found, their boxes and classes,
    /// the captions and every API space. The pictures are given the missing vectors again at
    /// the next scan.
    pub fn clear_space(&mut self, space: &str) -> Result<()> {
        let column = vector_column(space)?;
        let tx = self.db.transaction()?;
        tx.execute(&format!("UPDATE items SET {column} = NULL WHERE {column} IS NOT NULL"), [])?;
        if space == "sem" {
            tx.execute("UPDATE assets SET visual_status = 'pending' WHERE visual_status = 'done'", [])?;
        }
        tx.execute("DELETE FROM spaces WHERE name = ?1", [space])?;
        tx.commit()?;
        Ok(())
    }

    /// Items of fully indexed pictures that lack their vector in `space`: what is left to fill
    /// in after the space's model changed. For "sem" these are objects (the whole picture is
    /// done by the Vectors stage); for "inst", whole pictures as well.
    pub fn items_without(&self, space: &str) -> Result<Vec<MissingItem>> {
        let column = vector_column(space)?;
        // Counting through the small indexes first: nearly always nothing is missing.
        let sql = if space == "sem" { "SELECT (SELECT COUNT(*) FROM items) - (SELECT COUNT(*) FROM items WHERE sem_vec IS NOT NULL)" } else { "SELECT (SELECT COUNT(*) FROM assets WHERE visual_status = 'done' AND object_status = 'done') - (SELECT COUNT(*) FROM items WHERE inst_vec IS NOT NULL AND obj_idx = -1)" };
        if self.db.query_row(sql, [], |r| r.get::<_, i64>(0))? <= 0 {
            return Ok(Vec::new());
        }
        let objects_only = if space == "sem" { "AND i.obj_idx >= 0" } else { "" };
        let mut q = self.db.prepare(&format!(
            "SELECT i.id, i.asset_id, i.obj_idx, i.x1, i.y1, i.x2, i.y2, (SELECT MIN(f.rel_path) FROM files f WHERE f.asset_id = i.asset_id AND f.missing = 0)
             FROM items i JOIN assets a ON a.id = i.asset_id
             WHERE i.{column} IS NULL AND a.visual_status = 'done' AND a.object_status = 'done' {objects_only} ORDER BY i.asset_id, i.obj_idx"
        ))?;
        let rows = q.query_map([], |r| {
            let corners: [Option<f32>; 4] = [r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?];
            Ok((r.get::<_, Option<String>>(7)?, MissingItem { item_id: r.get(0)?, asset_id: r.get(1)?, obj_idx: r.get(2)?, bbox: match corners { [Some(a), Some(b), Some(c), Some(d)] => Some([a, b, c, d]), _ => None }, rel_path: String::new() }))
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?.into_iter().filter_map(|(path, item)| path.map(|rel_path| MissingItem { rel_path, ..item })).collect())
    }

    /// Record vectors of items that exist already, in one transaction.
    pub fn set_item_vectors(&mut self, space: &str, vectors: &[(i64, &[f32])]) -> Result<()> {
        let column = vector_column(space)?;
        let tx = self.db.transaction()?;
        for (item_id, v) in vectors {
            tx.execute(&format!("UPDATE items SET {column} = ?2 WHERE id = ?1"), params![item_id, f16_bytes(v)])?;
        }
        tx.commit()?;
        Ok(())
    }

    /// The API embedding spaces of this folder.
    pub fn api_spaces(&self) -> Result<Vec<SpaceRow>> {
        let mut q = self.db.prepare("SELECT s.name, s.model, s.dim, s.kind, (SELECT COUNT(*) FROM extra_vecs e WHERE e.space = s.name) FROM spaces s WHERE s.kind IS NOT NULL ORDER BY s.name")?;
        let rows = q.query_map([], |r| Ok(SpaceRow { name: r.get(0)?, model: r.get(1)?, dim: r.get::<_, i64>(2)? as usize, kind: r.get(3)?, count: r.get::<_, i64>(4)? as usize }))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Start an API embedding space, or leave the one of that name as it is.
    pub fn create_space(&self, name: &str, model: &str, dim: usize, kind: smriti_core::SpaceKind) -> Result<()> {
        anyhow::ensure!(!local_space(name), "{name} is a space of the models on this PC");
        self.db.execute("INSERT OR IGNORE INTO spaces (name, model, dim, preprocessing, kind) VALUES (?1, ?2, ?3, 'f16', ?4)", params![name, model, dim as i64, kind.as_str()])?;
        Ok(())
    }

    /// Delete an API embedding space and its vectors. The spaces of the models on this PC
    /// cannot be deleted.
    pub fn delete_space(&mut self, name: &str) -> Result<()> {
        anyhow::ensure!(!local_space(name), "the spaces of the models on this PC cannot be deleted");
        let tx = self.db.transaction()?;
        tx.execute("DELETE FROM extra_vecs WHERE space = ?1", [name])?;
        tx.execute("DELETE FROM spaces WHERE name = ?1 AND kind IS NOT NULL", [name])?;
        tx.execute("DELETE FROM meta WHERE key = ?1", [format!("{name}_cache")])?;
        tx.commit()?;
        Ok(())
    }

    fn space_wants(kind: smriti_core::SpaceKind) -> String {
        let what = match kind {
            smriti_core::SpaceKind::Pictures => "a.visual_status IN ('done', 'pending') AND a.width IS NOT NULL",
            smriti_core::SpaceKind::Captions => "a.caption IS NOT NULL AND a.caption != ''",
        };
        format!("{what} AND {PRESENT}")
    }

    /// Pictures a complete space of this kind has a vector for: those with a thumbnail, or
    /// with a caption, whose file is still there.
    pub fn space_total(&self, kind: smriti_core::SpaceKind) -> Result<usize> {
        Ok(self.db.query_row(&format!("SELECT COUNT(*) FROM assets a WHERE {}", Self::space_wants(kind)), [], |r| r.get::<_, i64>(0))? as usize)
    }

    /// The pictures a space has no vector for yet: asset id and what is to be embedded, the
    /// path of the thumbnail or the caption.
    pub fn space_waiting(&self, name: &str, kind: smriti_core::SpaceKind) -> Result<Vec<(i64, String)>> {
        let column = if kind == smriti_core::SpaceKind::Pictures { "a.file_hash" } else { "a.caption" };
        let mut q = self.db.prepare(&format!("SELECT a.id, {column} FROM assets a WHERE {} AND a.id NOT IN (SELECT owner_id FROM extra_vecs WHERE space = ?1) ORDER BY a.id", Self::space_wants(kind)))?;
        let rows = q.query_map([name], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))?;
        let mut waiting: Vec<(i64, String)> = rows.collect::<rusqlite::Result<_>>()?;
        if kind == smriti_core::SpaceKind::Pictures {
            for (_, what) in &mut waiting {
                *what = crate::thumb_path(&self.dir, what).to_string_lossy().into_owned();
            }
        }
        Ok(waiting)
    }

    pub fn add_space_vectors(&mut self, name: &str, vectors: &[(i64, Vec<f32>)]) -> Result<()> {
        let tx = self.db.transaction()?;
        for (asset_id, v) in vectors {
            tx.execute("INSERT OR REPLACE INTO extra_vecs (space, owner_id, vec) VALUES (?1, ?2, ?3)", params![name, asset_id, f16_bytes(v)])?;
        }
        tx.commit()?;
        Ok(())
    }

    /// How many vectors a space holds: "sem", "inst", "cap" or an API space.
    pub fn vector_count(&self, space: &str) -> Result<usize> {
        if !local_space(space) {
            return Ok(self.db.query_row("SELECT COUNT(*) FROM extra_vecs WHERE space = ?1", [space], |r| r.get::<_, i64>(0))? as usize);
        }
        if space == "cap" {
            return Ok(self.db.query_row("SELECT COUNT(*) FROM assets WHERE cap_vec IS NOT NULL", [], |r| r.get::<_, i64>(0))? as usize);
        }
        let column = vector_column(space)?;
        Ok(self.db.query_row(&format!("SELECT COUNT(*) FROM items WHERE {column} IS NOT NULL"), [], |r| r.get::<_, i64>(0))? as usize)
    }

    /// Every vector of a space in item order: item id, asset id, object number (-1 for the
    /// whole picture), the 16-bit floats as bytes.
    /// A caption's vector belongs to the picture, not to an item: its item id is -1.
    pub fn each_vector(&self, space: &str, f: &mut VectorVisitor) -> Result<()> {
        if !local_space(space) {
            // An API space has one vector per picture: read like a whole picture.
            let mut q = self.db.prepare("SELECT owner_id, vec FROM extra_vecs WHERE space = ?1 ORDER BY owner_id")?;
            let mut rows = q.query([space])?;
            while let Some(r) = rows.next()? {
                f(-1, r.get(0)?, -1, r.get_ref(1)?.as_blob()?)?;
            }
            return Ok(());
        }
        let sql = if space == "cap" {
            "SELECT -1, id, -1, cap_vec FROM assets WHERE cap_vec IS NOT NULL ORDER BY id".to_owned()
        } else {
            let column = vector_column(space)?;
            format!("SELECT id, asset_id, obj_idx, {column} FROM items WHERE {column} IS NOT NULL ORDER BY id")
        };
        let mut q = self.db.prepare(&sql)?;
        let mut rows = q.query([])?;
        while let Some(r) = rows.next()? {
            f(r.get(0)?, r.get(1)?, r.get(2)?, r.get_ref(3)?.as_blob()?)?;
        }
        Ok(())
    }

    /// One stored vector, as 32-bit floats.
    pub fn vector(&self, space: &str, item_id: i64) -> Result<Option<Vec<f32>>> {
        let column = vector_column(space)?;
        let bytes: Option<Vec<u8>> = self.db.query_row(&format!("SELECT {column} FROM items WHERE id = ?1"), [item_id], |r| r.get(0)).optional()?.flatten();
        Ok(bytes.map(|b| b.as_chunks::<2>().0.iter().map(|c| half::f16::from_le_bytes(*c).to_f32()).collect()))
    }

    /// The whole-picture item of an asset.
    pub fn whole_item_id(&self, asset_id: i64) -> Result<Option<i64>> {
        Ok(self.db.query_row("SELECT id FROM items WHERE asset_id = ?1 AND obj_idx = -1", [asset_id], |r| r.get(0)).optional()?)
    }

    pub fn item(&self, item_id: i64) -> Result<Option<ItemInfo>> {
        Ok(self
            .db
            .query_row("SELECT asset_id, obj_idx, class_name, x1, y1, x2, y2 FROM items WHERE id = ?1", [item_id], |r| {
                let corners: [Option<f32>; 4] = [r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?];
                Ok(ItemInfo { asset_id: r.get(0)?, obj_idx: r.get(1)?, class_name: r.get(2)?, bbox: match corners { [Some(a), Some(b), Some(c), Some(d)] => Some([a, b, c, d]), _ => None } })
            })
            .optional()?)
    }

    /// The objects recorded for an asset, in detection order.
    pub fn objects(&self, asset_id: i64) -> Result<Vec<(i64, ItemInfo)>> {
        let mut q = self.db.prepare("SELECT id FROM items WHERE asset_id = ?1 AND obj_idx >= 0 ORDER BY obj_idx")?;
        let ids: Vec<i64> = q.query_map([asset_id], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
        Ok(ids.into_iter().filter_map(|id| self.item(id).ok().flatten().map(|i| (id, i))).collect())
    }

    /// Assets with at least one file present: what a search may return.
    /// What search covers: pictures with a vector, pictures with their objects too, and
    /// pictures that will have a vector once indexing is done.
    pub fn coverage(&self) -> Result<(u32, u32, u32, u32)> {
        Ok(self.db.query_row(
            "SELECT COALESCE(SUM(visual_status = 'done'), 0), COALESCE(SUM(visual_status = 'done' AND object_status = 'done'), 0), COUNT(*), COALESCE(SUM(text_status = 'done'), 0)
             FROM assets WHERE visual_status IN ('done', 'pending') AND width IS NOT NULL",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
        )?)
    }

    /// The pictures that pass the filters, or None when there is no filter. A picture
    /// without a date passes no date filter, one without a place no place filter.
    pub fn allowed(&self, f: &Filters) -> Result<Option<Vec<u32>>> {
        if f.is_empty() {
            return Ok(None);
        }
        let mut wheres: Vec<String> = Vec::new();
        let mut values: Vec<rusqlite::types::Value> = Vec::new();
        let mut bind = |sql: &str, v: rusqlite::types::Value| {
            values.push(v);
            wheres.push(sql.replace('?', &format!("?{}", values.len())));
        };
        if let Some(t) = f.after.as_deref().and_then(smriti_core::query::date_to_unix) {
            bind("a.taken_at >= ?", t.into());
        }
        if let Some(t) = f.before.as_deref().and_then(smriti_core::query::date_to_unix) {
            bind("a.taken_at < ?", (t + 86_400).into());
        }
        if let Some(p) = &f.place {
            bind("(a.place_city = ? COLLATE NOCASE OR a.place_region = ? COLLATE NOCASE OR a.place_country = ? COLLATE NOCASE)", p.clone().into());
        }
        if let Some(c) = &f.camera {
            bind("a.camera_model = ? COLLATE NOCASE", c.clone().into());
        }
        if let Some(k) = &f.kind {
            bind("a.kind = ?", k.clone().into());
        }
        if let Some(k) = &f.not_kind {
            bind("(a.kind IS NULL OR a.kind <> ?)", k.clone().into());
        }
        if let Some(e) = &f.event {
            // "<folder>:<event>"; whoever calls has checked the folder.
            bind("a.event_id = ?", e.rsplit(':').next().and_then(|id| id.parse::<i64>().ok()).unwrap_or(-1).into());
        }
        if wheres.is_empty() {
            // Dates that could not be read limit nothing.
            return Ok(None);
        }
        let mut q = self.db.prepare(&format!("SELECT a.id FROM assets a WHERE {}", wheres.join(" AND ")))?;
        let rows = q.query_map(rusqlite::params_from_iter(values), |r| r.get::<_, i64>(0))?;
        Ok(Some(rows.collect::<rusqlite::Result<Vec<_>>>()?.into_iter().map(|id| id as u32).collect()))
    }

    /// The years, places, cameras and kinds of the folder's pictures.
    pub fn facets(&self) -> Result<FolderFacets> {
        let counted = |sql: &str| -> Result<Vec<(String, u32)>> {
            let mut q = self.db.prepare(sql)?;
            let rows = q.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, u32>(1)?)))?;
            Ok(rows.collect::<rusqlite::Result<_>>()?)
        };
        let years = counted(&format!("SELECT strftime('%Y', a.taken_at, 'unixepoch') y, COUNT(*) FROM assets a WHERE a.taken_at IS NOT NULL AND {PRESENT} GROUP BY y ORDER BY y DESC"))?;
        let mut q = self.db.prepare(&format!(
            "SELECT COALESCE(a.place_city, ''), COALESCE(a.place_region, ''), a.place_country, COUNT(*), MIN(a.id) FROM assets a WHERE a.place_country IS NOT NULL AND {PRESENT} GROUP BY 1, 2, 3 ORDER BY 4 DESC"
        ))?;
        let rows = q.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, u32>(3)?, r.get::<_, i64>(4)?)))?;
        let mut places = Vec::new();
        for row in rows {
            let (city, region, country, count, sample) = row?;
            let names: Option<String> = self.db.query_row("SELECT place FROM assets_fts WHERE rowid = ?1", [sample], |r| r.get(0)).optional()?.flatten();
            places.push(PlaceRow { city, region, country, names: names.unwrap_or_default(), count });
        }
        Ok(FolderFacets {
            years: years.into_iter().filter_map(|(y, n)| Some((y.parse().ok()?, n))).collect(),
            places,
            cameras: counted(&format!("SELECT a.camera_model, COUNT(*) FROM assets a WHERE a.camera_model IS NOT NULL AND a.camera_model <> '' AND {PRESENT} GROUP BY 1 ORDER BY 2 DESC"))?,
            kinds: counted(&format!("SELECT a.kind, COUNT(*) FROM assets a WHERE a.kind IS NOT NULL AND {PRESENT} GROUP BY 1 ORDER BY 2 DESC"))?,
        })
    }

    /// Every picture with the time it was taken, newest first; those without a time last.
    pub fn by_date(&self) -> Result<Vec<(i64, Option<i64>)>> {
        let mut q = self.db.prepare("SELECT id, taken_at FROM assets WHERE width IS NOT NULL AND canonical_asset_id IS NULL ORDER BY taken_at IS NULL, taken_at DESC, id DESC")?;
        let rows = q.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Pictures not yet sorted by kind, each with the item that holds its whole-picture vector.
    pub fn pending_kinds(&self) -> Result<Vec<(i64, i64)>> {
        let mut q = self.db.prepare("SELECT a.id, i.id FROM assets a JOIN items i ON i.asset_id = a.id AND i.obj_idx = -1 WHERE a.kind_margin IS NULL AND i.sem_vec IS NOT NULL")?;
        let rows = q.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Record each picture's kind and how clear the call was. No kind: too close to call.
    pub fn set_kinds(&mut self, rows: &[(i64, Option<&str>, f32)]) -> Result<()> {
        let tx = self.db.transaction()?;
        for (id, kind, margin) in rows {
            tx.execute("UPDATE assets SET kind = ?2, kind_margin = ?3 WHERE id = ?1", params![id, kind, *margin as f64])?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Forget every picture's kind: the way of telling them apart changed.
    pub fn clear_kinds(&self) -> Result<()> {
        self.db.execute("UPDATE assets SET kind = NULL, kind_margin = NULL WHERE kind_margin IS NOT NULL", [])?;
        Ok(())
    }

    /// Kind and margin of every sorted picture, for checking the sorting by eye.
    pub fn kinds(&self) -> Result<Vec<(String, Option<String>, f64)>> {
        let mut q = self.db.prepare("SELECT (SELECT rel_path FROM files f WHERE f.asset_id = a.id LIMIT 1), a.kind, a.kind_margin FROM assets a WHERE a.kind_margin IS NOT NULL ORDER BY 1")?;
        let rows = q.query_map([], |r| Ok((r.get::<_, Option<String>>(0)?.unwrap_or_default(), r.get(1)?, r.get(2)?)))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn present_assets(&self) -> Result<Vec<u32>> {
        let mut q = self.db.prepare("SELECT DISTINCT asset_id FROM files WHERE missing = 0 AND asset_id IS NOT NULL")?;
        let rows = q.query_map([], |r| r.get::<_, i64>(0))?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?.into_iter().map(|id| id as u32).collect())
    }

    pub fn asset_info(&self, asset_id: i64) -> Result<Option<AssetInfo>> {
        let row = self
            .db
            .query_row(
                "SELECT a.file_hash, a.width, a.height, a.taken_at, a.place_city, a.place_country, a.event_id FROM assets a WHERE a.id = ?1 AND a.width IS NOT NULL",
                [asset_id],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, u32>(1)?, r.get::<_, u32>(2)?, r.get::<_, Option<i64>>(3)?, r.get::<_, Option<String>>(4)?, r.get::<_, Option<String>>(5)?, r.get::<_, Option<i64>>(6)?)),
            )
            .optional()?;
        let Some((hash, width, height, taken_at, city, country, event_id)) = row else { return Ok(None) };
        let mut q = self.db.prepare(
            "SELECT rel_path FROM (
               SELECT f.rel_path, 0 AS other FROM files f WHERE f.missing = 0 AND f.asset_id = ?1
               UNION ALL
               SELECT f.rel_path, 1 FROM assets a JOIN files f ON f.asset_id = a.id WHERE a.canonical_asset_id = ?1 AND f.missing = 0
             ) ORDER BY other, rel_path LIMIT 21",
        )?;
        let mut paths: Vec<String> = q.query_map([asset_id], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
        if paths.is_empty() {
            return Ok(None);
        }
        let rel_path = paths.remove(0);
        Ok(Some(AssetInfo {
            rel_path,
            thumb: crate::thumb_path(&self.dir, &hash).to_string_lossy().into_owned(),
            width,
            height,
            taken_at,
            place: match (city, country) {
                (Some(c), Some(k)) => Some(format!("{c}, {k}")),
                (c, k) => c.or(k),
            },
            also: paths,
            event_id,
        }))
    }

    /// Every picture with a date and a file that is still there, in the order they were
    /// taken: what events are made of.
    pub fn dated(&self) -> Result<Vec<smriti_core::events::Dated>> {
        let mut q = self.db.prepare(&format!(
            "SELECT a.id, a.taken_at, a.gps_lat, a.gps_lon, COALESCE(a.place_city, ''), COALESCE(a.place_country, '') FROM assets a
             WHERE a.taken_at IS NOT NULL AND a.width IS NOT NULL AND a.canonical_asset_id IS NULL AND {PRESENT} ORDER BY a.taken_at, a.id"
        ))?;
        let rows = q.query_map([], |r| {
            let (lat, lon): (Option<f64>, Option<f64>) = (r.get(2)?, r.get(3)?);
            Ok(smriti_core::events::Dated { asset_id: r.get(0)?, taken_at: r.get(1)?, at: lat.zip(lon), city: r.get(4)?, country: r.get(5)? })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Caption and object classes of every picture that has either.
    pub fn captions_and_classes(&self) -> Result<HashMap<i64, (String, String)>> {
        let mut q = self.db.prepare("SELECT id, COALESCE(caption, ''), COALESCE(classes, '') FROM assets WHERE caption IS NOT NULL OR classes IS NOT NULL")?;
        let rows = q.query_map([], |r| Ok((r.get::<_, i64>(0)?, (r.get(1)?, r.get(2)?))))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// The line of names the keyword index holds for a picture's place.
    pub fn place_names(&self, asset_id: i64) -> Result<String> {
        Ok(self.db.query_row("SELECT place FROM assets_fts WHERE rowid = ?1", [asset_id], |r| r.get::<_, Option<String>>(0)).optional()?.flatten().unwrap_or_default())
    }

    /// Replace the folder's events with these, in one transaction.
    /// Every dated picture that is still there and has its whole-picture vector for search by
    /// image, in the order taken: its id, when it was taken and the vector. What similar shots
    /// are made of. With `vectors` false the vector is left empty, which is cheap.
    pub fn dated_vectors(&self, vectors: bool, f: &mut dyn FnMut(i64, i64, Vec<f32>)) -> Result<()> {
        let column = if vectors { "i.inst_vec" } else { "NULL" };
        let mut q = self.db.prepare(&format!(
            "SELECT a.id, a.taken_at, {column} FROM assets a JOIN items i ON i.asset_id = a.id AND i.obj_idx = -1
             WHERE a.taken_at IS NOT NULL AND a.canonical_asset_id IS NULL AND i.inst_vec IS NOT NULL AND {PRESENT} ORDER BY a.taken_at, a.id"
        ))?;
        let mut rows = q.query([])?;
        while let Some(r) = rows.next()? {
            let bytes: Option<Vec<u8>> = r.get(2)?;
            let vector = bytes.map(|b| b.as_chunks::<2>().0.iter().map(|c| half::f16::from_le_bytes(*c).to_f32()).collect()).unwrap_or_default();
            f(r.get(0)?, r.get(1)?, vector);
        }
        Ok(())
    }

    /// One file that holds this picture, relative to the folder.
    pub fn rel_path(&self, asset_id: i64) -> Result<Option<String>> {
        Ok(self.db.query_row("SELECT MIN(rel_path) FROM files WHERE asset_id = ?1 AND missing = 0", [asset_id], |r| r.get(0))?)
    }

    /// Put the pictures into these sets of similar shots, and no others.
    pub fn replace_similar(&mut self, sets: &[Vec<i64>]) -> Result<()> {
        let tx = self.db.transaction()?;
        tx.execute("UPDATE assets SET similar_id = NULL WHERE similar_id IS NOT NULL", [])?;
        for set in sets {
            let Some(first) = set.first() else { continue };
            for id in set {
                tx.execute("UPDATE assets SET similar_id = ?1 WHERE id = ?2", params![first, id])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// One page of the sets of similar shots, the newest set first. A set whose pictures were
    /// deleted down to one is left out.
    pub fn similar_sets(&self, offset: u32, limit: u32) -> Result<smriti_core::SimilarPage> {
        let live = format!("a.similar_id IS NOT NULL AND a.width IS NOT NULL AND {PRESENT}");
        let (total, pictures): (u32, u32) = self.db.query_row(
            &format!("SELECT COUNT(*), COALESCE(SUM(n), 0) FROM (SELECT COUNT(*) n FROM assets a WHERE {live} GROUP BY a.similar_id HAVING n > 1)"),
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        let mut ids = self.db.prepare(&format!("SELECT a.similar_id FROM assets a WHERE {live} GROUP BY a.similar_id HAVING COUNT(*) > 1 ORDER BY MIN(a.taken_at) DESC, a.similar_id DESC LIMIT ?1 OFFSET ?2"))?;
        let ids: Vec<u32> = ids.query_map(params![limit, offset], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
        let mut q = self.db.prepare(&format!(
            "SELECT a.id, a.file_hash, a.width, a.height, a.taken_at, a.place_city, a.place_country,
                    (SELECT MIN(f.rel_path) FROM files f WHERE f.asset_id = a.id AND f.missing = 0),
                    (SELECT COUNT(*) FROM files f WHERE f.asset_id = a.id AND f.missing = 0)
             FROM assets a WHERE a.similar_id = ?1 AND {live} ORDER BY a.taken_at, a.id"
        ))?;
        let mut sets = Vec::with_capacity(ids.len());
        for id in ids {
            let items = q
                .query_map([id], |r| {
                    let hash: String = r.get(1)?;
                    let (city, country): (Option<String>, Option<String>) = (r.get(5)?, r.get(6)?);
                    Ok(GalleryItem {
                        asset_id: r.get(0)?,
                        thumb: crate::thumb_path(&self.dir, &hash).to_string_lossy().into_owned(),
                        width: r.get(2)?,
                        height: r.get(3)?,
                        taken_at: r.get::<_, Option<i64>>(4)?.map(|t| t as f64),
                        place: match (city, country) {
                            (Some(c), Some(k)) => Some(format!("{c}, {k}")),
                            (c, k) => c.or(k),
                        },
                        rel_path: r.get(7)?,
                        copies: r.get(8)?,
                    })
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            sets.push(smriti_core::SimilarSet { id, items });
        }
        Ok(smriti_core::SimilarPage { total, pictures, sets })
    }

    pub fn replace_events(&mut self, events: &[NewEvent]) -> Result<()> {
        let tx = self.db.transaction()?;
        tx.execute("DELETE FROM events", [])?;
        tx.execute("DELETE FROM events_fts", [])?;
        tx.execute("UPDATE assets SET event_id = NULL WHERE event_id IS NOT NULL", [])?;
        for e in events {
            let Some(&id) = e.assets.first() else { continue };
            // The cover is the picture in the middle: a first picture is often a false start.
            let cover = e.assets[e.assets.len() / 2];
            tx.execute(
                "INSERT INTO events (id, start_at, end_at, count, title, place, summary, cover_asset) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![id, e.start_at, e.end_at, e.assets.len() as i64, e.title, e.place, e.summary, cover],
            )?;
            tx.execute("INSERT INTO events_fts (rowid, title, summary, place) VALUES (?1, ?2, ?3, ?4)", params![id, e.title, e.summary, e.place_names])?;
            let mut set = tx.prepare_cached("UPDATE assets SET event_id = ?1 WHERE id = ?2")?;
            for asset in &e.assets {
                set.execute(params![id, asset])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    fn event_rows(&self, sql: &str, values: &[&dyn rusqlite::ToSql]) -> Result<Vec<EventRow>> {
        let mut q = self.db.prepare(sql)?;
        let rows = q.query_map(values, |r| {
            let hash: Option<String> = r.get(7)?;
            Ok(EventRow {
                id: r.get(0)?,
                start_at: r.get(1)?,
                end_at: r.get(2)?,
                count: r.get(3)?,
                title: r.get(4)?,
                place: r.get(5)?,
                summary: r.get(6)?,
                cover: hash.map(|h| crate::thumb_path(&self.dir, &h).to_string_lossy().into_owned()).unwrap_or_default(),
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// The folder's events, newest first.
    pub fn events(&self) -> Result<Vec<EventRow>> {
        self.event_rows(&format!("{EVENT_COLUMNS} ORDER BY e.start_at DESC"), &[])
    }

    pub fn event(&self, id: i64) -> Result<Option<EventRow>> {
        Ok(self.event_rows(&format!("{EVENT_COLUMNS} WHERE e.id = ?1"), &[&id])?.pop())
    }

    /// Events whose title, summary or place match the expression, best first.
    pub fn event_matches(&self, expression: &str, limit: usize) -> Result<Vec<EventRow>> {
        self.event_rows(&format!("{EVENT_COLUMNS} JOIN events_fts f ON f.rowid = e.id WHERE events_fts MATCH ?1 ORDER BY bm25(events_fts) LIMIT ?2"), &[&expression, &(limit as i64)])
    }

    /// The pictures of an event.
    pub fn event_assets(&self, id: i64) -> Result<Vec<i64>> {
        let mut q = self.db.prepare_cached("SELECT id FROM assets WHERE event_id = ?1")?;
        let rows = q.query_map([id], |r| r.get(0))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Assets that have coordinates and no place yet: catalogued before the place table existed.
    pub fn without_place(&self) -> Result<Vec<(i64, f64, f64)>> {
        let mut q = self.db.prepare("SELECT id, gps_lat, gps_lon FROM assets WHERE gps_lat IS NOT NULL AND gps_lon IS NOT NULL AND place_country IS NULL")?;
        let rows = q.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Give assets their place, in one transaction.
    pub fn set_places(&mut self, places: &[(i64, (String, String, String), String)]) -> Result<()> {
        let tx = self.db.transaction()?;
        for (id, (city, region, country), search) in places {
            tx.execute("UPDATE assets SET place_city = ?2, place_region = ?3, place_country = ?4 WHERE id = ?1", params![id, city, region, country])?;
            tx.execute("UPDATE assets_fts SET place = ?2 WHERE rowid = ?1", params![id, search])?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Record that a path holds content already known: a renamed, moved or copied file.
    pub fn link_file(&self, rel_path: &str, size: i64, mtime: i64, asset_id: i64) -> Result<()> {
        link(&self.db, rel_path, size, mtime, asset_id)
    }

    /// Mark the files a scan did not find as missing, and those it found as present.
    pub fn set_missing(&mut self, missing: &[String], present: &[String]) -> Result<()> {
        let tx = self.db.transaction()?;
        {
            let mut m = tx.prepare("UPDATE files SET missing = 1 WHERE rel_path = ?1")?;
            for p in missing {
                m.execute([p])?;
            }
            let mut m = tx.prepare("UPDATE files SET missing = 0 WHERE rel_path = ?1")?;
            for p in present {
                m.execute([p])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn meta(&self, key: &str) -> Result<Option<String>> {
        Ok(self.db.query_row("SELECT value FROM meta WHERE key = ?1", [key], |r| r.get(0)).optional()?)
    }

    pub fn set_meta(&self, key: &str, value: &str) -> Result<()> {
        self.db.execute("INSERT INTO meta (key, value) VALUES (?1, ?2) ON CONFLICT(key) DO UPDATE SET value = ?2", params![key, value])?;
        Ok(())
    }

    /// Bytes of thumbnails written so far. Kept as a running total: adding up 50,000 files
    /// on every look at the Folders screen would take seconds.
    pub fn thumb_bytes(&self) -> Result<u64> {
        Ok(self.meta("thumb_bytes")?.and_then(|v| v.parse().ok()).unwrap_or(0))
    }

    pub fn add_thumb_bytes(&self, more: u64) -> Result<()> {
        self.set_meta("thumb_bytes", &(self.thumb_bytes()? + more).to_string())
    }

    pub fn set_skipped(&self, counts: &[SkippedCount]) -> Result<()> {
        let map: serde_json::Map<String, serde_json::Value> = counts.iter().map(|c| (c.kind.clone(), c.count.into())).collect();
        self.set_meta("skipped", &serde_json::Value::Object(map).to_string())
    }

    pub fn stats(&self) -> Result<FolderStats> {
        let count = |sql: &str| -> Result<u32> { Ok(self.db.query_row(sql, [], |r| r.get(0))?) };
        let skipped = match self.meta("skipped")? {
            Some(text) => serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(&text)
                .unwrap_or_default()
                .into_iter()
                .map(|(kind, n)| SkippedCount { kind, count: n.as_u64().unwrap_or(0) as u32 })
                .filter(|c| c.count > 0)
                .collect(),
            None => Vec::new(),
        };
        Ok(FolderStats {
            files: count("SELECT COUNT(*) FROM files WHERE missing = 0")?,
            assets: count("SELECT COUNT(*) FROM assets WHERE width IS NOT NULL")?,
            aliases: count("SELECT COUNT(*) FROM assets WHERE canonical_asset_id IS NOT NULL")?,
            errors: count("SELECT COUNT(*) FROM assets WHERE error IS NOT NULL")?,
            embedded: count("SELECT COUNT(*) FROM assets WHERE visual_status = 'done'")?,
            with_objects: count("SELECT COUNT(*) FROM assets WHERE visual_status = 'done' AND object_status = 'done'")?,
            to_embed: count("SELECT COUNT(*) FROM assets WHERE visual_status IN ('done', 'pending') AND width IS NOT NULL")?,
            described: count("SELECT COUNT(*) FROM assets WHERE text_status = 'done'")?,
            to_describe: count("SELECT COUNT(*) FROM assets WHERE text_status IN ('done', 'pending') AND width IS NOT NULL AND canonical_asset_id IS NULL")?,
            skipped,
            index_bytes: (self.thumb_bytes()? + ["index.db", "index.db-wal"].iter().filter_map(|f| std::fs::metadata(self.dir.join(f)).ok()).map(|m| m.len()).sum::<u64>()) as f64,
        })
    }

    /// Look for anything a run that was killed could have left half-written. An empty list
    /// means the index is whole: every catalogued picture has its thumbnail, every picture
    /// marked as done has the vectors that mark promises, and the database itself is sound.
    pub fn check(&self) -> Result<Vec<String>> {
        let mut problems = Vec::new();
        let sound: String = self.db.query_row("PRAGMA integrity_check", [], |r| r.get(0))?;
        if sound != "ok" {
            problems.push(format!("the database fails its own check: {sound}"));
        }
        let count = |sql: &str| -> Result<i64> { Ok(self.db.query_row(sql, [], |r| r.get(0))?) };
        for (what, sql) in [
            ("files that point at no picture", "SELECT COUNT(*) FROM files f WHERE f.asset_id IS NULL OR NOT EXISTS (SELECT 1 FROM assets a WHERE a.id = f.asset_id)"),
            ("pictures that no file points at", "SELECT COUNT(*) FROM assets a WHERE NOT EXISTS (SELECT 1 FROM files f WHERE f.asset_id = a.id)"),
            ("pictures marked as having a vector that have none", "SELECT COUNT(*) FROM assets a WHERE a.visual_status = 'done' AND NOT EXISTS (SELECT 1 FROM items i WHERE i.asset_id = a.id AND i.obj_idx = -1 AND i.sem_vec IS NOT NULL)"),
            ("pictures marked as having objects whose second vector is missing", "SELECT COUNT(*) FROM assets a WHERE a.visual_status = 'done' AND a.object_status = 'done' AND (SELECT s.model FROM spaces s WHERE s.name = 'inst') IS NOT NULL AND NOT EXISTS (SELECT 1 FROM items i WHERE i.asset_id = a.id AND i.obj_idx = -1 AND i.inst_vec IS NOT NULL)"),
            ("objects of pictures whose objects are not marked as found", "SELECT COUNT(*) FROM items i JOIN assets a ON a.id = i.asset_id WHERE i.obj_idx >= 0 AND a.object_status <> 'done'"),
            ("pictures marked as described that have no description", "SELECT COUNT(*) FROM assets WHERE text_status = 'done' AND caption IS NULL"),
            ("vectors of an embedding space that belong to no picture", "SELECT COUNT(*) FROM extra_vecs e WHERE NOT EXISTS (SELECT 1 FROM assets a WHERE a.id = e.owner_id)"),
            ("pictures in the word index that are not in the catalogue", "SELECT (SELECT COUNT(*) FROM assets_fts) - (SELECT COUNT(*) FROM assets)"),
        ] {
            let n = count(sql)?;
            if n != 0 {
                problems.push(format!("{n} {what}"));
            }
        }
        let mut q = self.db.prepare("SELECT file_hash FROM assets WHERE width IS NOT NULL")?;
        let hashes: Vec<String> = q.query_map([], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
        let without = hashes.iter().filter(|h| !crate::thumb_path(&self.dir, h).is_file()).count();
        if without != 0 {
            problems.push(format!("{without} pictures without a thumbnail file"));
        }
        Ok(problems)
    }

    /// Files that could not be decoded, with the reason.
    pub fn errors(&self, limit: u32) -> Result<Vec<FileError>> {
        let mut q = self.db.prepare("SELECT f.rel_path, a.error FROM assets a JOIN files f ON f.asset_id = a.id WHERE a.error IS NOT NULL ORDER BY f.rel_path LIMIT ?1")?;
        let rows = q.query_map([limit], |r| Ok(FileError { rel_path: r.get(0)?, message: r.get(1)? }))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// One page of the gallery: newest first, then the undated images, latest catalogued first.
    /// The order follows the `assets_taken` index (NULL dates sort last when descending), so a
    /// page costs the same at 50,000 images as at 50.
    pub fn gallery(&self, offset: u32, limit: u32) -> Result<GalleryPage> {
        let total: u32 = self.db.query_row(
            "SELECT COUNT(*) FROM assets a WHERE a.width IS NOT NULL AND EXISTS (SELECT 1 FROM files f WHERE f.asset_id = a.id AND f.missing = 0)",
            [],
            |r| r.get(0),
        )?;
        let mut q = self.db.prepare(
            "SELECT a.id, a.file_hash, a.width, a.height, a.taken_at, a.place_city, a.place_country,
                    (SELECT MIN(f.rel_path) FROM files f WHERE f.asset_id = a.id AND f.missing = 0),
                    (SELECT COUNT(*) FROM files f WHERE f.asset_id = a.id AND f.missing = 0)
             FROM assets a
             WHERE a.width IS NOT NULL AND EXISTS (SELECT 1 FROM files f WHERE f.asset_id = a.id AND f.missing = 0)
             ORDER BY a.taken_at DESC, a.id DESC
             LIMIT ?1 OFFSET ?2",
        )?;
        let rows = q.query_map(params![limit, offset], |r| {
            let hash: String = r.get(1)?;
            let (city, country): (Option<String>, Option<String>) = (r.get(5)?, r.get(6)?);
            Ok(GalleryItem {
                asset_id: r.get(0)?,
                thumb: crate::thumb_path(&self.dir, &hash).to_string_lossy().into_owned(),
                width: r.get(2)?,
                height: r.get(3)?,
                taken_at: r.get::<_, Option<i64>>(4)?.map(|t| t as f64),
                place: match (city, country) {
                    (Some(c), Some(k)) => Some(format!("{c}, {k}")),
                    (c, k) => c.or(k),
                },
                rel_path: r.get(7)?,
                copies: r.get(8)?,
            })
        })?;
        Ok(GalleryPage { total, offset, items: rows.collect::<rusqlite::Result<_>>()? })
    }
}

fn vector_column(space: &str) -> Result<&'static str> {
    match space {
        "sem" => Ok("sem_vec"),
        "inst" => Ok("inst_vec"),
        other => anyhow::bail!("no vector space named {other}"),
    }
}

fn whole_item(db: &Connection, asset_id: i64, sem_vec: &[f32]) -> Result<i64> {
    db.execute(
        "INSERT INTO items (asset_id, obj_idx, class_name, sem_vec) VALUES (?1, -1, 'whole_image', ?2) ON CONFLICT(asset_id, obj_idx) DO UPDATE SET sem_vec = ?2",
        params![asset_id, f16_bytes(sem_vec)],
    )?;
    Ok(db.query_row("SELECT id FROM items WHERE asset_id = ?1 AND obj_idx = -1", [asset_id], |r| r.get(0))?)
}

/// What `add_asset` recorded.
pub struct Added {
    pub asset_id: i64,
    /// The whole-picture item, when the asset came with its vector.
    pub whole_item: Option<i64>,
}

fn link(db: &Connection, rel_path: &str, size: i64, mtime: i64, asset_id: i64) -> Result<()> {
    db.execute(
        "INSERT INTO files (rel_path, size, mtime, asset_id, missing) VALUES (?1, ?2, ?3, ?4, 0)
         ON CONFLICT(rel_path) DO UPDATE SET size = ?2, mtime = ?3, asset_id = ?4, missing = 0",
        params![rel_path, size, mtime, asset_id],
    )?;
    Ok(())
}


#[cfg(test)]
mod tests {
    use super::*;

    fn asset(hash: &str, taken: Option<i64>) -> NewAsset {
        NewAsset { file_hash: hash.into(), phash: Some(u64::MAX), width: Some(4), height: Some(3), taken_at: taken, ..Default::default() }
    }

    #[test]
    fn assets_files_and_gallery() {
        let tmp = tempfile::tempdir().unwrap();
        let mut ix = IndexDb::open(tmp.path()).unwrap();
        let a = ix.add_asset(&asset("aa11", Some(100)), "1", "x/one.jpg", 10, 1).unwrap().asset_id;
        let b = ix.add_asset(&asset("bb22", Some(200)), "1", "ছবি/দুই.jpg", 11, 2).unwrap().asset_id;
        ix.add_asset(&asset("cc33", None), "1", "three.jpg", 12, 3).unwrap();
        ix.add_asset(&NewAsset { file_hash: "dd44".into(), error: Some("bad file".into()), ..Default::default() }, "1", "bad.jpg", 1, 1).unwrap();
        ix.link_file("x/copy of one.jpg", 10, 5, a).unwrap();

        assert_eq!(ix.phashes("1").unwrap().len(), 3);
        assert_eq!(ix.known_hashes().unwrap()["bb22"], b);
        let page = ix.gallery(0, 10).unwrap();
        assert_eq!(page.total, 3);
        assert_eq!(page.items.iter().map(|i| i.rel_path.as_str()).collect::<Vec<_>>(), ["ছবি/দুই.jpg", "x/copy of one.jpg", "three.jpg"]);
        assert_eq!(page.items[1].copies, 2);

        ix.set_missing(&["ছবি/দুই.jpg".into()], &[]).unwrap();
        assert_eq!(ix.gallery(0, 10).unwrap().total, 2);
        let s = ix.stats().unwrap();
        assert_eq!((s.files, s.assets, s.errors), (4, 3, 1));
        assert_eq!(ix.errors(10).unwrap()[0].rel_path, "bad.jpg");

        // Captions and text: stored, found by their words, and forgotten on request.
        assert_eq!(ix.pending_text().unwrap().len(), 2);
        ix.set_text(a, &TextRecord { caption: "A dog running on a beach.", ocr_text: "ঢাকা বিশ্ববিদ্যালয়\nOPEN 9 AMto 5", text_model: "local/florence-2-base", search_extra: "AM to" }, Some(&[0.5; 8])).unwrap();
        assert_eq!((ix.pending_text().unwrap().len(), ix.vector_count("cap").unwrap(), ix.stats().unwrap().described), (1, 1, 1));
        fn hits(ix: &IndexDb, e: &str) -> Vec<i64> {
            ix.keywords(e, 10).unwrap().iter().map(|h| h.asset_id).collect()
        }
        assert_eq!(hits(&ix, "\"beach\""), [a]);
        assert_eq!(hits(&ix, "\"বিশ্ববিদ্যালয়\"*"), [a]);
        assert_eq!(hits(&ix, "\"one\""), [a], "the file name is indexed too");
        assert!(hits(&ix, "\"cat\"").is_empty());
        assert_eq!(hits(&ix, "\"am\""), [a], "found through the extra words");
        assert_eq!(ix.asset_text(a).unwrap().ocr_text.as_deref(), Some("ঢাকা বিশ্ববিদ্যালয়\nOPEN 9 AMto 5"));
        assert!(ix.keywords("\"open\"", 10).unwrap()[0].snippet.contains("\u{2}OPEN\u{3}"));
        assert_eq!(ix.asset_text(a).unwrap().text_model.as_deref(), Some("local/florence-2-base"));
        let mut seen = Vec::new();
        ix.each_vector("cap", &mut |item, asset, obj, bytes| {
            seen.push((item, asset, obj, bytes.len()));
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, [(-1, a, -1, 16)]);
        ix.clear_text().unwrap();
        assert!(hits(&ix, "\"beach\"").is_empty());
        assert_eq!((ix.pending_text().unwrap().len(), ix.vector_count("cap").unwrap()), (2, 0));
        assert_eq!(hits(&ix, "\"one\""), [a]);

        // One space is forgotten without the other: the objects and the other vectors stay.
        let item = ix.set_whole_vec(a, &[0.25; 4]).unwrap();
        let object = NewObject { class_name: "dog".into(), score: 0.9, bbox: [0.1, 0.2, 0.6, 0.7], sem_vec: vec![0.5; 4], inst_vec: vec![0.75; 6] };
        let ids = ix.add_objects(a, &[1.0; 6], &[object]).unwrap();
        assert_eq!((ids[0], ix.vector_count("sem").unwrap(), ix.vector_count("inst").unwrap()), (item, 2, 2));
        assert!(ix.items_without("sem").unwrap().is_empty() && ix.items_without("inst").unwrap().is_empty());
        ix.set_space("sem", "old", 4).unwrap();
        ix.clear_space("sem").unwrap();
        assert_eq!((ix.vector_count("sem").unwrap(), ix.vector_count("inst").unwrap(), ix.space("sem").unwrap()), (0, 2, None));
        assert!(ix.pending(false).unwrap().iter().any(|p| p.asset_id == a), "the picture lost its vector and waits for a new one");
        assert!(ix.items_without("sem").unwrap().is_empty(), "not before the whole picture has its vector again");
        assert_eq!(ix.set_whole_vec(a, &[0.3; 4]).unwrap(), item);
        let missing = ix.items_without("sem").unwrap();
        assert_eq!(missing.iter().map(|m| (m.item_id, m.obj_idx, m.bbox, m.rel_path.as_str())).collect::<Vec<_>>(), [(ids[1], 0, Some([0.1, 0.2, 0.6, 0.7]), "x/copy of one.jpg")]);
        ix.set_item_vectors("sem", &[(ids[1], &[0.4; 4])]).unwrap();
        assert!(ix.items_without("sem").unwrap().is_empty());
        assert_eq!((ix.vector_count("sem").unwrap(), ix.objects(a).unwrap().len(), ix.stats().unwrap().with_objects), (2, 1, 1));
        ix.clear_space("inst").unwrap();
        assert_eq!(ix.items_without("inst").unwrap().iter().map(|m| m.obj_idx).collect::<Vec<_>>(), [-1, 0]);
        assert!(ix.clear_space("cap").is_err());

        // A second writer is refused while the first holds the lock.
        let lock = WriterLock::acquire(tmp.path()).unwrap();
        assert!(WriterLock::acquire(tmp.path()).is_err());
        drop(lock);
        assert!(WriterLock::acquire(tmp.path()).is_ok());
    }
}
