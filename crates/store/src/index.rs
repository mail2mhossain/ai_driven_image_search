//! `index.db`: everything known about one folder's images.
use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, params};
use smriti_core::{FileError, FolderStats, GalleryItem, GalleryPage, SkippedCount};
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
}

pub struct IndexDb {
    db: Connection,
    dir: PathBuf,
}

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
    pub fn add_asset(&mut self, a: &NewAsset, pipeline_version: &str, rel_path: &str, size: i64, mtime: i64) -> Result<i64> {
        let tx = self.db.transaction()?;
        let status = if a.error.is_some() { "error" } else if a.canonical_asset_id.is_some() { "alias" } else { "pending" };
        let place = a.place.as_ref();
        tx.execute(
            "INSERT INTO assets (file_hash, phash, width, height, orientation, taken_at, camera_make, camera_model,
                                 gps_lat, gps_lon, gps_alt, place_city, place_region, place_country, canonical_asset_id,
                                 visual_status, text_status, pipeline_version, error, indexed_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?16, ?17, ?18, ?19)",
            params![
                a.file_hash, a.phash.map(|p| p as i64), a.width, a.height, a.orientation, a.taken_at, a.camera_make, a.camera_model,
                a.gps.map(|g| g.0), a.gps.map(|g| g.1), a.gps.and_then(|g| g.2),
                place.map(|p| &p.0), place.map(|p| &p.1), place.map(|p| &p.2), a.canonical_asset_id,
                status, pipeline_version, a.error, crate::now()
            ],
        )?;
        let id = tx.last_insert_rowid();
        let file_name = rel_path.rsplit('/').next().unwrap_or(rel_path);
        tx.execute("INSERT INTO assets_fts (rowid, file_name, place) VALUES (?1, ?2, ?3)", params![id, file_name, a.place_search])?;
        link(&tx, rel_path, size, mtime, id)?;
        tx.commit()?;
        Ok(id)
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
            skipped,
            index_bytes: (self.thumb_bytes()? + ["index.db", "index.db-wal"].iter().filter_map(|f| std::fs::metadata(self.dir.join(f)).ok()).map(|m| m.len()).sum::<u64>()) as f64,
        })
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
        let a = ix.add_asset(&asset("aa11", Some(100)), "1", "x/one.jpg", 10, 1).unwrap();
        let b = ix.add_asset(&asset("bb22", Some(200)), "1", "ছবি/দুই.jpg", 11, 2).unwrap();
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

        // A second writer is refused while the first holds the lock.
        let lock = WriterLock::acquire(tmp.path()).unwrap();
        assert!(WriterLock::acquire(tmp.path()).is_err());
        drop(lock);
        assert!(WriterLock::acquire(tmp.path()).is_ok());
    }
}
