//! `app.db`: which folders have an index, and `settings.json` beside it.
use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, params};
use smriti_core::roles::Usage;
use smriti_core::{Folder, Overlap, Settings, UsageRow, overlap};
use smriti_platform::path_key;
use std::path::{Path, PathBuf};

const MIGRATIONS: &[&str] = &["
CREATE TABLE folders (
  id TEXT PRIMARY KEY,                     -- random id, names the index directory
  path TEXT UNIQUE NOT NULL, display_name TEXT, added_at INTEGER,
  profile TEXT NOT NULL,                   -- model profile this folder is indexed with
  cloud_opt_in INTEGER NOT NULL DEFAULT 0,
  last_indexed_at INTEGER, missing INTEGER DEFAULT 0
);
", "
-- What each API was used for, a row per day and model. Costs are estimates from list prices.
CREATE TABLE usage (
  day TEXT NOT NULL, engine TEXT NOT NULL, model TEXT NOT NULL,
  requests INTEGER NOT NULL DEFAULT 0, input_tokens INTEGER NOT NULL DEFAULT 0,
  output_tokens INTEGER NOT NULL DEFAULT 0, cost_usd REAL NOT NULL DEFAULT 0,
  PRIMARY KEY (day, engine, model)
);
"];

/// Why a folder was not added.
#[derive(Debug)]
pub enum AddError {
    NotAFolder,
    /// The folder is already added, lies inside an added folder, or contains one.
    Overlaps { relation: Overlap, existing: Folder },
    Other(anyhow::Error),
}

impl std::fmt::Display for AddError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AddError::NotAFolder => write!(f, "That path is not a folder."),
            AddError::Overlaps { relation: Overlap::Same, existing } => write!(f, "This folder is already added as \"{}\".", existing.display_name),
            AddError::Overlaps { relation: Overlap::Inside, existing } => write!(f, "This folder is inside \"{}\" ({}), which is already added and covers it.", existing.display_name, existing.path),
            AddError::Overlaps { existing, .. } => write!(f, "This folder contains \"{}\" ({}), which is already added. Remove that one first to add the larger folder.", existing.display_name, existing.path),
            AddError::Other(e) => write!(f, "{e:#}"),
        }
    }
}

impl<E: Into<anyhow::Error>> From<E> for AddError {
    fn from(e: E) -> AddError {
        AddError::Other(e.into())
    }
}

pub struct AppStore {
    db: Connection,
    data_dir: PathBuf,
    /// The directory holding one index directory per folder: `<data>/indexes`, or the one
    /// chosen in the settings.
    indexes_root: PathBuf,
}

impl AppStore {
    pub fn open(data_dir: &Path) -> Result<AppStore> {
        std::fs::create_dir_all(data_dir).with_context(|| format!("create {}", data_dir.display()))?;
        let mut db = Connection::open(data_dir.join("app.db"))?;
        db.pragma_update(None, "journal_mode", "WAL")?;
        db.busy_timeout(std::time::Duration::from_secs(5))?;
        crate::migrate(&mut db, MIGRATIONS)?;
        let mut store = AppStore { db, data_dir: data_dir.to_path_buf(), indexes_root: data_dir.join("indexes") };
        if let Some(chosen) = store.settings().indexes_folder {
            store.indexes_root = PathBuf::from(chosen);
        }
        // A chosen place on a drive that is not connected is not an error here: the folders
        // say so when they are opened.
        let _ = std::fs::create_dir_all(&store.indexes_root);
        Ok(store)
    }

    /// The directory the index directories are in.
    pub fn indexes_root(&self) -> &Path {
        &self.indexes_root
    }

    /// The directory the index directories are in when none is chosen.
    pub fn default_indexes_root(&self) -> PathBuf {
        self.data_dir.join("indexes")
    }

    /// Use another directory for the indexes from now on. The caller has moved them there
    /// and saved the setting.
    pub fn set_indexes_root(&mut self, root: PathBuf) {
        self.indexes_root = root;
    }

    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    pub fn index_dir(&self, folder_id: &str) -> PathBuf {
        self.indexes_root.join(folder_id)
    }

    /// All folders, oldest first, with `missing` refreshed from the disk.
    pub fn folders(&self) -> Result<Vec<Folder>> {
        let mut q = self.db.prepare("SELECT id, path, display_name, added_at, last_indexed_at FROM folders ORDER BY added_at, id")?;
        let mut out = Vec::new();
        for row in q.query_map([], |r| {
            Ok(Folder {
                id: r.get(0)?,
                path: r.get(1)?,
                display_name: r.get::<_, Option<String>>(2)?.unwrap_or_default(),
                added_at: r.get::<_, i64>(3)? as f64,
                last_indexed_at: r.get::<_, Option<i64>>(4)?.map(|t| t as f64),
                missing: false,
            })
        })? {
            let mut f = row?;
            f.missing = !Path::new(&f.path).is_dir();
            self.db.execute("UPDATE folders SET missing = ?1 WHERE id = ?2 AND missing IS NOT ?1", params![f.missing, f.id])?;
            out.push(f);
        }
        Ok(out)
    }

    pub fn folder(&self, id: &str) -> Result<Folder> {
        self.folders()?.into_iter().find(|f| f.id == id).with_context(|| format!("no folder with id {id}"))
    }

    fn check_overlap(&self, path: &Path, except: Option<&str>) -> std::result::Result<(), AddError> {
        let key = path_key(path);
        for existing in self.folders()? {
            if Some(existing.id.as_str()) == except {
                continue;
            }
            let relation = overlap(&key, &path_key(Path::new(&existing.path)));
            if relation != Overlap::Separate {
                return Err(AddError::Overlaps { relation, existing });
            }
        }
        Ok(())
    }

    /// Register a folder and create its empty index directory. Refused when the folder is
    /// already added, lies inside an added folder, or contains one.
    pub fn add_folder(&self, path: &Path) -> std::result::Result<Folder, AddError> {
        if !path.is_dir() {
            return Err(AddError::NotAFolder);
        }
        let abs = std::path::absolute(path)?;
        self.check_overlap(&abs, None)?;
        let text = abs.to_string_lossy().into_owned();
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let id = blake3::hash(format!("{text}|{nanos}|{}", std::process::id()).as_bytes()).to_hex()[..16].to_owned();
        let name = abs.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| text.clone());
        std::fs::create_dir_all(self.index_dir(&id))?;
        self.db.execute(
            "INSERT INTO folders (id, path, display_name, added_at, profile) VALUES (?1, ?2, ?3, ?4, 'standard')",
            params![id, text, name, crate::now()],
        )?;
        Ok(self.folder(&id)?)
    }

    /// Forget a folder and delete its index directory. The folder's own files are not touched.
    pub fn remove_folder(&self, id: &str) -> Result<()> {
        let dir = self.index_dir(id);
        // Only ever delete a directory that this registry created under `indexes`.
        let known: Option<String> = self.db.query_row("SELECT id FROM folders WHERE id = ?1", [id], |r| r.get(0)).optional()?;
        anyhow::ensure!(known.is_some(), "no folder with id {id}");
        if dir.is_dir() {
            std::fs::remove_dir_all(&dir).with_context(|| format!("delete {}", dir.display()))?;
        }
        self.db.execute("DELETE FROM folders WHERE id = ?1", [id])?;
        Ok(())
    }

    /// Point a folder at its new location. The index is kept: paths in it are relative.
    pub fn relocate_folder(&self, id: &str, new_path: &Path) -> std::result::Result<Folder, AddError> {
        if !new_path.is_dir() {
            return Err(AddError::NotAFolder);
        }
        let abs = std::path::absolute(new_path)?;
        self.check_overlap(&abs, Some(id))?;
        let n = self.db.execute("UPDATE folders SET path = ?1, missing = 0 WHERE id = ?2", params![abs.to_string_lossy(), id])?;
        if n == 0 {
            return Err(AddError::Other(anyhow::anyhow!("no folder with id {id}")));
        }
        Ok(self.folder(id)?)
    }

    pub fn mark_indexed(&self, id: &str) -> Result<()> {
        self.db.execute("UPDATE folders SET last_indexed_at = ?1 WHERE id = ?2", params![crate::now(), id])?;
        Ok(())
    }

    /// The user has confirmed that this folder's pictures may be sent to an API.
    pub fn cloud_opt_in(&self, id: &str) -> Result<bool> {
        Ok(self.db.query_row("SELECT cloud_opt_in FROM folders WHERE id = ?1", [id], |r| r.get::<_, i64>(0)).optional()?.with_context(|| format!("no folder with id {id}"))? != 0)
    }

    pub fn set_cloud_opt_in(&self, id: &str, confirmed: bool) -> Result<()> {
        let n = self.db.execute("UPDATE folders SET cloud_opt_in = ?1 WHERE id = ?2", params![confirmed, id])?;
        anyhow::ensure!(n == 1, "no folder with id {id}");
        Ok(())
    }

    /// Add one request to today's row of the usage ledger.
    pub fn record_usage(&self, engine: &str, model: &str, usage: &Usage) -> Result<()> {
        self.db.execute(
            "INSERT INTO usage (day, engine, model, requests, input_tokens, output_tokens, cost_usd) VALUES (date('now', 'localtime'), ?1, ?2, 1, ?3, ?4, ?5)
             ON CONFLICT (day, engine, model) DO UPDATE SET requests = requests + 1, input_tokens = input_tokens + excluded.input_tokens,
               output_tokens = output_tokens + excluded.output_tokens, cost_usd = cost_usd + excluded.cost_usd",
            params![engine, model, usage.input_tokens, usage.output_tokens, usage.cost_usd],
        )?;
        Ok(())
    }

    /// The ledger of the last `days` days, today included, newest first.
    pub fn usage(&self, days: u32) -> Result<Vec<UsageRow>> {
        let mut q = self.db.prepare("SELECT day, engine, model, requests, input_tokens, output_tokens, cost_usd FROM usage WHERE day > date('now', 'localtime', ?1) ORDER BY day DESC, engine, model")?;
        let rows = q.query_map([format!("-{days} days")], |r| {
            Ok(UsageRow { day: r.get(0)?, engine: r.get(1)?, model: r.get(2)?, requests: r.get(3)?, input_tokens: r.get::<_, i64>(4)? as f64, output_tokens: r.get::<_, i64>(5)? as f64, cost_usd: r.get(6)? })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// The settings file, with what is missing or unreadable in it replaced by the default
    /// and every number brought back into range. A file from an older version, or one
    /// edited by hand with a wrong value in it, keeps everything else it says.
    pub fn settings(&self) -> Settings {
        let threads = std::thread::available_parallelism().map(|n| n.get() as u32).unwrap_or(1);
        let Some(serde_json::Value::Object(file)) = std::fs::read_to_string(self.data_dir.join("settings.json")).ok().and_then(|s| serde_json::from_str(&s).ok()) else {
            return Settings::default();
        };
        let mut good = serde_json::to_value(Settings::default()).expect("settings are plain data");
        for (key, value) in file {
            let mut trial = good.clone();
            trial[&key] = value;
            if serde_json::from_value::<Settings>(trial.clone()).is_ok() {
                good = trial;
            }
        }
        serde_json::from_value::<Settings>(good).unwrap_or_default().in_range(threads)
    }

    pub fn save_settings(&self, settings: &Settings) -> Result<()> {
        let path = self.data_dir.join("settings.json");
        let tmp = self.data_dir.join("settings.json.tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(settings)?)?;
        std::fs::rename(&tmp, &path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folder_lifecycle() {
        let tmp = tempfile::tempdir().unwrap();
        let (data, photos) = (tmp.path().join("data"), tmp.path().join("ছবি"));
        std::fs::create_dir_all(photos.join("2024")).unwrap();
        std::fs::create_dir_all(tmp.path().join("other")).unwrap();
        let store = AppStore::open(&data).unwrap();

        let a = store.add_folder(&photos).unwrap();
        assert_eq!(a.display_name, "ছবি");
        assert!(store.index_dir(&a.id).is_dir());
        assert!(matches!(store.add_folder(&photos), Err(AddError::Overlaps { relation: Overlap::Same, .. })));
        assert!(matches!(store.add_folder(&photos.join("2024")), Err(AddError::Overlaps { relation: Overlap::Inside, .. })));
        assert!(matches!(store.add_folder(tmp.path()), Err(AddError::Overlaps { relation: Overlap::Contains, .. })));
        assert!(matches!(store.add_folder(&tmp.path().join("nope")), Err(AddError::NotAFolder)));

        let b = store.add_folder(&tmp.path().join("other")).unwrap();
        std::fs::write(store.index_dir(&a.id).join("keep"), "x").unwrap();
        store.remove_folder(&b.id).unwrap();
        assert!(!store.index_dir(&b.id).exists());
        assert!(store.index_dir(&a.id).join("keep").exists());
        assert!(tmp.path().join("other").is_dir());

        let moved = tmp.path().join("moved");
        std::fs::rename(&photos, &moved).unwrap();
        assert!(store.folder(&a.id).unwrap().missing);
        let a2 = store.relocate_folder(&a.id, &moved).unwrap();
        assert!(!a2.missing);
        assert_eq!(a2.id, a.id);

        let mut s = store.settings();
        s.selected_folder = Some(a.id.clone());
        store.save_settings(&s).unwrap();
        assert_eq!(store.settings().selected_folder, Some(a.id.clone()));

        assert!(!store.cloud_opt_in(&a.id).unwrap());
        store.set_cloud_opt_in(&a.id, true).unwrap();
        assert!(store.cloud_opt_in(&a.id).unwrap());
        assert!(store.set_cloud_opt_in("nope", true).is_err());
    }

    #[test]
    fn settings_file_is_repaired_on_load() {
        let tmp = tempfile::tempdir().unwrap();
        let store = AppStore::open(tmp.path()).unwrap();
        let fresh = store.settings();
        assert!(smriti_core::Role::ALL.iter().all(|r| fresh.engines.of(*r).is_local()));
        assert!(!fresh.send_query_text && fresh.store_gps && fresh.cpu_threads == 0);

        // An older file (no engines), a wrong type, numbers out of range and an unknown key.
        std::fs::write(
            tmp.path().join("settings.json"),
            r#"{"graphics_use": "off", "max_objects": 99, "spending_limit_usd": -3, "cpu_threads": 100000, "profile": 7, "send_query_text": true, "from_the_future": [1]}"#,
        )
        .unwrap();
        let s = store.settings();
        assert_eq!(s.graphics_use, smriti_core::GraphicsUse::Off);
        assert_eq!((s.max_objects, s.spending_limit_usd, s.cpu_threads, s.profile, s.send_query_text), (16, 0.0, 0, None, true));
        assert_eq!(s.engines, smriti_core::Engines::default());

        std::fs::write(tmp.path().join("settings.json"), "not json").unwrap();
        assert_eq!(store.settings().max_objects, 8);
    }

    #[test]
    fn usage_ledger_adds_up_per_day_and_model() {
        let tmp = tempfile::tempdir().unwrap();
        let store = AppStore::open(tmp.path()).unwrap();
        let u = Usage { input_tokens: 300, output_tokens: 30, cost_usd: 0.00005 };
        store.record_usage("anthropic", "claude-haiku-5-5", &u).unwrap();
        store.record_usage("anthropic", "claude-haiku-5-5", &u).unwrap();
        store.record_usage("gemini", "gemini-3.5-flash-lite", &u).unwrap();
        store.db.execute("INSERT INTO usage (day, engine, model, requests) VALUES ('2020-01-01', 'openai', 'old', 5)", []).unwrap();
        let rows = store.usage(30).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!((rows[0].engine.as_str(), rows[0].requests, rows[0].input_tokens, rows[0].output_tokens), ("anthropic", 2, 600.0, 60.0));
        assert!((rows[0].cost_usd - 0.0001).abs() < 1e-12);
        assert_eq!(store.usage(1).unwrap().len(), 2);
    }
}
