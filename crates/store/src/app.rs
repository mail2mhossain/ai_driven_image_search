//! `app.db`: which folders have an index, and `settings.json` beside it.
use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, params};
use smriti_core::{Folder, Overlap, Settings, overlap};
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
}

impl AppStore {
    pub fn open(data_dir: &Path) -> Result<AppStore> {
        std::fs::create_dir_all(data_dir.join("indexes")).with_context(|| format!("create {}", data_dir.display()))?;
        let mut db = Connection::open(data_dir.join("app.db"))?;
        db.pragma_update(None, "journal_mode", "WAL")?;
        db.busy_timeout(std::time::Duration::from_secs(5))?;
        crate::migrate(&mut db, MIGRATIONS)?;
        Ok(AppStore { db, data_dir: data_dir.to_path_buf() })
    }

    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    pub fn index_dir(&self, folder_id: &str) -> PathBuf {
        crate::index_dir(&self.data_dir, folder_id)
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

    pub fn settings(&self) -> Settings {
        std::fs::read_to_string(self.data_dir.join("settings.json")).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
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
        assert_eq!(store.settings().selected_folder, Some(a.id));
    }
}
