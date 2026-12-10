//! The system of record: `app.db` with the folder registry, and one index directory per
//! folder holding `index.db` and the thumbnails.
mod app;
mod index;
mod vectors;

pub use app::{AddError, AppStore};
pub use index::{Added, AssetInfo, AssetText, EventRow, FolderFacets, NewEvent, IndexDb, ItemInfo, PlaceRow, KeywordHit, KnownFile, NewAsset, NewObject, MissingItem, Pending, SpaceRow, TextRecord, WriterLock, f16_bytes};
pub use vectors::{Hit, VecReader, VecWriter, VectorIndex, create_empty, current_cache, ensure_cache};

use std::path::{Path, PathBuf};

/// `<data>/indexes/<folder-id>`.
pub fn index_dir(data_dir: &Path, folder_id: &str) -> PathBuf {
    data_dir.join("indexes").join(folder_id)
}

/// `<index>/thumbs/<hash[0..2]>/<hash>.jpg`.
pub fn thumb_path(index_dir: &Path, file_hash: &str) -> PathBuf {
    index_dir.join("thumbs").join(&file_hash[..2]).join(format!("{file_hash}.jpg"))
}

pub(crate) fn now() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

/// Run the migrations past the database's `user_version`, each in its own transaction.
pub(crate) fn migrate(db: &mut rusqlite::Connection, steps: &[&str]) -> anyhow::Result<()> {
    let at: usize = db.query_row("PRAGMA user_version", [], |r| r.get::<_, i64>(0))? as usize;
    if at > steps.len() {
        anyhow::bail!("this database was written by a newer version of the app (schema {at}, this build knows {})", steps.len());
    }
    for (i, sql) in steps.iter().enumerate().skip(at) {
        let tx = db.transaction()?;
        tx.execute_batch(sql)?;
        tx.pragma_update(None, "user_version", (i + 1) as i64)?;
        tx.commit()?;
    }
    Ok(())
}
