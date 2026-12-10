//! Moving every folder's index directory to another place, so that the indexes can be kept on
//! another drive. The old copies are deleted only after the new place is in use; a failure or
//! a cancel leaves everything where it was.
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

/// The bytes of every file under `dir`. A file that cannot be read counts as nothing.
pub fn dir_bytes(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else { return 0 };
    entries
        .flatten()
        .map(|e| match e.file_type() {
            Ok(t) if t.is_dir() => dir_bytes(&e.path()),
            Ok(t) if t.is_file() => e.metadata().map(|m| m.len()).unwrap_or(0),
            _ => 0,
        })
        .sum()
}

fn copy_dir(from: &Path, to: &Path, cancel: &AtomicBool, done: &mut u64, total: u64, report: &mut dyn FnMut(u64, u64)) -> Result<()> {
    std::fs::create_dir_all(to).with_context(|| format!("create {}", to.display()))?;
    for entry in std::fs::read_dir(from).with_context(|| format!("read {}", from.display()))? {
        let entry = entry?;
        if cancel.load(Ordering::Relaxed) {
            bail!("The move was cancelled.");
        }
        let (source, target) = (entry.path(), to.join(entry.file_name()));
        if entry.file_type()?.is_dir() {
            copy_dir(&source, &target, cancel, done, total, report)?;
        } else {
            let copied = std::fs::copy(&source, &target).with_context(|| format!("copy {} to {}", source.display(), target.display()))?;
            anyhow::ensure!(copied == entry.metadata()?.len(), "{} was not copied whole", source.display());
            *done += copied;
            report(*done, total);
        }
    }
    Ok(())
}

enum Moved {
    /// Same drive: the directory was renamed, and is renamed back to undo.
    Renamed(PathBuf, PathBuf),
    /// Another drive: a copy was made; the original is deleted after `commit`.
    Copied(PathBuf, PathBuf),
}

/// Move `from/<id>` to `to/<id>` for every id that has a directory. `commit` runs when every
/// index is in its new place: it makes the new place the one in use. If anything fails before
/// or in it, the new copies are removed and the originals stay.
pub fn move_indexes(from: &Path, to: &Path, ids: &[String], cancel: &AtomicBool, report: &mut dyn FnMut(u64, u64), commit: impl FnOnce() -> Result<()>) -> Result<()> {
    std::fs::create_dir_all(to).with_context(|| format!("create {}", to.display()))?;
    let present: Vec<&String> = ids.iter().filter(|id| from.join(id).is_dir()).collect();
    for id in &present {
        let target = to.join(id);
        if target.is_dir() && std::fs::read_dir(&target).map(|mut d| d.next().is_none()).unwrap_or(false) {
            std::fs::remove_dir(&target)?;
        }
        anyhow::ensure!(!target.exists(), "{} already holds an index with the same name ({id}). Choose another folder.", to.display());
    }
    let total: u64 = present.iter().map(|id| dir_bytes(&from.join(id))).sum();
    let (mut done, mut moved) = (0u64, Vec::new());
    report(0, total);

    let mut work = || -> Result<()> {
        for id in &present {
            let (source, target) = (from.join(id), to.join(id));
            let size = dir_bytes(&source);
            if std::fs::rename(&source, &target).is_ok() {
                moved.push(Moved::Renamed(source, target));
                done += size;
                report(done, total);
                continue;
            }
            let partial = to.join(format!("{id}.moving"));
            if partial.exists() {
                std::fs::remove_dir_all(&partial)?;
            }
            let copied = copy_dir(&source, &partial, cancel, &mut done, total, report).and_then(|()| std::fs::rename(&partial, &target).context("put the copy in place"));
            if let Err(e) = copied {
                let _ = std::fs::remove_dir_all(&partial);
                return Err(e);
            }
            moved.push(Moved::Copied(source, target));
        }
        if cancel.load(Ordering::Relaxed) {
            bail!("The move was cancelled.");
        }
        Ok(())
    };
    let outcome = work().and_then(|()| commit());
    match outcome {
        Ok(()) => {
            for step in moved {
                if let Moved::Copied(source, _) = step {
                    // The new place is in use. An original that cannot be deleted only wastes space.
                    let _ = std::fs::remove_dir_all(source);
                }
            }
            Ok(())
        }
        Err(e) => {
            for step in moved.into_iter().rev() {
                match step {
                    Moved::Renamed(source, target) => std::fs::rename(&target, &source).with_context(|| format!("put {} back", source.display()))?,
                    Moved::Copied(_, target) => {
                        let _ = std::fs::remove_dir_all(target);
                    }
                }
            }
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index(root: &Path, id: &str) {
        std::fs::create_dir_all(root.join(id).join("thumbs/ab")).unwrap();
        std::fs::write(root.join(id).join("index.db"), vec![7u8; 1000]).unwrap();
        std::fs::write(root.join(id).join("thumbs/ab/x.jpg"), vec![1u8; 300]).unwrap();
    }

    #[test]
    fn moves_and_undoes() {
        let tmp = tempfile::tempdir().unwrap();
        let (from, to) = (tmp.path().join("from"), tmp.path().join("to"));
        index(&from, "a");
        index(&from, "b");
        let ids = ["a".to_owned(), "b".to_owned(), "never-scanned".to_owned()];
        let calm = AtomicBool::new(false);
        assert_eq!(dir_bytes(&from), 2600);

        // The step that puts the new place in use fails: everything is back where it was.
        let failed = move_indexes(&from, &to, &ids, &calm, &mut |_, _| {}, || bail!("no"));
        assert!(failed.is_err());
        assert_eq!(dir_bytes(&from), 2600);
        assert_eq!(dir_bytes(&to), 0);

        // An index of the same name in the new place is never overwritten.
        index(&to, "b");
        assert!(move_indexes(&from, &to, &ids, &calm, &mut |_, _| {}, || Ok(())).is_err());
        assert_eq!(dir_bytes(&from), 2600);
        std::fs::remove_dir_all(to.join("b")).unwrap();

        let mut last = (0, 0);
        move_indexes(&from, &to, &ids, &calm, &mut |d, t| last = (d, t), || Ok(())).unwrap();
        assert_eq!(last, (2600, 2600));
        assert_eq!(dir_bytes(&to), 2600);
        assert!(!from.join("a").exists() && !from.join("b").exists());
        assert_eq!(std::fs::read(to.join("b/thumbs/ab/x.jpg")).unwrap().len(), 300);
    }

    #[test]
    fn copies_and_cancels() {
        let tmp = tempfile::tempdir().unwrap();
        let (from, to) = (tmp.path().join("from"), tmp.path().join("to"));
        index(&from, "a");
        let (mut done, cancel) = (0, AtomicBool::new(false));
        copy_dir(&from.join("a"), &to.join("a"), &cancel, &mut done, 1300, &mut |_, _| {}).unwrap();
        assert_eq!((done, dir_bytes(&to)), (1300, 1300));
        cancel.store(true, Ordering::Relaxed);
        assert!(copy_dir(&from.join("a"), &to.join("again"), &cancel, &mut done, 1300, &mut |_, _| {}).is_err());
    }
}
