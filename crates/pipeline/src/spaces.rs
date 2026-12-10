//! Building an embedding space from an API in one folder: every picture's thumbnail, or
//! every caption, is sent once and its vector kept. A run can be stopped and started again;
//! it goes on with the pictures that have no vector yet.
use crate::Control;
use anyhow::Result;
use smriti_core::roles::{EngineError, EngineResult, ErrorKind, JointEncoder, TextEncoder};
use smriti_core::{Progress, RunState, SpaceKind, Stage};
use smriti_store::{IndexDb, WriterLock, ensure_cache};
use std::path::Path;

/// Who makes the vectors: one of the two kinds of space.
pub enum SpaceEncoder<'a> {
    Pictures(&'a dyn JointEncoder),
    Captions(&'a dyn TextEncoder),
}

pub struct SpaceJob<'a> {
    /// The name of the space in the index.
    pub name: &'a str,
    /// The model its vectors come from. A space is never continued with another.
    pub model: &'a str,
    pub encoder: SpaceEncoder<'a>,
}

/// Requests handed out together. The API client lets fewer through at once.
const AT_ONCE: usize = 8;

fn one(encoder: &SpaceEncoder, what: &str) -> EngineResult<Vec<f32>> {
    let vectors = match encoder {
        SpaceEncoder::Pictures(e) => {
            let picture = image::open(what).map_err(|e| EngineError::new(ErrorKind::Declined, format!("The thumbnail could not be read: {e}")))?.to_rgb8();
            e.embed_images(std::slice::from_ref(&picture))?
        }
        SpaceEncoder::Captions(e) => e.embed_passages(&[what])?,
    };
    vectors.into_iter().next().ok_or_else(|| EngineError::new(ErrorKind::BadReply, "No vector came back."))
}

/// Make the vectors a space still lacks. The last progress says how it ended: done,
/// cancelled, or failed with the reason. What was made before a stop is kept.
///
/// A picture the API will not take (declined, or rejected after others were accepted) gets
/// a vector of zeros, so that the space can be complete; that picture is then never found
/// through this space. Any other failure stops the run.
pub fn build_space(folder_id: &str, index_dir: &Path, job: &SpaceJob, control: &Control, on_progress: &mut dyn FnMut(&Progress)) -> Result<Progress> {
    let _lock = WriterLock::acquire(index_dir)?;
    let mut ix = IndexDb::open(index_dir)?;
    let (kind, dim) = match job.encoder {
        SpaceEncoder::Pictures(e) => (SpaceKind::Pictures, e.dim()),
        SpaceEncoder::Captions(e) => (SpaceKind::Captions, e.dim()),
    };
    if let Some((model, had)) = ix.space(job.name)?
        && (model != job.model || had != dim)
    {
        anyhow::bail!("This space was made with {model} ({had} numbers a vector), not with {} ({dim}). Delete it, then build it again.", job.model);
    }
    ix.create_space(job.name, job.model, dim, kind)?;
    let waiting = ix.space_waiting(job.name, kind)?;
    let total = ix.space_total(kind)?;
    let mut p = Progress::new(folder_id);
    p.state = RunState::Running;
    p.stage = Stage::Space;
    p.space_total = total as u32;
    p.space_done = (total - waiting.len().min(total)) as u32;
    on_progress(&p);
    let mut accepted = 0usize;
    for chunk in waiting.chunks(AT_ONCE) {
        if !control.proceed() {
            p.state = RunState::Cancelled;
            break;
        }
        let results: Vec<EngineResult<Vec<f32>>> = std::thread::scope(|s| {
            let handles: Vec<_> = chunk.iter().map(|(_, what)| s.spawn(|| one(&job.encoder, what))).collect();
            handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(EngineError::new(ErrorKind::BadReply, "The request failed inside the app.")))).collect()
        });
        let mut rows = Vec::new();
        let mut stop = None;
        for ((asset_id, _), result) in chunk.iter().zip(results) {
            match result {
                Ok(v) => {
                    accepted += 1;
                    rows.push((*asset_id, v));
                }
                Err(e) if e.kind == ErrorKind::Declined || (e.kind == ErrorKind::Rejected && accepted > 0) => {
                    p.errors += 1;
                    rows.push((*asset_id, vec![0.0; dim]));
                }
                Err(e) => {
                    stop.get_or_insert(e);
                }
            }
        }
        ix.add_space_vectors(job.name, &rows)?;
        p.space_done += rows.len() as u32;
        if let Some(e) = stop {
            p.state = RunState::Failed;
            p.message = Some(format!("{} The vectors made so far are kept; build the space again to go on.", e.message));
            break;
        }
        on_progress(&p);
    }
    // The file search reads is written from the database, whatever the run reached.
    ensure_cache(&ix, job.name, dim)?;
    if p.state == RunState::Running {
        p.state = RunState::Done;
    }
    on_progress(&p);
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::RgbImage;
    use smriti_store::{VecReader, VectorIndex, current_cache};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Vectors made from a picture's first pixel; fails as told from the n-th request on.
    struct Fake {
        dim: usize,
        asked: AtomicUsize,
        fail_from: usize,
        with: ErrorKind,
    }

    impl Fake {
        fn new(dim: usize, fail_from: usize, with: ErrorKind) -> Fake {
            Fake { dim, asked: AtomicUsize::new(0), fail_from, with }
        }

        fn vector(&self, seed: u8) -> EngineResult<Vec<f32>> {
            if self.asked.fetch_add(1, Ordering::SeqCst) >= self.fail_from {
                return Err(EngineError::new(self.with, "The API cannot be reached."));
            }
            let mut v = vec![0.0; self.dim];
            v[seed as usize % self.dim] = 1.0;
            Ok(v)
        }
    }

    impl JointEncoder for Fake {
        fn dim(&self) -> usize {
            self.dim
        }
        fn embed_images(&self, pictures: &[RgbImage]) -> EngineResult<Vec<Vec<f32>>> {
            pictures.iter().map(|p| self.vector(p.get_pixel(0, 0)[0])).collect()
        }
        fn embed_text(&self, queries: &[&str]) -> EngineResult<Vec<Vec<f32>>> {
            queries.iter().map(|q| self.vector(q.len() as u8)).collect()
        }
    }

    fn write_jpeg(path: &Path, seed: u32) {
        let img = RgbImage::from_fn(96, 64, |x, y| image::Rgb([((x * seed) % 256) as u8, ((y * (seed + 3)) % 256) as u8, ((x + y) * seed % 256) as u8]));
        let mut out = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 90).encode_image(&img).unwrap();
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn a_space_is_built_stopped_continued_and_deleted() {
        let tmp = tempfile::tempdir().unwrap();
        let (root, index) = (tmp.path().join("photos"), tmp.path().join("index"));
        std::fs::create_dir_all(&root).unwrap();
        for i in 0..20 {
            write_jpeg(&root.join(format!("{i}.jpg")), i + 2);
        }
        crate::index_folder("t", &root, &index, &crate::Options::default(), &Control::default(), &mut |_| {}).unwrap();
        let job = |fake: &'static Fake, model: &'static str| SpaceJob { name: "test-pictures", model, encoder: SpaceEncoder::Pictures(fake) };
        let leak = |f: Fake| -> &'static Fake { Box::leak(Box::new(f)) };

        // The network goes away after ten pictures: the run fails and keeps what it has.
        let p = build_space("t", &index, &job(leak(Fake::new(16, 10, ErrorKind::Unreachable)), "model-a"), &Control::default(), &mut |_| {}).unwrap();
        assert_eq!((p.state, p.space_total), (RunState::Failed, 20));
        assert!(p.space_done >= 8 && p.space_done < 20, "{}", p.space_done);
        assert!(p.message.unwrap().contains("kept"));
        let ix = IndexDb::open(&index).unwrap();
        assert_eq!(ix.api_spaces().unwrap()[0].count, p.space_done as usize);
        assert_eq!(ix.space_waiting("test-pictures", SpaceKind::Pictures).unwrap().len(), 20 - p.space_done as usize);
        drop(ix);

        // Another model cannot continue it.
        assert!(build_space("t", &index, &job(leak(Fake::new(16, 99, ErrorKind::Unreachable)), "model-b"), &Control::default(), &mut |_| {}).is_err());

        // A cancelled run asks for nothing.
        let cancelled = Control::default();
        cancelled.cancel();
        let fake = leak(Fake::new(16, 99, ErrorKind::Unreachable));
        assert_eq!(build_space("t", &index, &job(fake, "model-a"), &cancelled, &mut |_| {}).unwrap().state, RunState::Cancelled);
        assert_eq!(fake.asked.load(Ordering::SeqCst), 0);

        // The next run makes only what is missing; a picture the API declines gets zeros.
        let fake = leak(Fake::new(16, 5, ErrorKind::Declined));
        let done = build_space("t", &index, &job(fake, "model-a"), &Control::default(), &mut |_| {}).unwrap();
        assert_eq!((done.state, done.space_done, done.space_total), (RunState::Done, 20, 20));
        assert_eq!(fake.asked.load(Ordering::SeqCst), 20 - p.space_done as usize);
        assert_eq!(done.errors as usize, 20 - p.space_done as usize - 5);
        let mut ix = IndexDb::open(&index).unwrap();
        assert!(ix.space_waiting("test-pictures", SpaceKind::Pictures).unwrap().is_empty());
        let reader = VecReader::open(&current_cache(&ix, "test-pictures").unwrap().unwrap()).unwrap();
        assert_eq!((reader.len(), reader.dim()), (20, 16));
        let mut query = vec![0.0; 16];
        query[3] = 1.0;
        assert!(reader.search(&query, 20, None).iter().all(|h| h.obj_idx == -1 && h.item_id == -1));
        drop(reader);

        // Deleting it leaves the folder's own index as it was; the local spaces stay.
        ix.delete_space("test-pictures").unwrap();
        assert!(ix.api_spaces().unwrap().is_empty() && ix.space("test-pictures").unwrap().is_none());
        assert!(ix.delete_space("sem").is_err());
    }
}
