//! The vectors of one space of one folder as a flat file of 16-bit floats, searched exactly.
//!
//! `index.db` is the source of truth. The file is a cache made from it: memory-mapped for
//! search, appended to while a folder is being indexed (so the folder is searchable during
//! the run), and written again from the database when it is missing or does not match.
//!
//! Layout: a 16-byte header (`SMRV`, version, vector size), then one record per vector:
//! item id (i64), asset id (u32), object number (i32, -1 for the whole picture), and the vector. A new generation of the file gets a new
//! name, because Windows will not replace a file that is mapped.
use crate::IndexDb;
use anyhow::{Context, Result};
use half::f16;
use memmap2::Mmap;
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::io::Write;
use std::path::{Path, PathBuf};

const HEADER: usize = 16;
const MAGIC: &[u8; 4] = b"SMRV";

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub item_id: i64,
    pub asset_id: i64,
    /// -1 when the item is the whole picture.
    pub obj_idx: i32,
    pub score: f32,
}

/// Exact nearest-neighbour search over one space. A graph index for far larger folders
/// would stand behind the same trait.
pub trait VectorIndex {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The `k` best items by dot product, best first. With `allowed`, only items of those assets.
    fn search(&self, query: &[f32], k: usize, allowed: Option<&RoaringBitmap>) -> Vec<Hit>;
}

fn cache_path(index_dir: &Path, space: &str, generation: u64) -> PathBuf {
    index_dir.join("cache").join(format!("{space}.{generation}.vec"))
}

fn header(dim: usize) -> [u8; HEADER] {
    let mut h = [0u8; HEADER];
    h[..4].copy_from_slice(MAGIC);
    h[4..8].copy_from_slice(&2u32.to_le_bytes());
    h[8..12].copy_from_slice(&(dim as u32).to_le_bytes());
    h
}

fn stride(dim: usize) -> usize {
    16 + 2 * dim
}

/// Rows in a cache file, or None when it is not a cache file for this vector size.
fn rows_in(path: &Path, dim: usize) -> Option<usize> {
    let mut start = [0u8; HEADER];
    let mut file = std::fs::File::open(path).ok()?;
    std::io::Read::read_exact(&mut file, &mut start).ok()?;
    (start == header(dim)).then(|| (file.metadata().map(|m| m.len() as usize).unwrap_or(0) - HEADER) / stride(dim))
}

/// The cache file of a space, as the database says it should be. Only the process that holds
/// the index's writer lock may call this: when the file is missing or its row count differs
/// from the database's, it is written again under a new name.
pub fn ensure_cache(ix: &IndexDb, space: &str, dim: usize) -> Result<PathBuf> {
    let key = format!("{space}_cache");
    let generation: u64 = ix.meta(&key)?.and_then(|v| v.parse().ok()).unwrap_or(0);
    let current = cache_path(ix.dir(), space, generation);
    if generation > 0 && rows_in(&current, dim) == Some(ix.vector_count(space)?) {
        return Ok(current);
    }
    let next = cache_path(ix.dir(), space, generation + 1);
    std::fs::create_dir_all(next.parent().context("the cache has a folder")?)?;
    let mut out = std::io::BufWriter::with_capacity(1 << 22, std::fs::File::create(&next)?);
    out.write_all(&header(dim))?;
    ix.each_vector(space, &mut |item, asset, obj_idx, bytes| {
        if bytes.len() == 2 * dim {
            out.write_all(&item.to_le_bytes())?;
            out.write_all(&(asset as u32).to_le_bytes())?;
            out.write_all(&(obj_idx as i32).to_le_bytes())?;
            out.write_all(bytes)?;
        }
        Ok(())
    })?;
    out.flush()?;
    ix.set_meta(&key, &(generation + 1).to_string())?;
    // An older file that is still mapped by a search stays until the next time.
    let _ = std::fs::remove_file(current);
    Ok(next)
}

/// Where the current cache file of a space is, without checking it.
pub fn current_cache(ix: &IndexDb, space: &str) -> Result<Option<PathBuf>> {
    let generation: u64 = ix.meta(&format!("{space}_cache"))?.and_then(|v| v.parse().ok()).unwrap_or(0);
    Ok((generation > 0).then(|| cache_path(ix.dir(), space, generation)))
}

/// Appends vectors to a cache file as the indexer writes them to the database.
/// Start an empty vector file.
pub fn create_empty(path: &Path, dim: usize) -> Result<()> {
    Ok(std::fs::write(path, header(dim))?)
}

pub struct VecWriter {
    file: std::fs::File,
    dim: usize,
    buffer: Vec<u8>,
}

impl VecWriter {
    pub fn open(path: &Path, dim: usize) -> Result<VecWriter> {
        anyhow::ensure!(rows_in(path, dim).is_some(), "{} is not a vector file of size {dim}", path.display());
        Ok(VecWriter { file: std::fs::OpenOptions::new().append(true).open(path)?, dim, buffer: Vec::new() })
    }

    /// One record, written with a single call so that a reader never sees half of it.
    pub fn append(&mut self, item_id: i64, asset_id: i64, obj_idx: i32, vector: &[f32]) -> Result<()> {
        anyhow::ensure!(vector.len() == self.dim, "a vector of {} numbers in a space of {}", vector.len(), self.dim);
        self.buffer.clear();
        self.buffer.extend(item_id.to_le_bytes());
        self.buffer.extend((asset_id as u32).to_le_bytes());
        self.buffer.extend(obj_idx.to_le_bytes());
        self.buffer.extend(vector.iter().flat_map(|&x| f16::from_f32(x).to_le_bytes()));
        self.file.write_all(&self.buffer)?;
        Ok(())
    }
}

/// A cache file mapped for search.
pub struct VecReader {
    path: PathBuf,
    file: std::fs::File,
    map: Option<Mmap>,
    dim: usize,
    rows: usize,
}

impl VecReader {
    pub fn open(path: &Path) -> Result<VecReader> {
        let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut start = [0u8; HEADER];
        std::io::Read::read_exact(&mut &file, &mut start)?;
        anyhow::ensure!(&start[..4] == MAGIC, "{} is not a vector file", path.display());
        let dim = u32::from_le_bytes(start[8..12].try_into().expect("four bytes")) as usize;
        let mut reader = VecReader { path: path.to_path_buf(), file, map: None, dim, rows: 0 };
        reader.refresh()?;
        Ok(reader)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Take in the records appended since the file was mapped.
    pub fn refresh(&mut self) -> Result<()> {
        let rows = (self.file.metadata()?.len() as usize - HEADER) / stride(self.dim);
        if rows != self.rows || self.map.is_none() {
            // Safety: the file is only ever appended to while it has this name.
            self.map = Some(unsafe { memmap2::MmapOptions::new().len(HEADER + rows * stride(self.dim)).map(&self.file)? });
            self.rows = rows;
        }
        Ok(())
    }

    fn record(&self, row: usize) -> (i64, i64, i32, &[f16]) {
        let map = self.map.as_ref().expect("mapped");
        let at = HEADER + row * stride(self.dim);
        let item = i64::from_le_bytes(map[at..at + 8].try_into().expect("eight bytes"));
        let asset = u32::from_le_bytes(map[at + 8..at + 12].try_into().expect("four bytes")) as i64;
        let obj_idx = i32::from_le_bytes(map[at + 12..at + 16].try_into().expect("four bytes"));
        // Safety: the mapping starts on a page boundary and every offset here is even, so the
        // pointer is aligned for 16-bit values; the range lies inside the mapping.
        let vector = unsafe { std::slice::from_raw_parts(map.as_ptr().add(at + 16) as *const f16, self.dim) };
        (item, asset, obj_idx, vector)
    }
}

impl VectorIndex for VecReader {
    fn len(&self) -> usize {
        self.rows
    }

    fn search(&self, query: &[f32], k: usize, allowed: Option<&RoaringBitmap>) -> Vec<Hit> {
        if query.len() != self.dim || self.rows == 0 || k == 0 {
            return Vec::new();
        }
        let dot = dot_function();
        let mut hits: Vec<Hit> = (0..self.rows)
            .into_par_iter()
            .fold(Vec::new, |mut best: Vec<Hit>, row| {
                let (item_id, asset_id, obj_idx, vector) = self.record(row);
                if allowed.is_none_or(|a| a.contains(asset_id as u32)) {
                    best.push(Hit { item_id, asset_id, obj_idx, score: dot(vector, query) });
                    // Keep each thread's list short: trim to the best k now and then.
                    if best.len() >= 4 * k.max(64) {
                        best.select_nth_unstable_by(k - 1, |a, b| b.score.total_cmp(&a.score));
                        best.truncate(k);
                    }
                }
                best
            })
            .reduce(Vec::new, |mut a, mut b| {
                a.append(&mut b);
                a
            });
        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.item_id.cmp(&b.item_id)));
        hits.truncate(k);
        hits
    }
}

fn dot_plain(a: &[f16], q: &[f32]) -> f32 {
    a.iter().zip(q).map(|(x, y)| x.to_f32() * y).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_avx2(a: &[f16], q: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let mut acc = _mm256_setzero_ps();
        let whole = a.len() / 8 * 8;
        let mut i = 0;
        while i < whole {
            let half = _mm_loadu_si128(a.as_ptr().add(i) as *const __m128i);
            acc = _mm256_fmadd_ps(_mm256_cvtph_ps(half), _mm256_loadu_ps(q.as_ptr().add(i)), acc);
            i += 8;
        }
        let mut parts = [0f32; 8];
        _mm256_storeu_ps(parts.as_mut_ptr(), acc);
        parts.iter().sum::<f32>() + dot_plain(&a[whole..], &q[whole..])
    }
}

fn dot_function() -> fn(&[f16], &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") {
        // Safety: the features were just detected on this processor.
        return |a, q| unsafe { dot_avx2(a, q) };
    }
    dot_plain
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NewAsset, NewObject};

    fn unit(seed: u32, dim: usize) -> Vec<f32> {
        let mut v: Vec<f32> = (0..dim).map(|i| (((seed + 1).wrapping_mul(i as u32 + 7).wrapping_mul(2654435761u32.wrapping_mul(seed + i as u32 + 1))) % 1000) as f32 / 1000.0 - 0.5).collect();
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter_mut().for_each(|x| *x /= n);
        v
    }

    #[test]
    fn cache_follows_the_database_and_search_is_exact() {
        let tmp = tempfile::tempdir().unwrap();
        let mut ix = IndexDb::open(tmp.path()).unwrap();
        let dim = 37; // not a multiple of eight: the tail of the dot product is used too
        let mut assets = Vec::new();
        for i in 0..50u32 {
            let a = NewAsset { file_hash: format!("{i:04}"), width: Some(4), height: Some(3), sem_vec: Some(unit(i, dim)), ..Default::default() };
            assets.push(ix.add_asset(&a, "1", &format!("{i}.jpg"), 1, 1).unwrap());
        }
        assert_eq!(ix.vector_count("sem").unwrap(), 50);

        let path = ensure_cache(&ix, "sem", dim).unwrap();
        assert_eq!(ensure_cache(&ix, "sem", dim).unwrap(), path, "a matching file is kept");
        let mut reader = VecReader::open(&path).unwrap();
        assert_eq!((reader.len(), reader.dim()), (50, dim));

        // The best match of a stored vector is itself, and scores agree with plain arithmetic.
        let q = unit(17, dim);
        let hits = reader.search(&q, 5, None);
        assert_eq!(hits[0].asset_id, assets[17].asset_id);
        assert!((hits[0].score - 1.0).abs() < 2e-3);
        let plain: f32 = unit(3, dim).iter().zip(&q).map(|(a, b)| a * b).sum();
        let got = reader.search(&q, 50, None).into_iter().find(|h| h.asset_id == assets[3].asset_id).unwrap().score;
        assert!((plain - got).abs() < 2e-3);
        assert!(hits.windows(2).all(|w| w[0].score >= w[1].score));

        // Only allowed assets come back.
        let allowed: RoaringBitmap = [assets[3].asset_id as u32, assets[4].asset_id as u32].into_iter().collect();
        let some = reader.search(&q, 5, Some(&allowed));
        assert_eq!(some.len(), 2);
        assert!(some.iter().all(|h| allowed.contains(h.asset_id as u32)));

        // A vector appended during a run is found after a refresh, without reopening.
        let extra = NewAsset { file_hash: "extra".into(), width: Some(4), height: Some(3), sem_vec: Some(unit(999, dim)), ..Default::default() };
        let added = ix.add_asset(&extra, "1", "extra.jpg", 1, 1).unwrap();
        VecWriter::open(&path, dim).unwrap().append(added.whole_item.unwrap(), added.asset_id, -1, &unit(999, dim)).unwrap();
        reader.refresh().unwrap();
        assert_eq!(reader.search(&unit(999, dim), 1, None)[0].asset_id, added.asset_id);
        assert_eq!(ensure_cache(&ix, "sem", dim).unwrap(), path, "appended in step with the database: still the same file");

        // Objects add vectors behind the cache's back: the next check writes a new file.
        let object = NewObject { class_name: "cat".into(), score: 0.9, bbox: [0.1, 0.1, 0.6, 0.6], sem_vec: unit(5000, dim), inst_vec: unit(5001, dim) };
        let ids = ix.add_objects(assets[0].asset_id, &unit(5002, dim), &[object]).unwrap();
        assert_eq!(ids.len(), 2);
        drop(reader);
        let rebuilt = ensure_cache(&ix, "sem", dim).unwrap();
        assert_ne!(rebuilt, path);
        let reader = VecReader::open(&rebuilt).unwrap();
        assert_eq!(reader.len(), 52);
        let hit = reader.search(&unit(5000, dim), 1, None)[0];
        assert_eq!((hit.item_id, hit.asset_id, hit.obj_idx), (ids[1], assets[0].asset_id, 0));
        assert_eq!(ix.item(ids[1]).unwrap().unwrap().class_name, "cat");
        assert_eq!(VecReader::open(&ensure_cache(&ix, "inst", dim).unwrap()).unwrap().len(), 2);
        assert_eq!(ix.vector("inst", ids[0]).unwrap().unwrap().len(), dim);
        assert_eq!(ix.pending(true).unwrap().len(), 50, "the other pictures still wait for their objects");
        assert_eq!(ix.asset_info(assets[0].asset_id).unwrap().unwrap().rel_path, "0.jpg");
    }
}
