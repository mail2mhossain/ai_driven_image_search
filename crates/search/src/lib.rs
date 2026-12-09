//! Search by text and search by image over one or several folder indexes.
//!
//! Each search builds one or more lists of hits from the vector spaces (and, for a text
//! query, from the keyword index), merges a list across
//! the folders by score (valid because the folders were indexed with the same models),
//! reduces it to one entry per picture and fuses the lists into one ranking.
use anyhow::{Context, Result};
use image::RgbImage;
use roaring::RoaringBitmap;
use smriti_core::fusion::{AssetKey, Fused, Fusion, Ranked, RankedList, ScoreFusion, WeightedRrf, collapse};
use smriti_core::{Coverage, Detection, SearchHit, SearchResponse, WhyMatched, select_objects};
use smriti_inference::{Engine, Kind, Priority, prep};
use smriti_store::{IndexDb, VecReader, VectorIndex, WriterLock, current_cache, ensure_cache};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Pictures kept per list before fusion.
const LIST_LENGTH: usize = 100;
/// Items read per list and folder: several items of one picture may be among the best.
const ITEMS_PER_LIST: usize = 400;
/// How much better than its whole picture an object must match a text query to be pointed at.
const POINTER_MARGIN: f32 = 1.25;
/// Objects of the query picture that are searched for besides the whole picture.
const QUERY_OBJECTS: usize = 3;

/// How the lists of a text search are combined. The defaults are the choice made on the
/// gold set (docs/PLAN.md, Phase 4); the command line can try others.
#[derive(Clone, Copy, Debug)]
pub struct Tuning {
    /// Fuse by score instead of by rank.
    pub by_score: bool,
    /// Weight of the query against the pictures themselves (SigLIP 2).
    pub words: f32,
    /// Weight of the query against the captions (BGE-M3). 0 leaves the list out.
    pub caption: f32,
    /// Weight of the keyword index. 0 leaves the list out.
    pub keywords: f32,
}

impl Default for Tuning {
    fn default() -> Tuning {
        Tuning { by_score: false, words: 1.0, caption: 0.3, keywords: 0.3 }
    }
}

/// A folder to search.
#[derive(Clone)]
pub struct Scope {
    pub folder_id: String,
    pub index_dir: PathBuf,
}

struct FolderIndex {
    db: IndexDb,
    sem: Option<VecReader>,
    inst: Option<VecReader>,
    /// Caption vectors, when they were written with the caption encoder in use.
    cap: Option<VecReader>,
    /// Assets with a file that is still there.
    present: RoaringBitmap,
    /// Pictures with a vector, with objects too, to have a vector, and with a caption: read
    /// with `present`.
    coverage: (u32, u32, u32, u32),
    present_read: Option<Instant>,
}

/// Keeps the indexes of the folders being searched open and their vector files mapped.
#[derive(Default)]
pub struct Searcher {
    open: Mutex<HashMap<String, FolderIndex>>,
}

impl FolderIndex {
    fn open(scope: &Scope) -> Result<FolderIndex> {
        let db = IndexDb::open(&scope.index_dir)?;
        // No run is writing this index: make sure its vector files match the database.
        // While a run is writing, the files are being appended to and are used as they are.
        if let Ok(_lock) = WriterLock::acquire(&scope.index_dir) {
            for space in ["sem", "inst", "cap"] {
                if let Some((_, dim)) = db.space(space)? {
                    ensure_cache(&db, space, dim)?;
                }
            }
        }
        Ok(FolderIndex { db, sem: None, inst: None, cap: None, present: RoaringBitmap::new(), coverage: (0, 0, 0, 0), present_read: None })
    }

    /// Take in what an indexing run has added since the last search. Returns why the folder
    /// cannot be searched with the models in use, if it cannot.
    fn refresh(&mut self, engine: &Engine) -> Result<Option<String>> {
        let Some((model, _)) = self.db.space("sem")? else {
            return Ok(Some("This folder has not been prepared for search yet. Scan it with the models installed.".into()));
        };
        if model != engine.space_tag(Kind::SemImage)? {
            return Ok(Some("This folder was indexed with another model profile. Scan it again to index it with the current one.".into()));
        }
        // Captions written with another caption encoder cannot be compared with this one's queries.
        let captions = engine.files_installed(&[Kind::CapText]) && self.db.space("cap")?.is_some_and(|(model, _)| engine.space_tag(Kind::CapText).is_ok_and(|tag| tag == model));
        for (space, slot) in [("sem", &mut self.sem), ("inst", &mut self.inst), ("cap", &mut self.cap)] {
            let path = current_cache(&self.db, space)?.filter(|p| p.is_file() && (space != "cap" || captions));
            match (path, slot.as_mut()) {
                (Some(p), Some(reader)) if reader.path() == p => reader.refresh()?,
                (Some(p), _) => *slot = Some(VecReader::open(&p)?),
                (None, _) => *slot = None,
            }
        }
        if self.present_read.is_none_or(|t| t.elapsed() > Duration::from_secs(3)) {
            self.present = self.db.present_assets()?.into_iter().collect();
            self.coverage = self.db.coverage()?;
            self.present_read = Some(Instant::now());
        }
        Ok(None)
    }

    /// Hits of one query vector, each marked as a whole picture or an object.
    fn list(&self, space: &str, folder: u16, query: &[f32]) -> Vec<(bool, Ranked)> {
        let reader = match space {
            "sem" => &self.sem,
            "cap" => &self.cap,
            _ => &self.inst,
        };
        reader.as_ref().map_or(Vec::new(), |r| r.search(query, ITEMS_PER_LIST, Some(&self.present)).into_iter().map(|h| (h.obj_idx < 0, Ranked { key: (folder, h.asset_id), item_id: h.item_id, score: h.score })).collect())
    }
}

impl Searcher {
    /// Close a folder's index, before it is deleted or after a run changed it a lot.
    pub fn forget(&self, folder_id: &str) {
        self.open.lock().unwrap().remove(folder_id);
    }

    /// Open and refresh every folder of the scope; report what each covers.
    fn prepare<'a>(&self, open: &'a mut HashMap<String, FolderIndex>, engine: &Engine, scopes: &[Scope]) -> Result<(Vec<Option<&'a FolderIndex>>, Vec<Coverage>)> {
        let mut excluded: Vec<Option<String>> = Vec::new();
        for scope in scopes {
            if !open.contains_key(&scope.folder_id) {
                open.insert(scope.folder_id.clone(), FolderIndex::open(scope).with_context(|| format!("open the index of folder {}", scope.folder_id))?);
            }
            excluded.push(open.get_mut(&scope.folder_id).expect("just opened").refresh(engine)?);
        }
        let mut folders = Vec::new();
        let mut coverage = Vec::new();
        for (scope, excluded) in scopes.iter().zip(excluded) {
            let folder = &open[&scope.folder_id];
            let (embedded, with_objects, total, described) = folder.coverage;
            folders.push(excluded.is_none().then_some(folder));
            coverage.push(Coverage { folder_id: scope.folder_id.clone(), embedded, total, with_objects, described, excluded });
        }
        Ok((folders, coverage))
    }

    /// Search by text: the query against the pictures, against their captions, and its words
    /// in the keyword index.
    pub fn text(&self, engine: &Engine, scopes: &[Scope], query: &str, limit: usize) -> Result<SearchResponse> {
        self.text_with(engine, scopes, query, limit, &Tuning::default())
    }

    pub fn text_with(&self, engine: &Engine, scopes: &[Scope], query: &str, limit: usize, tuning: &Tuning) -> Result<SearchResponse> {
        let started = Instant::now();
        let mut open = self.open.lock().unwrap();
        let (folders, coverage) = self.prepare(&mut open, engine, scopes)?;
        if smriti_inference::normalise_query(query).is_empty() || folders.iter().all(Option::is_none) {
            return Ok(SearchResponse { hits: Vec::new(), coverage, took_ms: 0.0 });
        }
        let vector = engine.embed_text(query)?;
        // Pictures are ranked by their whole-picture vector alone. On the gold set, letting
        // object crops compete put the right picture first for 29 of 32 English queries
        // instead of 32, and for 19 Bengali ones instead of 24; as a second fused list they
        // did worse still, because a picture without objects then stands in one list only.
        // The objects are used to point: when one of a result's objects matches the words
        // better than the picture as a whole, its box is drawn.
        let words = merged(&folders, "sem", std::slice::from_ref(&vector), Some(true));
        let pointers: HashMap<AssetKey, Ranked> = merged(&folders, "sem", std::slice::from_ref(&vector), Some(false)).into_iter().map(|r| (r.key, r)).collect();
        let mut lists = vec![RankedList { name: "words", weight: tuning.words, entries: words }];
        // The captions are in English; BGE-M3 carries a Bengali query to them. A folder
        // without captions yet simply has nothing in this list. If the caption encoder
        // cannot run, the search goes on without it.
        let described = folders.iter().flatten().any(|f| f.cap.as_ref().is_some_and(|r| !r.is_empty()));
        if tuning.caption > 0.0
            && described
            && let Ok(q) = engine.embed_caption(Priority::Search, query)
        {
            lists.push(RankedList { name: "caption", weight: tuning.caption, entries: merged(&folders, "cap", &[q], None) });
        }
        let mut snippets: HashMap<AssetKey, String> = HashMap::new();
        if tuning.keywords > 0.0
            && let Some(expression) = smriti_core::keywords::expression(query)
        {
            let mut found = Vec::new();
            for (i, folder) in folders.iter().enumerate().filter_map(|(i, f)| f.map(|f| (i as u16, f))) {
                for hit in folder.db.keywords(&expression, 2 * LIST_LENGTH)?.into_iter().filter(|h| folder.present.contains(h.asset_id as u32)) {
                    snippets.insert((i, hit.asset_id), hit.snippet);
                    found.push(Ranked { key: (i, hit.asset_id), item_id: -1, score: hit.score });
                }
            }
            lists.push(RankedList { name: "keywords", weight: tuning.keywords, entries: collapse(found, LIST_LENGTH) });
        }
        let fused = if tuning.by_score { ScoreFusion.fuse(&lists) } else { WeightedRrf::default().fuse(&lists) };
        Ok(SearchResponse { hits: hits(scopes, &folders, fused, limit, Some(&pointers), &snippets)?, coverage, took_ms: started.elapsed().as_secs_f64() * 1e3 })
    }

    /// Search by image. Two signals with opposite strengths are fused: DINOv2 finds the same
    /// object or place, SigLIP 2 the same kind of scene; `scene_weight` (0 to 1) sets their
    /// weights. With a `region`, only that part of the picture is the query.
    pub fn image(&self, engine: &Engine, scopes: &[Scope], picture: &RgbImage, region: Option<[f32; 4]>, scene_weight: f32, limit: usize) -> Result<SearchResponse> {
        let started = Instant::now();
        let mut open = self.open.lock().unwrap();
        let (folders, coverage) = self.prepare(&mut open, engine, scopes)?;
        if folders.iter().all(Option::is_none) {
            return Ok(SearchResponse { hits: Vec::new(), coverage, took_ms: 0.0 });
        }
        let cropped;
        let subject = match region {
            Some(r) => {
                cropped = prep::crop(picture, r);
                &cropped
            }
            None => picture,
        };
        let scene = engine.embed_image(Priority::Search, prep::sem(subject))?;
        let has_objects = folders.iter().flatten().any(|f| f.inst.as_ref().is_some_and(|r| !r.is_empty()));
        let mut same = Vec::new();
        if has_objects && engine.files_installed(&[Kind::Inst]) {
            same.push(engine.embed_instance(Priority::Search, prep::inst(subject))?);
            if region.is_none() && engine.files_installed(&[Kind::Detector]) {
                for d in select_objects(engine.detect(Priority::Search, prep::detector(picture))?, QUERY_OBJECTS) {
                    same.push(engine.embed_instance(Priority::Search, prep::inst(&prep::crop(picture, d.bbox)))?);
                }
            }
        }
        let scene_weight = scene_weight.clamp(0.0, 1.0);
        // Until the objects stage has reached a folder, only the scene list has anything.
        let lists = [
            RankedList { name: "object", weight: if same.is_empty() { 0.0 } else { 1.0 - scene_weight }, entries: merged(&folders, "inst", &same, None) },
            RankedList { name: "scene", weight: if same.is_empty() { 1.0 } else { scene_weight }, entries: merged(&folders, "sem", &[scene], None) },
        ];
        let fused = WeightedRrf::default().fuse(&lists);
        Ok(SearchResponse { hits: hits(scopes, &folders, fused, limit, None, &HashMap::new())?, coverage, took_ms: started.elapsed().as_secs_f64() * 1e3 })
    }
}

/// The objects in a query picture, for choosing one of them as the query.
pub fn objects_in(engine: &Engine, picture: &RgbImage) -> Result<Vec<Detection>> {
    Ok(select_objects(engine.detect(Priority::Search, prep::detector(picture))?, smriti_core::MAX_OBJECTS))
}

/// One list over every folder: the hits of each query vector in each folder, merged by
/// score and reduced to the best item of each picture.
/// `whole`: only whole pictures (true), only objects (false), or both (None).
fn merged(folders: &[Option<&FolderIndex>], space: &str, queries: &[Vec<f32>], whole: Option<bool>) -> Vec<Ranked> {
    let all = folders.iter().enumerate().filter_map(|(i, f)| f.map(|f| (i as u16, f))).flat_map(|(i, f)| queries.iter().flat_map(move |q| f.list(space, i, q)));
    collapse(all.filter(|(is_whole, _)| whole.is_none_or(|w| w == *is_whole)).map(|(_, r)| r), LIST_LENGTH)
}

/// The top of the fused ranking with everything a result tile shows. `pointers` holds, per
/// picture, the object that matched a text query best; `snippets` the passage the keyword
/// index matched.
fn hits(scopes: &[Scope], folders: &[Option<&FolderIndex>], fused: Vec<Fused>, limit: usize, pointers: Option<&HashMap<AssetKey, Ranked>>, snippets: &HashMap<AssetKey, String>) -> Result<Vec<SearchHit>> {
    let mut out = Vec::with_capacity(limit);
    for f in fused {
        if out.len() >= limit {
            break;
        }
        let (Some(folder), scope) = (folders[f.key.0 as usize], &scopes[f.key.0 as usize]) else { continue };
        let Some(info) = folder.db.asset_info(f.key.1)? else { continue };
        let object_of = |item_id: i64| folder.db.item(item_id).ok().flatten().filter(|i| i.obj_idx >= 0);
        // Nearly every picture has some crop that scores a little above the whole picture,
        // so a box is drawn only when the object matches the words clearly better.
        // The box is judged against the picture's own match with the words, whatever other
        // list brought the picture in.
        let whole = f.why.iter().find(|r| r.list == "words").map(|r| r.score);
        let pointer = pointers.and_then(|p| p.get(&f.key)).filter(|p| p.score > 0.0 && whole.is_some_and(|w| p.score > POINTER_MARGIN * w));
        let lead = object_of(pointer.map_or(f.lead().item_id, |p| p.item_id));
        let text = folder.db.asset_text(f.key.1)?;
        out.push(SearchHit {
            folder_id: scope.folder_id.clone(),
            asset_id: f.key.1 as u32,
            rel_path: info.rel_path,
            thumb: info.thumb,
            width: info.width,
            height: info.height,
            taken_at: info.taken_at.map(|t| t as f64),
            place: info.place,
            also: info.also,
            score: f.score,
            bbox: lead.as_ref().and_then(|i| i.bbox).map(|b| b.to_vec()),
            object: lead.map(|i| i.class_name),
            why: f.why.iter().map(|r| WhyMatched { list: r.list.to_owned(), rank: r.rank, score: r.score, object: object_of(r.item_id).map(|i| i.class_name), snippet: snippets.get(&f.key).filter(|_| r.list == "keywords").cloned() }).collect(),
            caption: text.caption,
            text: text.ocr_text,
            text_model: text.text_model,
        });
    }
    Ok(out)
}
