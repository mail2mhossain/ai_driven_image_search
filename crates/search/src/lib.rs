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
use smriti_core::query::{PlaceNames, Skip, Vocabulary};
use smriti_core::roles::ParsedQuery;
use smriti_core::{Coverage, Detection, EventInfo, FacetValue, Facets, Filters, SearchHit, SearchResponse, WhyMatched, select_objects};
use smriti_inference::{Engine, Kind, Priority, prep};
use smriti_store::{IndexDb, VecReader, VectorIndex, WriterLock, current_cache, ensure_cache};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Pictures kept per list before fusion, unless more results than this are asked for.
const LIST_LENGTH: usize = 100;

thread_local! {
    /// Pictures kept per list in the search this thread is running: LIST_LENGTH, or the
    /// number of results asked for when that is more, so that 500 results are 500 ranked
    /// pictures and not the first 100 with leftovers after them. Up to 100 results the lists
    /// are as they always were, and so is the order measured on the gold set.
    static DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(LIST_LENGTH) };
}

fn depth() -> usize {
    DEPTH.get()
}

/// Items read per list and folder: several items of one picture may be among the best.
fn items_per_list() -> usize {
    4 * depth()
}
/// How much better than its whole picture an object must match a text query to be pointed at.
const POINTER_MARGIN: f32 = 1.25;
/// Objects of the query picture that are searched for besides the whole picture.
const QUERY_OBJECTS: usize = 3;
/// Parts of a compound query that are searched on their own.
const MAX_PARTS: usize = 3;
/// The lowest similarity at which a caption counts as matching a query (BGE-M3). Measured
/// on the gold set (docs/TUNING_RESULTS.md): captions of the right pictures score 0.58 and
/// up for nine queries in ten, and the best caption for something no picture shows 0.57.
const CAPTION_FLOOR: f32 = 0.55;
/// Matching events shown above the results.
const EVENTS_SHOWN: usize = 3;

/// Where the English version of a query that is not in English is used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum English {
    /// Nowhere: the query is searched as typed.
    Off,
    /// Against the pictures only.
    Words,
    /// Against the pictures, the captions and the keyword index.
    All,
}

/// What a language model made of a query, beside the query itself. Empty with the rules.
#[derive(Clone, Debug, Default)]
pub struct Asked {
    /// The query in English, when it was typed in another language.
    pub english: Option<String>,
    /// Other phrasings, written like captions.
    pub rewrites: Vec<String>,
    /// The separate things a compound query asks for.
    pub parts: Vec<String>,
    /// The query as a vector of an API embedding space of pictures, with the space's name:
    /// that space is then searched in place of the one of the model on this PC. Whoever
    /// sets this has checked with `Searcher::space_problem` that every folder has the space.
    pub pictures: Option<(String, Vec<f32>)>,
    /// The same for an API embedding space of captions.
    pub captions: Option<(String, Vec<f32>)>,
}

/// The lowest similarity at which a picture counts as having to do with the words of a
/// query, for each profile's SigLIP 2 model. Measured on the gold set
/// (docs/TUNING_RESULTS.md): no picture that answers an English query scores below it.
fn picture_floor(profile: smriti_core::Profile) -> f32 {
    match profile {
        smriti_core::Profile::Standard => 0.02,
        smriti_core::Profile::Light => 0.04,
    }
}

fn bengali(text: &str) -> bool {
    text.chars().any(|c| ('\u{0980}'..='\u{09FF}').contains(&c))
}

/// An expression for the events' keyword index that wants every word of the query.
fn all_words(query: &str) -> Option<String> {
    let parts: Vec<String> = smriti_core::keywords::words(query).iter().map(|w| if bengali(w) { format!("\"{w}\"*") } else { format!("\"{w}\"") }).collect();
    (!parts.is_empty()).then(|| parts.join(" AND "))
}

fn event_info(folder_id: &str, row: smriti_store::EventRow) -> EventInfo {
    EventInfo { folder_id: folder_id.to_owned(), event_id: row.id as u32, title: row.title, place: row.place, summary: row.summary, count: row.count, start: row.start_at as f64, end: row.end_at as f64, cover: row.cover }
}

/// What a result tile shows beyond the ranking itself.
#[derive(Default)]
struct Extras<'a> {
    /// Per picture, the object that matched a text query best.
    pointers: Option<&'a HashMap<AssetKey, Ranked>>,
    /// The passage the keyword index matched.
    snippets: HashMap<AssetKey, String>,
    /// The title of the matching event a picture belongs to.
    events: HashMap<AssetKey, String>,
}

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
    /// Where the English version of a Bengali query is used.
    pub english: English,
    /// Weight of the list made from the parts of a compound query. 0 leaves it out.
    pub parts: f32,
    /// Weight of the bonus for pictures of an event that matches the query. 0: no bonus.
    pub event: f32,
    /// Let the objects' vectors compete with the whole pictures in the picture list. Off:
    /// measured worse on the gold set (docs/TUNING_RESULTS.md); the command line can try it.
    pub objects: bool,
    /// The lowest similarity at which a picture enters the picture list of the model on
    /// this PC. Below it a picture has nothing to do with the words. None: the floor
    /// measured for the profile in use.
    pub words_min: Option<f32>,
    /// The same for the caption list of the model on this PC.
    pub caption_min: f32,
}

impl Default for Tuning {
    fn default() -> Tuning {
        Tuning { by_score: false, words: 1.0, caption: 0.3, keywords: 0.3, english: English::Words, parts: 0.0, event: 0.0, objects: false, words_min: None, caption_min: CAPTION_FLOOR }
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
    /// The folder's API embedding spaces, by name.
    api: HashMap<String, VecReader>,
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
            for space in db.api_spaces()? {
                ensure_cache(&db, &space.name, space.dim)?;
            }
        }
        Ok(FolderIndex { db, sem: None, inst: None, cap: None, api: HashMap::new(), present: RoaringBitmap::new(), coverage: (0, 0, 0, 0), present_read: None })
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
        let spaces = self.db.api_spaces()?;
        self.api.retain(|name, _| spaces.iter().any(|s| &s.name == name));
        for space in spaces {
            let path = current_cache(&self.db, &space.name)?.filter(|p| p.is_file());
            match path {
                Some(p) if self.api.get(&space.name).is_some_and(|r| r.path() == p) => self.api.get_mut(&space.name).expect("just seen").refresh()?,
                Some(p) => {
                    self.api.insert(space.name, VecReader::open(&p)?);
                }
                None => {
                    self.api.remove(&space.name);
                }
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
    fn list(&self, space: &str, folder: u16, query: &[f32], allowed: &RoaringBitmap) -> Vec<(bool, Ranked)> {
        let reader = match space {
            "sem" => self.sem.as_ref(),
            "cap" => self.cap.as_ref(),
            "inst" => self.inst.as_ref(),
            other => self.api.get(other),
        };
        reader.map_or(Vec::new(), |r| r.search(query, items_per_list(), Some(allowed)).into_iter().map(|h| (h.obj_idx < 0, Ranked { key: (folder, h.asset_id), item_id: h.item_id, score: h.score })).collect())
    }
}

impl Searcher {
    /// Close a folder's index, before it is deleted or after a run changed it a lot.
    pub fn forget(&self, folder_id: &str) {
        self.open.lock().unwrap().remove(folder_id);
    }

    /// What the folders' pictures can be filtered by, counted over all of them.
    pub fn facets(&self, scopes: &[Scope]) -> Result<Facets> {
        let mut open = self.open.lock().unwrap();
        type Counts = HashMap<String, u32>;
        let (mut years, mut places, mut cameras, mut kinds) = (Counts::new(), Counts::new(), Counts::new(), Counts::new());
        for scope in scopes {
            if !open.contains_key(&scope.folder_id) {
                open.insert(scope.folder_id.clone(), FolderIndex::open(scope)?);
            }
            let f = open[&scope.folder_id].db.facets()?;
            f.years.iter().for_each(|(y, n)| *years.entry(y.to_string()).or_default() += n);
            for p in &f.places {
                // A place is offered at each level it has: its city, its region, its country.
                for name in [&p.city, &p.region, &p.country].into_iter().filter(|s| !s.is_empty()) {
                    *places.entry(name.clone()).or_default() += p.count;
                }
            }
            // Some picture files name their camera "--": not a name to offer.
            f.cameras.iter().filter(|(c, _)| c.chars().any(char::is_alphanumeric)).for_each(|(c, n)| *cameras.entry(c.clone()).or_default() += n);
            f.kinds.iter().for_each(|(k, n)| *kinds.entry(k.clone()).or_default() += n);
        }
        let sorted = |m: HashMap<String, u32>, by_name: bool| {
            let mut v: Vec<FacetValue> = m.into_iter().map(|(value, count)| FacetValue { label: value.clone(), value, count }).collect();
            v.sort_by(|a, b| if by_name { b.value.cmp(&a.value) } else { b.count.cmp(&a.count).then(a.value.cmp(&b.value)) });
            v
        };
        Ok(Facets { years: sorted(years, true), places: sorted(places, false), cameras: sorted(cameras, false), kinds: sorted(kinds, false) })
    }

    /// The places and cameras of the folders' own pictures, under every name a query may
    /// use for them: what the query reader may take out of a query.
    pub fn vocabulary(&self, scopes: &[Scope]) -> Result<Vocabulary> {
        let mut open = self.open.lock().unwrap();
        let mut names: HashMap<String, Vec<String>> = HashMap::new();
        let mut cameras: Vec<String> = Vec::new();
        for scope in scopes {
            if !open.contains_key(&scope.folder_id) {
                open.insert(scope.folder_id.clone(), FolderIndex::open(scope)?);
            }
            let f = open[&scope.folder_id].db.facets()?;
            for p in &f.places {
                // The keyword index holds "city, its Bengali name, region, its Bengali name,
                // country" on one line; what stands between two known names is the Bengali
                // name of the first.
                let rest = p.names.strip_prefix(p.city.as_str()).unwrap_or(&p.names).trim();
                let (city_bn, rest) = match rest.find(p.region.as_str()).filter(|_| !p.region.is_empty()) {
                    Some(at) => (rest[..at].trim(), rest[at + p.region.len()..].trim()),
                    None => ("", rest),
                };
                let region_bn = rest.strip_suffix(p.country.as_str()).unwrap_or("").trim();
                for (name, other) in [(&p.city, city_bn), (&p.region, region_bn), (&p.country, country_bn(&p.country))] {
                    if !name.is_empty() {
                        let all = names.entry(name.clone()).or_insert_with(|| vec![name.clone()]);
                        if !other.is_empty() && !all.iter().any(|n| n == other) {
                            all.push(other.to_owned());
                        }
                    }
                }
            }
            cameras.extend(f.cameras.into_iter().map(|(c, _)| c).filter(|c| !cameras.contains(c)).collect::<Vec<_>>());
        }
        Ok(Vocabulary { places: names.into_iter().map(|(value, names)| PlaceNames { value, names }).collect(), cameras })
    }

    /// Read a query with the rules: dates, and the places and cameras of these folders.
    pub fn read(&self, scopes: &[Scope], query: &str, skip: Skip) -> Result<ParsedQuery> {
        Ok(smriti_core::query::parse(query, smriti_core::query::today(), &self.vocabulary(scopes)?, skip))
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
        self.text_filtered(engine, scopes, query, limit, tuning, &Filters::default())
    }

    /// Search by text among the pictures that pass the filters. With filters and no words,
    /// the pictures that pass are listed, newest first.
    pub fn text_filtered(&self, engine: &Engine, scopes: &[Scope], query: &str, limit: usize, tuning: &Tuning, filters: &Filters) -> Result<SearchResponse> {
        self.text_asked(engine, scopes, query, limit, tuning, filters, &Asked::default())
    }

    /// Search by text, with what a language model made of the query beside the query itself.
    #[allow(clippy::too_many_arguments)]
    pub fn text_asked(&self, engine: &Engine, scopes: &[Scope], query: &str, limit: usize, tuning: &Tuning, filters: &Filters, asked: &Asked) -> Result<SearchResponse> {
        DEPTH.set(limit.max(LIST_LENGTH));
        let started = Instant::now();
        let mut open = self.open.lock().unwrap();
        let (folders, coverage) = self.prepare(&mut open, engine, scopes)?;
        let done = |hits, coverage, started: Instant| SearchResponse { hits, coverage, took_ms: started.elapsed().as_secs_f64() * 1e3, visual_query: query.to_owned(), ..SearchResponse::default() };
        let allowed = allowed(scopes, &folders, filters)?;
        if folders.iter().all(Option::is_none) {
            return Ok(done(Vec::new(), coverage, started));
        }
        if smriti_inference::normalise_query(query).is_empty() {
            if filters.is_empty() {
                return Ok(done(Vec::new(), coverage, started));
            }
            let mut dated = Vec::new();
            for (i, folder) in folders.iter().enumerate().filter_map(|(i, f)| f.map(|f| (i, f))) {
                dated.extend(folder.db.by_date()?.into_iter().filter(|(id, _)| allowed[i].contains(*id as u32)).map(|(id, t)| ((i as u16, id), t.unwrap_or(i64::MIN))));
            }
            // An event is read from its first picture to its last; anything else newest first.
            if filters.event.is_some() {
                dated.sort_by_key(|(_, t)| *t);
            } else {
                dated.sort_by_key(|(_, t)| std::cmp::Reverse(*t));
            }
            let entries = dated.into_iter().take(limit).enumerate().map(|(n, (key, _))| Ranked { key, item_id: -1, score: -(n as f32) }).collect();
            let fused = WeightedRrf::default().fuse(&[RankedList { name: "filters", weight: 1.0, entries }]);
            return Ok(done(hits(scopes, &folders, fused, limit, &Extras::default())?, coverage, started));
        }
        // A query that is not in English is also searched in English: SigLIP 2 matches
        // English words to pictures better than Bengali ones (Phase 0). The English comes
        // from whoever read the query, or from the small translation model on this PC.
        let mut english = asked.english.as_deref().map(str::trim).filter(|e| !e.is_empty() && !e.eq_ignore_ascii_case(query.trim())).map(str::to_owned);
        if english.is_none() && bengali(query) && engine.files_installed(&[Kind::Translator]) {
            english = engine.translate(query).ok().filter(|e| !e.is_empty() && !bengali(e));
        }
        if tuning.english == English::Off {
            english = None;
        }
        let everywhere = english.as_deref().filter(|_| tuning.english == English::All);
        let mut vectors = vec![engine.embed_text(query)?];
        if let Some(e) = &english {
            vectors.push(engine.embed_text(e)?);
        }
        // Pictures are ranked by their whole-picture vector alone. On the gold set, letting
        // object crops compete put the right picture first for 29 of 32 English queries
        // instead of 32, and for 19 Bengali ones instead of 24; as a second fused list they
        // did worse still, because a picture without objects then stands in one list only.
        // The objects are used to point: when one of a result's objects matches the words
        // better than the picture as a whole, its box is drawn.
        // With two wordings of the query, a picture keeps the higher of its two scores:
        // joining the two rankings by rank let a bad Bengali ranking pull a good English
        // one down (Phase 0).
        // With an API space of pictures chosen and usable, its ranking takes the place of
        // SigLIP's. It has one vector per picture and no objects, so the boxes still come
        // from the model on this PC.
        let words = match &asked.pictures {
            Some((space, vector)) => merged(&folders, &allowed, space, std::slice::from_ref(vector), Some(true)),
            None => {
                let mut list = merged(&folders, &allowed, "sem", &vectors, if tuning.objects { None } else { Some(true) });
                // The floor was measured with English words. A query in another language
                // that could not be put into English scores lower and is not cut.
                if english.is_some() || !bengali(query) {
                    let floor = tuning.words_min.unwrap_or_else(|| picture_floor(engine.config().profile));
                    list.retain(|r| r.score >= floor);
                }
                list
            }
        };
        let pointers: HashMap<AssetKey, Ranked> = merged(&folders, &allowed, "sem", &vectors, Some(false)).into_iter().map(|r| (r.key, r)).collect();
        let mut lists = vec![RankedList { name: "words", weight: tuning.words, entries: words }];
        // The captions are in English; BGE-M3 carries a Bengali query to them. A folder
        // without captions yet simply has nothing in this list. If the caption encoder
        // cannot run, the search goes on without it.
        let described = folders.iter().flatten().any(|f| f.cap.as_ref().is_some_and(|r| !r.is_empty()));
        if let Some((space, vector)) = asked.captions.as_ref().filter(|_| tuning.caption > 0.0) {
            let entries = merged(&folders, &allowed, space, std::slice::from_ref(vector), None);
            if !entries.is_empty() {
                lists.push(RankedList { name: "caption", weight: tuning.caption, entries });
            }
        } else if tuning.caption > 0.0 && described {
            // Other phrasings a language model gave are caption-like: they are compared here.
            let wordings = std::iter::once(query).chain(everywhere).chain(asked.rewrites.iter().map(String::as_str));
            let queries: Vec<Vec<f32>> = wordings.filter_map(|w| engine.embed_caption(Priority::Search, w).ok()).collect();
            if !queries.is_empty() {
                let mut entries = merged(&folders, &allowed, "cap", &queries, None);
                entries.retain(|r| r.score >= tuning.caption_min);
                lists.push(RankedList { name: "caption", weight: tuning.caption, entries });
            }
        }
        let mut extras = Extras { pointers: Some(&pointers), ..Extras::default() };
        if tuning.keywords > 0.0 {
            let mut found: HashMap<AssetKey, Ranked> = HashMap::new();
            for expression in std::iter::once(query).chain(everywhere).filter_map(smriti_core::keywords::expression) {
                for (i, folder) in folders.iter().enumerate().filter_map(|(i, f)| f.map(|f| (i as u16, f))) {
                    for hit in folder.db.keywords(&expression, 2 * depth())?.into_iter().filter(|h| allowed[i as usize].contains(h.asset_id as u32)) {
                        let key = (i, hit.asset_id);
                        if found.get(&key).is_none_or(|old| hit.score > old.score) {
                            extras.snippets.insert(key, hit.snippet);
                            found.insert(key, Ranked { key, item_id: -1, score: hit.score });
                        }
                    }
                }
            }
            if !found.is_empty() {
                lists.push(RankedList { name: "keywords", weight: tuning.keywords, entries: collapse(found.into_values(), depth()) });
            }
        }
        // A query with several parts: each part is searched on its own, and a picture is
        // placed by its mean rank over the parts, so one that shows every part stands above
        // one that shows a single part very well.
        let parts: Vec<&str> = asked.parts.iter().map(|p| p.trim()).filter(|p| !p.is_empty()).take(MAX_PARTS).collect();
        if tuning.parts > 0.0 && parts.len() >= 2 {
            let part_vectors: Vec<Vec<f32>> = parts.iter().map(|p| engine.embed_text(p)).collect::<Result<_>>()?;
            // The pictures worth placing: those any list found, and the best of each part.
            let mut candidates: Vec<RoaringBitmap> = vec![RoaringBitmap::new(); folders.len()];
            let tops: Vec<Vec<Ranked>> = part_vectors.iter().map(|v| merged(&folders, &allowed, "sem", std::slice::from_ref(v), Some(true))).collect();
            for r in lists.iter().flat_map(|l| l.entries.iter()).chain(tops.iter().flatten()) {
                candidates[r.key.0 as usize].insert(r.key.1 as u32);
            }
            let count: usize = candidates.iter().map(|c| c.len() as usize).sum();
            let mut total: HashMap<AssetKey, f32> = HashMap::new();
            for v in &part_vectors {
                let mut ranked: Vec<Ranked> = Vec::new();
                for (i, folder) in folders.iter().enumerate().filter_map(|(i, f)| f.map(|f| (i, f))) {
                    let Some(reader) = folder.sem.as_ref() else { continue };
                    // Room for every candidate's whole picture, whatever its objects score.
                    let items = candidates[i].len() as usize * (smriti_core::MAX_OBJECTS + 1);
                    ranked.extend(reader.search(v, items, Some(&candidates[i])).into_iter().filter(|h| h.obj_idx < 0).map(|h| Ranked { key: (i as u16, h.asset_id), item_id: h.item_id, score: h.score }));
                }
                ranked.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.key.cmp(&b.key)));
                let mut placed: HashMap<AssetKey, f32> = ranked.iter().enumerate().map(|(n, r)| (r.key, (n + 1) as f32)).collect();
                for (i, c) in candidates.iter().enumerate() {
                    for id in c {
                        let key = (i as u16, id as i64);
                        *total.entry(key).or_default() += placed.remove(&key).unwrap_or((count + 1) as f32);
                    }
                }
            }
            let entries = collapse(total.into_iter().map(|(key, sum)| Ranked { key, item_id: -1, score: -sum / parts.len() as f32 }), depth());
            lists.push(RankedList { name: "parts", weight: tuning.parts, entries });
        }
        // Events whose summary has every word of the query. They are shown above the
        // results; with `tuning.event`, their pictures that some other list already found
        // are also moved up a little. An event is no list of its own: a large one would
        // fill it with hundreds of pictures of equal rank.
        let mut events: Vec<EventInfo> = Vec::new();
        let mut in_event: Vec<Ranked> = Vec::new();
        if let Some(expression) = all_words(english.as_deref().unwrap_or(query)) {
            for (i, folder) in folders.iter().enumerate().filter_map(|(i, f)| f.map(|f| (i, f))) {
                for (n, row) in folder.db.event_matches(&expression, EVENTS_SHOWN)?.into_iter().enumerate() {
                    for id in folder.db.event_assets(row.id)? {
                        let key = (i as u16, id);
                        if lists.iter().any(|l| l.entries.iter().any(|r| r.key == key)) {
                            in_event.push(Ranked { key, item_id: -1, score: -(n as f32) });
                            extras.events.insert(key, row.title.clone());
                        }
                    }
                    events.push(event_info(&scopes[i].folder_id, row));
                }
            }
            events.truncate(EVENTS_SHOWN);
        }
        if tuning.event > 0.0 && !in_event.is_empty() {
            lists.push(RankedList { name: "event", weight: tuning.event, entries: collapse(in_event, depth()) });
        }
        let fused = if tuning.by_score { ScoreFusion.fuse(&lists) } else { WeightedRrf::default().fuse(&lists) };
        let mut response = done(hits(scopes, &folders, fused, limit, &extras)?, coverage, started);
        response.english = english;
        response.parts = if tuning.parts > 0.0 && parts.len() >= 2 { parts.iter().map(|p| (*p).to_owned()).collect() } else { Vec::new() };
        response.events = events;
        response.answered_by = asked.pictures.iter().chain(&asked.captions).map(|(space, _)| space.clone()).collect();
        Ok(response)
    }

    /// Why an API embedding space cannot answer a search of these folders, or None when it
    /// can: every folder has it, made with this model, with a vector for every picture.
    /// The reason reads after the space's name.
    pub fn space_problem(&self, scopes: &[Scope], name: &str, model: &str, dim: usize, kind: smriti_core::SpaceKind) -> Result<Option<String>> {
        for scope in scopes {
            let db = IndexDb::open(&scope.index_dir)?;
            let problem = match db.space(name)? {
                None => Some("has not been built in every folder searched"),
                Some((m, d)) if m != model || d != dim => Some("was built with a model this version no longer uses for it"),
                Some(_) if db.vector_count(name)? == 0 || !db.space_waiting(name, kind)?.is_empty() => Some("is not complete in every folder searched"),
                Some(_) if !current_cache(&db, name)?.is_some_and(|p| p.is_file()) => Some("has not been made ready for search"),
                Some(_) => None,
            };
            if let Some(p) = problem {
                return Ok(Some(p.to_owned()));
            }
        }
        Ok(None)
    }

    /// The events of the folders, newest first.
    pub fn events(&self, scopes: &[Scope]) -> Result<Vec<EventInfo>> {
        let mut open = self.open.lock().unwrap();
        let mut all = Vec::new();
        for scope in scopes {
            if !open.contains_key(&scope.folder_id) {
                open.insert(scope.folder_id.clone(), FolderIndex::open(scope)?);
            }
            all.extend(open[&scope.folder_id].db.events()?.into_iter().map(|row| event_info(&scope.folder_id, row)));
        }
        all.sort_by(|a, b| b.start.total_cmp(&a.start));
        Ok(all)
    }

    /// One event, by the key a filter names it with ("<folder id>:<event id>").
    pub fn event(&self, scopes: &[Scope], key: &str) -> Result<Option<EventInfo>> {
        let Some((folder_id, id)) = key.rsplit_once(':').and_then(|(f, id)| Some((f, id.parse::<i64>().ok()?))) else { return Ok(None) };
        let Some(scope) = scopes.iter().find(|s| s.folder_id == folder_id) else { return Ok(None) };
        let mut open = self.open.lock().unwrap();
        if !open.contains_key(&scope.folder_id) {
            open.insert(scope.folder_id.clone(), FolderIndex::open(scope)?);
        }
        Ok(open[&scope.folder_id].db.event(id)?.map(|row| event_info(folder_id, row)))
    }

    /// Search by image. Two signals with opposite strengths are fused: DINOv2 finds the same
    /// object or place, SigLIP 2 the same kind of scene; `scene_weight` (0 to 1) sets their
    /// weights. With a `region`, only that part of the picture is the query.
    pub fn image(&self, engine: &Engine, scopes: &[Scope], picture: &RgbImage, region: Option<[f32; 4]>, scene_weight: f32, limit: usize) -> Result<SearchResponse> {
        self.image_filtered(engine, scopes, picture, region, scene_weight, limit, &Filters::default())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn image_filtered(&self, engine: &Engine, scopes: &[Scope], picture: &RgbImage, region: Option<[f32; 4]>, scene_weight: f32, limit: usize, filters: &Filters) -> Result<SearchResponse> {
        DEPTH.set(limit.max(LIST_LENGTH));
        let started = Instant::now();
        let mut open = self.open.lock().unwrap();
        let (folders, coverage) = self.prepare(&mut open, engine, scopes)?;
        let allowed = allowed(scopes, &folders, filters)?;
        if folders.iter().all(Option::is_none) {
            return Ok(SearchResponse { coverage, ..SearchResponse::default() });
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
            RankedList { name: "object", weight: if same.is_empty() { 0.0 } else { 1.0 - scene_weight }, entries: merged(&folders, &allowed, "inst", &same, None) },
            RankedList { name: "scene", weight: if same.is_empty() { 1.0 } else { scene_weight }, entries: merged(&folders, &allowed, "sem", &[scene], None) },
        ];
        let fused = WeightedRrf::default().fuse(&lists);
        Ok(SearchResponse { hits: hits(scopes, &folders, fused, limit, &Extras::default())?, coverage, took_ms: started.elapsed().as_secs_f64() * 1e3, ..SearchResponse::default() })
    }
}

/// Bengali names of the countries most likely in these folders. GeoNames' table of
/// alternate country names was not fetched (PLAN.md, Phase 1).
fn country_bn(country: &str) -> &'static str {
    match country {
        "Bangladesh" => "বাংলাদেশ",
        "India" => "ভারত",
        "Nepal" => "নেপাল",
        "Bhutan" => "ভুটান",
        "Thailand" => "থাইল্যান্ড",
        "Malaysia" => "মালয়েশিয়া",
        "Singapore" => "সিঙ্গাপুর",
        "Saudi Arabia" => "সৌদি আরব",
        "United States" => "যুক্তরাষ্ট্র",
        "United Kingdom" => "যুক্তরাজ্য",
        _ => "",
    }
}

/// Per folder, the pictures a search may return: those with a file that is still there
/// and, when there are filters, that pass them.
fn allowed(scopes: &[Scope], folders: &[Option<&FolderIndex>], filters: &Filters) -> Result<Vec<RoaringBitmap>> {
    // An event belongs to one folder: nothing of the others passes.
    let event_folder = filters.event.as_deref().and_then(|e| e.rsplit_once(':')).map(|(folder, _)| folder);
    folders
        .iter()
        .zip(scopes)
        .map(|(f, scope)| match f {
            None => Ok(RoaringBitmap::new()),
            Some(_) if event_folder.is_some_and(|id| id != scope.folder_id) => Ok(RoaringBitmap::new()),
            Some(f) => Ok(match f.db.allowed(filters)? {
                Some(ids) => &f.present & &ids.into_iter().collect::<RoaringBitmap>(),
                None => f.present.clone(),
            }),
        })
        .collect()
}

/// The objects in a query picture, for choosing one of them as the query.
pub fn objects_in(engine: &Engine, picture: &RgbImage) -> Result<Vec<Detection>> {
    Ok(select_objects(engine.detect(Priority::Search, prep::detector(picture))?, smriti_core::MAX_OBJECTS))
}

/// One list over every folder: the hits of each query vector in each folder, merged by
/// score and reduced to the best item of each picture.
/// `whole`: only whole pictures (true), only objects (false), or both (None).
fn merged(folders: &[Option<&FolderIndex>], allowed: &[RoaringBitmap], space: &str, queries: &[Vec<f32>], whole: Option<bool>) -> Vec<Ranked> {
    let all = folders.iter().enumerate().filter_map(|(i, f)| f.map(|f| (i as u16, f))).flat_map(|(i, f)| queries.iter().flat_map(move |q| f.list(space, i, q, &allowed[i as usize])));
    collapse(all.filter(|(is_whole, _)| whole.is_none_or(|w| w == *is_whole)).map(|(_, r)| r), depth())
}

/// The top of the fused ranking with everything a result tile shows.
fn hits(scopes: &[Scope], folders: &[Option<&FolderIndex>], fused: Vec<Fused>, limit: usize, extras: &Extras) -> Result<Vec<SearchHit>> {
    let (pointers, snippets) = (extras.pointers, &extras.snippets);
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
            why: f.why.iter().map(|r| WhyMatched { list: r.list.to_owned(), rank: r.rank, score: r.score, object: object_of(r.item_id).map(|i| i.class_name), snippet: match r.list { "keywords" => snippets.get(&f.key).cloned(), "event" => extras.events.get(&f.key).cloned(), _ => None } }).collect(),
            caption: text.caption,
            text: text.ocr_text,
            text_model: text.text_model,
            event_id: info.event_id.map(|id| id as u32),
        });
    }
    Ok(out)
}
