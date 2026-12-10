//! Commands that search: one query, the gold set, and timings.
use crate::models;
use anyhow::{Context, Result};
use smriti_core::{FileKind, Profile, SearchResponse};
use smriti_inference::Engine;
use smriti_search::{Asked, English, Scope, Searcher, Tuning};
use smriti_store::AppStore;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

pub(crate) fn scopes(store: &AppStore, ids: &str) -> Result<Vec<Scope>> {
    ids.split(',').map(|id| Ok(Scope { folder_id: store.folder(id)?.id, index_dir: store.index_dir(id) })).collect()
}

pub fn picture(path: &Path) -> Result<image::RgbImage> {
    let kind = FileKind::of(path.extension().and_then(|e| e.to_str()).unwrap_or(""));
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    smriti_pipeline::decode::upright(&bytes, path, kind).map_err(|e| match e {
        smriti_pipeline::decode::DecodeError::CodecMissing => anyhow::anyhow!("this PC lacks the codec for {}", path.display()),
        smriti_pipeline::decode::DecodeError::Failed(m) => anyhow::anyhow!("{}: {m}", path.display()),
    })
}

fn show(r: &SearchResponse) {
    for c in &r.coverage {
        match &c.excluded {
            Some(why) => println!("folder {} left out: {why}", c.folder_id),
            None => println!("folder {}: {} of {} pictures searchable, {} with objects", c.folder_id, c.embedded, c.total, c.with_objects),
        }
    }
    println!("{:.0} ms", r.took_ms);
    if let Some(e) = &r.english {
        println!("also searched in English as: {e}");
    }
    if !r.parts.is_empty() {
        println!("parts searched on their own: {}", r.parts.join(" | "));
    }
    for e in &r.events {
        println!("event: {} ({})", e.title, e.summary);
    }
    for (i, h) in r.hits.iter().enumerate() {
        let why: Vec<String> = h.why.iter().map(|w| format!("{} #{} {:.3}{}", w.list, w.rank, w.score, w.object.as_ref().map(|o| format!(" ({o})")).unwrap_or_default())).collect();
        println!("{:>3}  {:.4}  {}  [{}]{}", i + 1, h.score, h.rel_path, why.join("; "), h.bbox.as_ref().map(|b| format!("  box {:.2},{:.2},{:.2},{:.2}", b[0], b[1], b[2], b[3])).unwrap_or_default());
        if let Some(s) = h.why.iter().find_map(|w| w.snippet.as_ref()) {
            println!("       matched: {}", s.replace('\u{2}', "[").replace('\u{3}', "]").replace('\n', " "));
        }
        if i < 5 && let Some(c) = &h.caption {
            println!("       caption: {c}");
        }
    }
}

/// A query with its parts given by hand ("a | b | c"), as a language model would split it.
pub fn text_parts(profile: Profile, use_gpu: bool, ids: &str, query: &str, parts: &str, limit: usize) -> Result<()> {
    let engine = models::engine(profile, use_gpu)?;
    let store = AppStore::open(&smriti_platform::data_dir()?)?;
    let asked = Asked { parts: parts.split('|').map(|p| p.trim().to_owned()).collect(), ..Asked::default() };
    show(&Searcher::default().text_asked(&engine, &scopes(&store, ids)?, query, limit, &Tuning::default(), &Default::default(), &asked)?);
    Ok(())
}

/// Bengali text to English with the model on this PC, one line per argument.
pub fn translate(profile: Profile, use_gpu: bool, texts: &[String]) -> Result<()> {
    let engine = models::engine(profile, use_gpu)?;
    engine.translate("সৈকত")?;
    for text in texts {
        let t = Instant::now();
        let english = engine.translate(text)?;
        println!("{:>5.0} ms  {text}  =>  {english}", t.elapsed().as_secs_f64() * 1e3);
    }
    Ok(())
}

/// A folder's events, newest first.
pub fn events(ids: &str) -> Result<()> {
    let store = AppStore::open(&smriti_platform::data_dir()?)?;
    let found = Searcher::default().events(&scopes(&store, ids)?)?;
    for e in &found {
        println!("{:>8}  {}\n          {}", e.event_id, e.title, e.summary);
    }
    println!("{} events", found.len());
    Ok(())
}

pub(crate) fn gold_lines(gold: &Path) -> Result<Vec<Vec<String>>> {
    Ok(std::fs::read_to_string(gold)?.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()).map(|l| l.split('\t').map(str::to_owned).collect()).collect())
}

/// The gold set's Bengali queries with and without their English version, and the English
/// queries as the yardstick.
pub fn eval_english(profile: Profile, use_gpu: bool, id: &str, gold: &Path) -> Result<()> {
    let engine = models::engine(profile, use_gpu)?;
    let store = AppStore::open(&smriti_platform::data_dir()?)?;
    let scope = scopes(&store, id)?;
    let searcher = Searcher::default();
    let gold = gold_lines(gold)?;
    println!("{:<52} {:>7} {:>8} {:>6} {:>10}", "", "first", "in 10", "MRR", "median");
    let run = |name: &str, column: usize, english: English, show_misses: bool| -> Result<()> {
        let mut score = Score::default();
        let mut misses = Vec::new();
        let mut times = Vec::new();
        for cols in &gold {
            anyhow::ensure!(cols.len() == 4, "a gold line needs four columns");
            let targets: Vec<&str> = cols[1].split(',').collect();
            let r = searcher.text_with(&engine, &scope, &cols[column], 100, &Tuning { english, ..Tuning::default() })?;
            let rank = r.hits.iter().position(|h| targets.contains(&stem(&h.rel_path))).map(|p| p + 1);
            score.add(rank);
            times.push(r.took_ms);
            if rank != Some(1) && show_misses {
                misses.push(format!("    {} => {} -> {}", cols[column], r.english.unwrap_or_default(), rank.map_or("not found".to_owned(), |r| format!("place {r}"))));
            }
        }
        let n = score.queries.max(1) as f64;
        times.sort_by(|a, b| a.total_cmp(b));
        println!("{name:<52} {:>3}/{:<3} {:>8.2} {:>6.3} {:>7.0} ms", score.top1, score.queries, score.top10 as f64 / n, score.reciprocal / n, times[times.len() / 2]);
        if !misses.is_empty() {
            println!("{}", misses.join("\n"));
        }
        Ok(())
    };
    run("English, as written", 2, English::Off, false)?;
    run("Bengali, as typed", 3, English::Off, false)?;
    run("Bengali, English version against the pictures", 3, English::Words, false)?;
    run("Bengali, English version against all three lists", 3, English::All, true)?;
    Ok(())
}

/// A check of everything an API embedding space goes through here except the API itself:
/// the folder's own picture vectors are copied into a space called "selfcheck", which is
/// then searched the way an API space is. Every query must get the ranking the local space
/// gives. The space is deleted afterwards.
pub fn space_check(profile: Profile, use_gpu: bool, id: &str, gold: &Path) -> Result<()> {
    const NAME: &str = "selfcheck";
    let engine = models::engine(profile, use_gpu)?;
    let store = AppStore::open(&smriti_platform::data_dir()?)?;
    let scope = scopes(&store, id)?;
    anyhow::ensure!(scope.len() == 1, "one folder at a time");
    let dir = &scope[0].index_dir;
    let dim = {
        let _lock = smriti_store::WriterLock::acquire(dir)?;
        let mut ix = smriti_store::IndexDb::open(dir)?;
        ix.delete_space(NAME)?;
        let (model, dim) = ix.space("sem")?.context("the folder has no picture vectors")?;
        ix.create_space(NAME, &model, dim, smriti_core::SpaceKind::Pictures)?;
        let mut rows = Vec::new();
        for (asset_id, _) in ix.space_waiting(NAME, smriti_core::SpaceKind::Pictures)? {
            if let Some(v) = ix.whole_item_id(asset_id)?.map(|item| ix.vector("sem", item)).transpose()?.flatten() {
                rows.push((asset_id, v));
            }
        }
        ix.add_space_vectors(NAME, &rows)?;
        smriti_store::ensure_cache(&ix, NAME, dim)?;
        println!("{} vectors copied into the space \"{NAME}\" ({} of {dim} numbers)", rows.len(), model);
        dim
    };
    let searcher = Searcher::default();
    let model = smriti_store::IndexDb::open(dir)?.space(NAME)?.context("the space was just made")?.0;
    let problem = searcher.space_problem(&scope, NAME, &model, dim, smriti_core::SpaceKind::Pictures)?;
    println!("usable: {}", problem.as_deref().map_or("yes".to_owned(), |p| format!("no, it {p}")));
    println!("with another model: {}", searcher.space_problem(&scope, NAME, "another-model", dim, smriti_core::SpaceKind::Pictures)?.unwrap_or_default());
    println!("a space that was never built: {}", searcher.space_problem(&scope, "never-built", &model, dim, smriti_core::SpaceKind::Pictures)?.unwrap_or_default());
    // Pictures only, in English only: one list, so the two rankings can be compared.
    let tuning = Tuning { caption: 0.0, keywords: 0.0, english: English::Off, ..Tuning::default() };
    let (mut same, mut queries) = (0, 0);
    for cols in gold_lines(gold)? {
        for query in &cols[2..4] {
            let local = searcher.text_with(&engine, &scope, query, 20, &tuning)?;
            let asked = Asked { pictures: Some((NAME.to_owned(), engine.embed_text(query)?)), ..Asked::default() };
            let through = searcher.text_asked(&engine, &scope, query, 20, &tuning, &smriti_core::Filters::default(), &asked)?;
            anyhow::ensure!(through.answered_by == [NAME], "the space did not answer");
            queries += 1;
            same += usize::from(local.hits.iter().map(|h| h.asset_id).eq(through.hits.iter().map(|h| h.asset_id)));
        }
    }
    println!("{same} of {queries} queries: the same 20 pictures in the same order as the local space");
    drop(searcher);
    let _lock = smriti_store::WriterLock::acquire(dir)?;
    smriti_store::IndexDb::open(dir)?.delete_space(NAME)?;
    for file in std::fs::read_dir(dir.join("cache"))?.flatten().filter(|f| f.file_name().to_string_lossy().starts_with("selfcheck.")) {
        std::fs::remove_file(file.path())?;
    }
    println!("the space \"{NAME}\" is deleted");
    anyhow::ensure!(problem.is_none() && same == queries, "the check failed");
    Ok(())
}

/// The gold set's text queries answered by the models on this PC and by each API embedding
/// space the folder has complete. This sends every query of the gold set to the space's
/// API, with the key saved in the app; the cost is printed and is not entered in the
/// app's ledger.
pub fn eval_spaces(profile: Profile, use_gpu: bool, id: &str, gold: &Path) -> Result<()> {
    use smriti_core::SpaceKind;
    use smriti_core::roles::{JointEncoder, TextEncoder};
    use std::sync::{Arc, Mutex};
    let engine = models::engine(profile, use_gpu)?;
    let store = AppStore::open(&smriti_platform::data_dir()?)?;
    let scope = scopes(&store, id)?;
    let searcher = Searcher::default();
    let gold = gold_lines(gold)?;
    let spent = Arc::new(Mutex::new(0.0f64));
    let paid = spent.clone();
    let router = smriti_providers::Router {
        engines: Default::default(),
        send_query_text: true,
        keys: Arc::new(smriti_providers::CredentialStore::new()),
        transport: Arc::new(smriti_providers::Http::default()),
        sink: Arc::new(move |_, _, usage| *paid.lock().unwrap() += usage.cost_usd),
    };
    println!("{:<62} {:>7} {:>8} {:>6} {:>10}", "", "first", "in 10", "MRR", "median");
    let run = |name: &str, column: usize, space: Option<&smriti_providers::spaces::SpaceInfo>| -> Result<()> {
        let api = space.map(|s| router.space(s.id, smriti_providers::Consent::Sample, smriti_providers::Policy::SEARCH)).transpose()?;
        let mut score = Score::default();
        let mut times = Vec::new();
        for cols in &gold {
            anyhow::ensure!(cols.len() == 4, "a gold line needs four columns");
            let targets: Vec<&str> = cols[1].split(',').collect();
            let query = cols[column].as_str();
            let started = Instant::now();
            let mut asked = Asked::default();
            match (space, &api) {
                (Some(s), Some(api)) if s.kind == SpaceKind::Pictures => asked.pictures = JointEncoder::embed_text(api, &[query])?.pop().map(|v| (s.id.to_owned(), v)),
                (Some(s), Some(api)) => asked.captions = Some((s.id.to_owned(), TextEncoder::embed_query(api, query)?)),
                _ => {}
            }
            let r = searcher.text_asked(&engine, &scope, query, 100, &Tuning::default(), &smriti_core::Filters::default(), &asked)?;
            score.add(r.hits.iter().position(|h| targets.contains(&stem(&h.rel_path))).map(|p| p + 1));
            times.push(started.elapsed().as_secs_f64() * 1e3);
        }
        let n = score.queries.max(1) as f64;
        times.sort_by(|a, b| a.total_cmp(b));
        println!("{name:<62} {:>3}/{:<3} {:>8.2} {:>6.3} {:>7.0} ms", score.top1, score.queries, score.top10 as f64 / n, score.reciprocal / n, times[times.len() / 2]);
        Ok(())
    };
    for (language, column) in [("English", 2), ("Bengali", 3)] {
        run(&format!("{language}, the models on this PC"), column, None)?;
        for s in smriti_providers::spaces::SPACES {
            match searcher.space_problem(&scope, s.id, s.model, s.dim, s.kind)? {
                Some(problem) => println!("{language}, {}: left out, it {problem}", s.label),
                None => {
                    if let Err(e) = run(&format!("{language}, {}", s.label), column, Some(s)) {
                        println!("{language}, {}: {e:#}", s.label);
                    }
                }
            }
        }
    }
    println!("sent to APIs for about ${:.4}", *spent.lock().unwrap());
    Ok(())
}

/// The API embedding spaces a folder has.
pub fn spaces(id: &str) -> Result<()> {
    let store = AppStore::open(&smriti_platform::data_dir()?)?;
    for scope in scopes(&store, id)? {
        let ix = smriti_store::IndexDb::open(&scope.index_dir)?;
        let rows = ix.api_spaces()?;
        if rows.is_empty() {
            println!("{}: no API embedding space", scope.folder_id);
        }
        for r in rows {
            let waiting = smriti_core::SpaceKind::parse(&r.kind).map(|k| ix.space_waiting(&r.name, k).map(|w| w.len())).transpose()?;
            println!("{}: {} ({}, {} numbers, {}): {} vectors, {} waiting", scope.folder_id, r.name, r.model, r.dim, r.kind, r.count, waiting.map_or("?".to_owned(), |w| w.to_string()));
        }
    }
    Ok(())
}

/// Compound queries, each with its parts written by hand as a language model would split
/// it: targets <tab> query <tab> part | part | part. With and without the parts.
pub fn eval_parts(profile: Profile, use_gpu: bool, id: &str, gold: &Path) -> Result<()> {
    let engine = models::engine(profile, use_gpu)?;
    let store = AppStore::open(&smriti_platform::data_dir()?)?;
    let scope = scopes(&store, id)?;
    let searcher = Searcher::default();
    let gold = gold_lines(gold)?;
    for weight in [0.0f32, 0.5, 1.0, 2.0] {
        let mut score = Score::default();
        let mut places = Vec::new();
        for cols in &gold {
            anyhow::ensure!(cols.len() == 3, "a compound line needs three columns");
            let targets: Vec<&str> = cols[0].split(',').collect();
            let asked = Asked { parts: cols[2].split('|').map(|p| p.trim().to_owned()).collect(), ..Asked::default() };
            let r = searcher.text_asked(&engine, &scope, &cols[1], 100, &Tuning { parts: weight, ..Tuning::default() }, &Default::default(), &asked)?;
            let rank = r.hits.iter().position(|h| targets.contains(&stem(&h.rel_path))).map(|p| p + 1);
            score.add(rank);
            places.push(rank.map_or("-".to_owned(), |r| r.to_string()));
        }
        println!("parts weight {weight:<4} {}   places: {}", score.line(), places.join(" "));
    }
    Ok(())
}

pub fn text(profile: Profile, use_gpu: bool, ids: &str, query: &str, limit: usize) -> Result<()> {
    let engine = models::engine(profile, use_gpu)?;
    let store = AppStore::open(&smriti_platform::data_dir()?)?;
    let (searcher, scope) = (Searcher::default(), scopes(&store, ids)?);
    // As the app reads it: the rules take the dates, places, cameras and kinds out.
    let parsed = searcher.read(&scope, query, Default::default())?;
    let (filters, chips) = smriti_core::query::combine(&parsed, &Default::default());
    if !chips.is_empty() {
        println!("looking for: {:?}   filters: {}", parsed.visual_query, chips.iter().map(|c| format!("{} = {}", c.field, c.label)).collect::<Vec<_>>().join(", "));
    }
    show(&searcher.text_filtered(&engine, &scope, &parsed.visual_query, limit, &Tuning::default(), &filters)?);
    Ok(())
}

pub fn similar(profile: Profile, use_gpu: bool, ids: &str, path: &Path, scene_weight: f32, region: Option<[f32; 4]>, limit: usize) -> Result<()> {
    let engine = models::engine(profile, use_gpu)?;
    let store = AppStore::open(&smriti_platform::data_dir()?)?;
    let img = picture(path)?;
    for d in smriti_search::objects_in(&engine, &img)? {
        println!("object in the query: {} {:.2} at {:.2},{:.2},{:.2},{:.2}", d.class_name, d.score, d.bbox[0], d.bbox[1], d.bbox[2], d.bbox[3]);
    }
    show(&Searcher::default().image(&engine, &scopes(&store, ids)?, &img, region, scene_weight, limit)?);
    Ok(())
}

pub(crate) fn stem(rel_path: &str) -> &str {
    let name = rel_path.rsplit('/').next().unwrap_or(rel_path);
    name.rsplit_once('.').map_or(name, |(s, _)| s)
}

#[derive(Default)]
pub(crate) struct Score {
    pub queries: u32,
    pub top1: u32,
    pub top10: u32,
    pub reciprocal: f64,
}

impl Score {
    pub fn add(&mut self, rank: Option<usize>) {
        self.queries += 1;
        if let Some(r) = rank {
            self.top1 += (r == 1) as u32;
            self.top10 += (r <= 10) as u32;
            self.reciprocal += 1.0 / r as f64;
        }
    }

    fn line(&self) -> String {
        let n = self.queries.max(1) as f64;
        format!("{:>3} queries   top result right {:>3}   recall@10 {:.2}   MRR {:.2}", self.queries, self.top1, self.top10 as f64 / n, self.reciprocal / n)
    }
}

/// Run the gold set: for each query, the place of the first right picture. Then search by
/// image: every picture as the query must find itself first, and so must a smaller,
/// recompressed copy of it.
pub fn eval(profile: Profile, use_gpu: bool, id: &str, gold: &Path) -> Result<()> {
    let engine = models::engine(profile, use_gpu)?;
    let store = AppStore::open(&smriti_platform::data_dir()?)?;
    let folder = store.folder(id)?;
    let scope = scopes(&store, id)?;
    let searcher = Searcher::default();
    let mut scores: BTreeMap<(String, &str), Score> = BTreeMap::new();
    let mut misses = Vec::new();
    let mut times = Vec::new();
    for line in std::fs::read_to_string(gold)?.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
        let cols: Vec<&str> = line.split('\t').collect();
        anyhow::ensure!(cols.len() == 4, "a gold line needs four columns: {line}");
        let targets: Vec<&str> = cols[1].split(',').collect();
        for (language, query) in [("English", cols[2]), ("Bengali", cols[3])] {
            let r = searcher.text(&engine, &scope, query, 100)?;
            times.push(r.took_ms);
            let rank = r.hits.iter().position(|h| targets.contains(&stem(&h.rel_path))).map(|p| p + 1);
            scores.entry((cols[0].to_owned(), language)).or_default().add(rank);
            scores.entry(("all".to_owned(), language)).or_default().add(rank);
            if rank != Some(1) {
                misses.push(format!("  {language}: {query} -> {}", rank.map_or("not found".to_owned(), |r| format!("place {r}"))));
            }
        }
    }
    println!("Search by text ({} profile)", profile.name());
    for ((kind, language), s) in &scores {
        println!("  {kind:<7} {language:<8} {}", s.line());
    }
    times.sort_by(|a, b| a.total_cmp(b));
    println!("  median query time {:.0} ms (the first includes loading the model)", times[times.len() / 2]);
    println!("Queries whose right picture was not first:\n{}", misses.join("\n"));

    let ix = smriti_store::IndexDb::open(&store.index_dir(id))?;
    let (mut own, mut copy) = (Score::default(), Score::default());
    for item in ix.gallery(0, 1000)?.items {
        let img = picture(&Path::new(&folder.path).join(&item.rel_path))?;
        let place = |r: SearchResponse| r.hits.iter().position(|h| h.asset_id == item.asset_id).map(|p| p + 1);
        own.add(place(searcher.image(&engine, &scope, &img, None, 0.5, 20)?));
        // A copy at 60 % of the size, saved as a JPEG of middling quality.
        let small = image::imageops::resize(&img, (img.width() * 3 / 5).max(1), (img.height() * 3 / 5).max(1), image::imageops::FilterType::Triangle);
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 70).encode_image(&small)?;
        let again = image::load_from_memory(&jpeg)?.to_rgb8();
        copy.add(place(searcher.image(&engine, &scope, &again, None, 0.5, 20)?));
    }
    println!("Search by image\n  the picture itself        {}\n  a smaller, recompressed copy {}", own.line(), copy.line());
    Ok(())
}

/// The gold set's text queries under each way of combining the three lists: the picture
/// match alone, with the captions, with the keywords, and all three, by rank and by score.
/// One line per combination; the choice of fusion and weights is made from this table.
pub fn eval_text(profile: Profile, use_gpu: bool, id: &str, gold: &Path) -> Result<()> {
    let engine = models::engine(profile, use_gpu)?;
    let store = AppStore::open(&smriti_platform::data_dir()?)?;
    let scope = scopes(&store, id)?;
    let searcher = Searcher::default();
    let gold: Vec<Vec<String>> = std::fs::read_to_string(gold)?.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()).map(|l| l.split('\t').map(str::to_owned).collect()).collect();
    let mut rows: Vec<(String, Tuning)> = vec![("pictures alone".into(), Tuning { by_score: false, words: 1.0, caption: 0.0, keywords: 0.0, ..Tuning::default() })];
    for by_score in [false, true] {
        let how = if by_score { "score" } else { "rank" };
        for (caption, keywords) in [(0.5, 0.0), (1.0, 0.0), (0.0, 0.5), (0.0, 1.0), (0.3, 0.3), (0.5, 0.5), (1.0, 0.5), (0.5, 1.0), (1.0, 1.0)] {
            rows.push((format!("{how}: captions {caption} keywords {keywords}"), Tuning { by_score, words: 1.0, caption, keywords, ..Tuning::default() }));
        }
    }
    rows.push(("captions alone".into(), Tuning { by_score: false, words: 0.0, caption: 1.0, keywords: 0.0, ..Tuning::default() }));
    rows.push(("keywords alone".into(), Tuning { by_score: false, words: 0.0, caption: 0.0, keywords: 1.0, ..Tuning::default() }));
    println!("{:<36} {:^26} {:^26} {:^17}", "", "English", "Bengali", "text queries");
    println!("{:<36} {:>7} {:>9} {:>6}   {:>7} {:>9} {:>6}   {:>7} {:>7}", "lists", "first", "in 10", "MRR", "first", "in 10", "MRR", "En first", "Bn first");
    for (name, tuning) in &rows {
        let mut scores: BTreeMap<(&str, bool), Score> = BTreeMap::new();
        for cols in &gold {
            anyhow::ensure!(cols.len() == 4, "a gold line needs four columns");
            let targets: Vec<&str> = cols[1].split(',').collect();
            for (bengali, query) in [(false, &cols[2]), (true, &cols[3])] {
                let r = searcher.text_with(&engine, &scope, query, 100, tuning)?;
                let rank = r.hits.iter().position(|h| targets.contains(&stem(&h.rel_path))).map(|p| p + 1);
                scores.entry(("all", bengali)).or_default().add(rank);
                if cols[0] == "text" {
                    scores.entry(("text", bengali)).or_default().add(rank);
                }
            }
        }
        let cell = |kind: &str, bengali: bool| scores.get(&(kind, bengali)).map(|s| (s.top1, s.queries, s.top10 as f64 / s.queries.max(1) as f64, s.reciprocal / s.queries.max(1) as f64)).unwrap_or_default();
        let (e, b, te, tb) = (cell("all", false), cell("all", true), cell("text", false), cell("text", true));
        println!("{name:<36} {:>3}/{:<3} {:>9.2} {:>6.3}   {:>3}/{:<3} {:>9.2} {:>6.3}   {:>4}/{:<3} {:>4}/{:<3}", e.0, e.1, e.2, e.3, b.0, b.1, b.2, b.3, te.0, te.1, tb.0, tb.1);
    }
    Ok(())
}

/// Time a text query and an image query over a folder, model time apart from search time.
pub fn bench(profile: Profile, use_gpu: bool, ids: &str) -> Result<()> {
    let engine: Engine = models::engine(profile, use_gpu)?;
    let store = AppStore::open(&smriti_platform::data_dir()?)?;
    let scope = scopes(&store, ids)?;
    let searcher = Searcher::default();
    let t = Instant::now();
    let first = searcher.text(&engine, &scope, "a red car on a street", 20)?;
    println!("first text query, with model load and file mapping: {:.1} s", t.elapsed().as_secs_f64());
    for c in &first.coverage {
        println!("folder {}: {} of {} pictures searchable, {} with objects{}", c.folder_id, c.embedded, c.total, c.with_objects, c.excluded.as_ref().map(|e| format!(" (left out: {e})")).unwrap_or_default());
    }
    let mut times: Vec<f64> = ["a dog on a beach", "সৈকতে একটি কুকুর", "people at a wedding", "a mountain at sunrise", "a plate of food", "a child with a bicycle", "নদীর ধারে নৌকা", "a street at night"].iter().map(|q| searcher.text(&engine, &scope, q, 20).map(|r| r.took_ms)).collect::<Result<_>>()?;
    times.sort_by(|a, b| a.total_cmp(b));
    println!("text query: median {:.0} ms, slowest {:.0} ms (query encoder included)", times[times.len() / 2], times[times.len() - 1]);
    let t = Instant::now();
    let vector = engine.embed_text("a dog on a beach")?;
    println!("  of which the query encoder: {:.0} ms ({} numbers)", t.elapsed().as_secs_f64() * 1e3, vector.len());
    let img = image::RgbImage::from_raw(512, 512, smriti_inference::prep::test_picture(512)).context("test picture")?;
    searcher.image(&engine, &scope, &img, None, 0.5, 20)?;
    let mut times: Vec<f64> = (0..5).map(|_| searcher.image(&engine, &scope, &img, None, 0.5, 20).map(|r| r.took_ms)).collect::<Result<_>>()?;
    times.sort_by(|a, b| a.total_cmp(b));
    println!("image query: median {:.0} ms (models included)", times[times.len() / 2]);
    Ok(())
}

/// Time the exact search alone on made-up vectors: `pictures` pictures with `per_picture`
/// vectors each, as a real folder of that size would have. Nothing is read from an index.
pub fn bench_vectors(pictures: usize, per_picture: usize, dim: usize) -> Result<()> {
    use smriti_store::{VecReader, VecWriter, VectorIndex};
    let dir = std::env::temp_dir().join(format!("smriti-bench-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("bench.vec");
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut unit = |dim: usize| {
        let mut v: Vec<f32> = (0..dim)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect();
        smriti_inference::normalise(&mut v);
        v
    };
    let t = Instant::now();
    {
        smriti_store::create_empty(&path, dim)?;
        let mut writer = VecWriter::open(&path, dim)?;
        let mut id = 0i64;
        for asset in 0..pictures as i64 {
            for n in 0..per_picture as i32 {
                id += 1;
                writer.append(id, asset + 1, n - 1, &unit(dim))?;
            }
        }
    }
    let size = std::fs::metadata(&path)?.len();
    println!("{} vectors of {dim} numbers: file {:.0} MB, written in {:.1} s", pictures * per_picture, size as f64 / 1e6, t.elapsed().as_secs_f64());
    let t = Instant::now();
    let reader = VecReader::open(&path)?;
    println!("opened and mapped in {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    let allowed: roaring::RoaringBitmap = (1..=pictures as u32).collect();
    let mut times = Vec::new();
    for i in 0..12 {
        let q = unit(dim);
        let t = Instant::now();
        let hits = reader.search(&q, 400, Some(&allowed));
        times.push(t.elapsed().as_secs_f64() * 1e3);
        anyhow::ensure!(hits.len() == 400, "search returned {} hits", hits.len());
        if i == 0 {
            println!("first search (pages read from disk): {:.0} ms", times[0]);
        }
    }
    let mut warm = times[1..].to_vec();
    warm.sort_by(|a, b| a.total_cmp(b));
    println!("later searches: median {:.0} ms, slowest {:.0} ms", warm[warm.len() / 2], warm[warm.len() - 1]);
    drop(reader);
    std::fs::remove_dir_all(&dir).ok();
    Ok(())
}
