//! Measurements for tuning (Phase 8): what the defaults are decided from. Nothing here
//! changes an index or a setting; each command prints a table for docs/TUNING_RESULTS.md.
use crate::models;
use crate::search::{Score, gold_lines, scopes, stem};
use anyhow::{Context, Result};
use smriti_core::Profile;
use smriti_search::{Searcher, Tuning};
use smriti_store::{AppStore, IndexDb};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

/// The gold set's text queries under a grid of weights for the caption and keyword lists
/// (the picture list has weight 1), and with the objects' vectors let into the picture
/// list. One line per setting: how often the right picture is first, per language and per
/// type of query.
/// With `floors` (the file of queries about things no picture shows), the grid is of the
/// lowest scores let into the picture and caption lists instead; `short` leaves the grid
/// out and prints the defaults beside no floors and the picture list alone.
pub fn eval_weights(profile: Profile, use_gpu: bool, ids: &str, gold: &Path, floors: Option<&Path>, short: bool) -> Result<()> {
    let engine = models::engine(profile, use_gpu)?;
    let store = AppStore::open(&smriti_platform::data_dir()?)?;
    let scope = scopes(&store, ids)?;
    let searcher = Searcher::default();
    let gold = gold_lines(gold)?;
    let steps = [0.0, 0.15, 0.3, 0.5, 1.0];
    let mut rows: Vec<(String, Tuning)> = Vec::new();
    for caption in steps {
        for keywords in steps {
            rows.push((format!("captions {caption:<4} keywords {keywords:<4}"), Tuning { caption, keywords, words_min: Some(f32::MIN), caption_min: f32::MIN, ..Tuning::default() }));
        }
    }
    if floors.is_some() {
        // The lowest scores let into the picture list and the caption list, at the default weights.
        rows.clear();
        rows.push(("no floors".into(), Tuning { words_min: Some(f32::MIN), caption_min: f32::MIN, ..Tuning::default() }));
        rows.push(("the defaults".into(), Tuning::default()));
        rows.push(("pictures alone".into(), Tuning { caption: 0.0, keywords: 0.0, words_min: Some(f32::MIN), ..Tuning::default() }));
        for words_min in if short { Vec::new() } else { vec![f32::MIN, 0.02, 0.04] } {
            for caption_min in [f32::MIN, 0.5, 0.55, 0.6] {
                if words_min > 0.0 || caption_min > 0.0 {
                    rows.push((format!("pictures {:<4} captions {:<4}", words_min.max(0.0), caption_min.max(0.0)), Tuning { words_min: Some(words_min), caption_min, ..Tuning::default() }));
                }
            }
        }
    }
    let absent: Vec<Vec<String>> = match floors {
        Some(path) => std::fs::read_to_string(path)?.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()).map(|l| l.split('\t').map(str::to_owned).collect()).collect(),
        None => Vec::new(),
    };
    rows.push(("default, objects in the list".into(), Tuning { objects: true, ..Tuning::default() }));
    rows.push(("pictures alone, with objects".into(), Tuning { objects: true, caption: 0.0, keywords: 0.0, ..Tuning::default() }));
    rows.push(("default, fused by score".into(), Tuning { by_score: true, ..Tuning::default() }));
    if floors.is_some() {
        rows.truncate(rows.len() - 3);
    }
    println!("{} profile, folders {ids}", profile.name());
    println!("{:<30} {:>9} {:>6} {:>9} {:>6}   {:>6} {:>6} {:>6} {:>6}", "weights (pictures 1)", "En first", "MRR", "Bn first", "MRR", "scene", "object", "text", "kind");
    for (name, tuning) in &rows {
        let mut by_language: BTreeMap<bool, Score> = BTreeMap::new();
        let mut by_type: BTreeMap<String, Score> = BTreeMap::new();
        for cols in &gold {
            let targets: Vec<&str> = cols[1].split(',').collect();
            for (bengali, query) in [(false, &cols[2]), (true, &cols[3])] {
                let r = searcher.text_with(&engine, &scope, query, 100, tuning)?;
                let rank = r.hits.iter().position(|h| targets.contains(&stem(&h.rel_path))).map(|p| p + 1);
                by_language.entry(bengali).or_default().add(rank);
                by_type.entry(cols[0].clone()).or_default().add(rank);
            }
        }
        let cell = |s: Option<&Score>| s.map_or(String::new(), |s| format!("{}/{}", s.top1, s.queries));
        let mrr = |s: Option<&Score>| s.map_or(0.0, |s| s.reciprocal / s.queries.max(1) as f64);
        // For queries about things no picture shows: how many pictures still come back.
        let mut returned = 0;
        for query in absent.iter().flatten() {
            returned += searcher.text_with(&engine, &scope, query, 100, tuning)?.hits.len();
        }
        let shown = if absent.is_empty() { String::new() } else { format!("   {:.1} pictures for an absent query", returned as f64 / absent.iter().flatten().count().max(1) as f64) };
        println!(
            "{name:<30} {:>9} {:>6.3} {:>9} {:>6.3}   {:>6} {:>6} {:>6} {:>6}{shown}",
            cell(by_language.get(&false)),
            mrr(by_language.get(&false)),
            cell(by_language.get(&true)),
            mrr(by_language.get(&true)),
            cell(by_type.get("scene")),
            cell(by_type.get("object")),
            cell(by_type.get("text")),
            cell(by_type.get("kind"))
        );
    }
    Ok(())
}

fn spread(name: &str, values: &mut [f32]) {
    if values.is_empty() {
        println!("    {name:<34} none");
        return;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let at = |p: f64| values[((values.len() - 1) as f64 * p).round() as usize];
    println!("    {name:<34} {:>5} values   lowest {:.3}   10% {:.3}   median {:.3}   90% {:.3}   99% {:.3}   highest {:.3}", values.len(), values[0], at(0.1), at(0.5), at(0.9), at(0.99), values[values.len() - 1]);
}

/// The similarity scores behind the gold set's results, per list and language: of the
/// pictures that answer a query, of all the others, and of the best picture for queries
/// about things no picture shows (`absent`, one query a line, English then Bengali after a
/// tab). A cut-off for a list is a score that keeps the first group and drops most of the
/// rest.
pub fn eval_scores(profile: Profile, use_gpu: bool, ids: &str, gold: &Path, absent: &Path) -> Result<()> {
    let engine = models::engine(profile, use_gpu)?;
    let store = AppStore::open(&smriti_platform::data_dir()?)?;
    let scope = scopes(&store, ids)?;
    let searcher = Searcher::default();
    let gold = gold_lines(gold)?;
    // English words go to the pictures either way, so a Bengali query is scored as typed.
    let tuning = Tuning { english: smriti_search::English::Off, words_min: Some(f32::MIN), caption_min: f32::MIN, ..Tuning::default() };
    println!("{} profile, folders {ids}. Scores are cosine similarities.", profile.name());
    for (bengali, language) in [(false, "English"), (true, "Bengali")] {
        for list in ["words", "caption"] {
            let (mut right, mut best_right, mut wrong, mut best_wrong) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for cols in &gold {
                let targets: Vec<&str> = cols[1].split(',').collect();
                let r = searcher.text_with(&engine, &scope, &cols[if bengali { 3 } else { 2 }], 1000, &tuning)?;
                let (mut top_right, mut top_wrong) = (f32::MIN, f32::MIN);
                for h in &r.hits {
                    let Some(score) = h.why.iter().find(|w| w.list == list).map(|w| w.score) else { continue };
                    if targets.contains(&stem(&h.rel_path)) {
                        right.push(score);
                        top_right = top_right.max(score);
                    } else {
                        wrong.push(score);
                        top_wrong = top_wrong.max(score);
                    }
                }
                best_right.extend((top_right > f32::MIN).then_some(top_right));
                best_wrong.extend((top_wrong > f32::MIN).then_some(top_wrong));
            }
            println!("  {language} queries, the \"{list}\" list");
            spread("pictures that answer the query", &mut right);
            spread("the best of them, per query", &mut best_right);
            spread("every other picture listed", &mut wrong);
            spread("the best other picture, per query", &mut best_wrong);
        }
    }
    let absent: Vec<Vec<String>> = std::fs::read_to_string(absent).with_context(|| format!("read {}", absent.display()))?.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()).map(|l| l.split('\t').map(str::to_owned).collect()).collect();
    for (column, language) in [(0, "English"), (1, "Bengali")] {
        for list in ["words", "caption"] {
            let mut tops = Vec::new();
            for cols in absent.iter().filter(|c| c.len() > column) {
                let r = searcher.text_with(&engine, &scope, &cols[column], 1000, &tuning)?;
                tops.extend(r.hits.iter().filter_map(|h| h.why.iter().find(|w| w.list == list).map(|w| w.score)).max_by(|a, b| a.total_cmp(b)));
            }
            println!("  {language} queries about things no picture shows, the \"{list}\" list");
            spread("the best picture, per query", &mut tops);
        }
    }
    Ok(())
}

/// The real vectors of a space in these folders, as 32-bit floats.
fn vectors(store: &AppStore, ids: &str, space: &str) -> Result<(usize, Vec<f32>)> {
    let mut dim = 0;
    let mut all: Vec<f32> = Vec::new();
    for id in ids.split(',') {
        let ix = IndexDb::open(&store.index_dir(&store.folder(id)?.id))?;
        let Some((_, d)) = ix.space(space)? else { continue };
        anyhow::ensure!(dim == 0 || dim == d, "the folders' vectors differ in size");
        dim = d;
        ix.each_vector(space, &mut |_, _, _, bytes| {
            if bytes.len() == 2 * d {
                all.extend(bytes.as_chunks::<2>().0.iter().map(|c| half_to_f32(u16::from_le_bytes(*c))));
            }
            Ok(())
        })?;
    }
    anyhow::ensure!(dim > 0 && !all.is_empty(), "no vectors in the space {space}");
    Ok((dim, all))
}

/// A 16-bit float as a 32-bit one.
fn half_to_f32(h: u16) -> f32 {
    let (sign, exponent, fraction) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
    let bits = match (exponent, fraction) {
        (0, 0) => sign << 31,
        (0, _) => {
            // A subnormal: shift until the leading one is in place.
            let shift = fraction.leading_zeros() - 21;
            (sign << 31) | ((113 - shift) << 23) | ((fraction << (shift + 13)) & 0x7f_ffff)
        }
        (0x1f, _) => (sign << 31) | (0xff << 23) | (fraction << 13),
        _ => (sign << 31) | ((exponent + 112) << 23) | (fraction << 13),
    };
    f32::from_bits(bits)
}

fn top(scores: impl Iterator<Item = (f32, u32)>, k: usize) -> Vec<u32> {
    let mut all: Vec<(f32, u32)> = scores.collect();
    let k = k.min(all.len());
    if k == 0 {
        return Vec::new();
    }
    all.select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    all.truncate(k);
    all.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    all.into_iter().map(|(_, row)| row).collect()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Smaller vectors with a second look: each vector is cut down to 8 bits a number, or to
/// one bit a number; a search scans the small ones for a shortlist and scores only the
/// shortlist with the full vectors. Measured on the real vectors of these folders: how many
/// of the true best ten are still in the best ten, per size of shortlist, and how long a
/// scan takes. `text_queries`: also ask with the gold set's queries (needs the models).
pub fn bench_quant(profile: Profile, use_gpu: bool, ids: &str, space: &str, gold: Option<&Path>) -> Result<()> {
    use rayon_free::par_rows;
    let store = AppStore::open(&smriti_platform::data_dir()?)?;
    let (dim, data) = vectors(&store, ids, space)?;
    let rows = data.len() / dim;
    println!("{rows} real vectors of {dim} numbers from the space \"{space}\" of {ids}");
    println!("  size as 16-bit floats {:.0} MB, as 8-bit numbers {:.0} MB, as bits {:.1} MB", (rows * dim * 2) as f64 / 1e6, (rows * dim) as f64 / 1e6, (rows * dim) as f64 / 8e6);
    let row = |i: usize| &data[i * dim..(i + 1) * dim];

    // Queries: every n-th stored vector (a picture looking for pictures like it) and, with
    // the models, the gold set's text queries.
    let mut queries: Vec<(&str, Vec<f32>)> = (0..rows).step_by((rows / 200).max(1)).take(200).map(|i| ("picture", row(i).to_vec())).collect();
    if let Some(gold) = gold {
        let engine = models::engine(profile, use_gpu)?;
        for cols in gold_lines(gold)? {
            for text in &cols[2..4] {
                let v = if space == "cap" { engine.embed_caption(smriti_inference::Priority::Search, text)? } else { engine.embed_text(text)? };
                anyhow::ensure!(v.len() == dim, "the query encoder in use gives vectors of another size than this index: pass the profile it was written with");
                queries.push(("text", v));
            }
        }
    }

    // 8 bits: each position has its own scale, the largest size seen there (a few positions
    // of these models hold numbers many times larger than the rest, so one scale for all
    // leaves the others only a handful of steps). The query stays as it is and is divided
    // by the scales once. 1 bit: whether the number is above the mean of its position.
    let mut largest = vec![f32::MIN_POSITIVE; dim];
    for i in 0..rows {
        row(i).iter().zip(largest.iter_mut()).for_each(|(x, m)| *m = m.max(x.abs()));
    }
    let small: Vec<i8> = (0..rows).flat_map(|i| row(i).iter().zip(&largest).map(|(x, m)| (x / m * 127.0).round() as i8)).collect();
    let for_small = |q: &[f32]| -> Vec<f32> { q.iter().zip(&largest).map(|(x, m)| x * m / 127.0).collect() };
    let mut mean = vec![0f64; dim];
    for i in 0..rows {
        row(i).iter().zip(mean.iter_mut()).for_each(|(x, m)| *m += *x as f64);
    }
    mean.iter_mut().for_each(|m| *m /= rows as f64);
    let words = dim.div_ceil(64);
    let to_bits = |v: &[f32], centre: bool| -> Vec<u64> {
        let mut out = vec![0u64; words];
        for (j, x) in v.iter().enumerate() {
            if (*x as f64) > if centre { mean[j] } else { 0.0 } {
                out[j / 64] |= 1 << (j % 64);
            }
        }
        out
    };
    let bits: Vec<u64> = (0..rows).flat_map(|i| to_bits(row(i), true)).collect();

    let exact = |q: &[f32]| top(par_rows(rows, &|i| dot(row(i), q)).into_iter().zip(0u32..), 10);
    let scan_small = |q: &[f32]| {
        let q = for_small(q);
        par_rows(rows, &|i| small[i * dim..(i + 1) * dim].iter().zip(&q).map(|(x, y)| *x as f32 * y).sum::<f32>())
    };
    let scan_bits = |q: &[u64]| par_rows(rows, &|i| -(bits[i * words..(i + 1) * words].iter().zip(q).map(|(x, y)| (x ^ y).count_ones()).sum::<u32>() as f32));
    let rescored = |q: &[f32], shortlist: &[u32]| top(shortlist.iter().map(|&r| (dot(row(r as usize), q), r)), 10);
    let overlap = |a: &[u32], b: &[u32]| a.iter().filter(|x| b.contains(x)).count() as f64 / a.len().max(1) as f64;

    for kind in ["picture", "text"] {
        let asked: Vec<&Vec<f32>> = queries.iter().filter(|(k, _)| *k == kind).map(|(_, v)| v).collect();
        if asked.is_empty() {
            continue;
        }
        println!("  {} {kind} queries: share of the true best ten still in the best ten", asked.len());
        let truth: Vec<Vec<u32>> = asked.iter().map(|q| exact(q)).collect();
        for shortlist in [10usize, 20, 40, 100, 400, 1000] {
            let (mut eight, mut one) = (0.0, 0.0);
            for (q, truth) in asked.iter().zip(&truth) {
                let scores = scan_small(q);
                eight += overlap(truth, &rescored(q, &top(scores.into_iter().zip(0u32..), shortlist)));
                let scores = scan_bits(&to_bits(q, true));
                one += overlap(truth, &rescored(q, &top(scores.into_iter().zip(0u32..), shortlist)));
            }
            println!("    shortlist {shortlist:>5}: 8-bit {:.3}   1-bit {:.3}", eight / asked.len() as f64, one / asked.len() as f64);
        }
    }

    // Time of one scan, the median of the queries, on all processor threads.
    let time = |f: &dyn Fn(&Vec<f32>)| {
        let mut times: Vec<f64> = queries.iter().take(40).map(|(_, q)| {
            let t = Instant::now();
            f(q);
            t.elapsed().as_secs_f64() * 1e3
        }).collect();
        times.sort_by(|a, b| a.total_cmp(b));
        times[times.len() / 2]
    };
    println!("  one scan of {rows} vectors: 32-bit floats {:.1} ms, 8-bit {:.1} ms, 1-bit {:.2} ms (plain loops; the app's own scan of 16-bit floats is timed by bench-vectors)", time(&|q| drop(exact(q))), time(&|q| drop(scan_small(q))), time(&|q| drop(scan_bits(&to_bits(q, true)))));
    Ok(())
}

/// Scores for every row, computed on all processor threads without another dependency.
mod rayon_free {
    pub fn par_rows(rows: usize, score: &(dyn Fn(usize) -> f32 + Sync)) -> Vec<f32> {
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(rows.max(1));
        let chunk = rows.div_ceil(threads).max(1);
        let mut out = vec![0f32; rows];
        std::thread::scope(|scope| {
            for (n, part) in out.chunks_mut(chunk).enumerate() {
                scope.spawn(move || {
                    for (i, slot) in part.iter_mut().enumerate() {
                        *slot = score(n * chunk + i);
                    }
                });
            }
        });
        out
    }
}

/// How many objects the pictures of these folders have, against the cap of eight.
pub fn objects(ids: &str) -> Result<()> {
    let store = AppStore::open(&smriti_platform::data_dir()?)?;
    for id in ids.split(',') {
        let ix = IndexDb::open(&store.index_dir(&store.folder(id)?.id))?;
        let mut counts: BTreeMap<usize, usize> = BTreeMap::new();
        let mut classes: BTreeMap<String, usize> = BTreeMap::new();
        let pictures = ix.gallery(0, 1_000_000)?.items;
        for item in &pictures {
            let found = ix.objects(item.asset_id as i64)?;
            *counts.entry(found.len()).or_default() += 1;
            for (_, o) in found {
                *classes.entry(o.class_name).or_default() += 1;
            }
        }
        let total: usize = counts.iter().map(|(n, c)| n * c).sum();
        println!("folder {id}: {} pictures, {total} objects, {:.1} a picture", pictures.len(), total as f64 / pictures.len().max(1) as f64);
        println!("  objects per picture: {}", counts.iter().map(|(n, c)| format!("{n}: {c}")).collect::<Vec<_>>().join(", "));
        let mut top: Vec<(String, usize)> = classes.into_iter().collect();
        top.sort_by_key(|a| std::cmp::Reverse(a.1));
        println!("  commonest: {}", top.iter().take(10).map(|(c, n)| format!("{c} {n}")).collect::<Vec<_>>().join(", "));
    }
    Ok(())
}

/// How alike the whole pictures of a folder are, and the sets of similar shots a threshold
/// and a time window would make of them. With a window of 0 the time is not looked at, which
/// shows what the threshold alone lets through.
pub fn similar(id: &str, min: Option<f32>, window: Option<i64>) -> Result<()> {
    use smriti_core::similar::{Grouper, MIN_COSINE, WINDOW_SECONDS, cosine};
    let store = AppStore::open(&smriti_platform::data_dir()?)?;
    let ix = IndexDb::open(&store.index_dir(&store.folder(id)?.id))?;
    let (min, window) = (min.unwrap_or(MIN_COSINE), window.unwrap_or(WINDOW_SECONDS));
    let mut all: Vec<(i64, i64, Vec<f32>)> = Vec::new();
    ix.dated_vectors(true, &mut |id, at, v| all.push((id, at, v)))?;
    println!("{} dated pictures with a vector; threshold {min}, window {window} s", all.len());
    if all.len() <= 3000 {
        let mut pairs: Vec<(f32, i64, i64, i64)> = Vec::new();
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                pairs.push((cosine(&a.2, &b.2), a.0, b.0, (b.1 - a.1).abs()));
            }
        }
        pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
        let mut line = String::from("all pairs by likeness:");
        for edge in [0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5] {
            line += &format!("  >={edge}: {}", pairs.iter().filter(|p| p.0 >= edge).count());
        }
        println!("{line}  of {}", pairs.len());
        for (c, a, b, gap) in pairs.iter().take(25) {
            println!("  {c:.3}  {} | {}  ({gap} s apart)", ix.rel_path(*a)?.unwrap_or_default(), ix.rel_path(*b)?.unwrap_or_default());
        }
    }
    let mut grouper = if window > 0 { Grouper::new(window, min) } else { Grouper::new(i64::MAX / 4, min) };
    for (id, at, v) in all {
        grouper.push(id, if window > 0 { at } else { 0 }, v);
    }
    let sets = grouper.finish();
    println!("{} sets, {} pictures in them", sets.len(), sets.iter().map(Vec::len).sum::<usize>());
    for set in sets.iter().take(40) {
        let names: Vec<String> = set.iter().map(|a| ix.rel_path(*a).map(|p| p.unwrap_or_default())).collect::<Result<_>>()?;
        println!("  {}", names.join(", "));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats_and_the_best_rows() {
        for (h, f) in [(0x3c00u16, 1.0f32), (0xc000, -2.0), (0x0000, 0.0), (0x3555, 0.333_251_95), (0x0001, 5.960_464_5e-8), (0x7c00, f32::INFINITY)] {
            assert_eq!(half_to_f32(h), f, "{h:#06x}");
        }
        assert_eq!(top([(0.1, 0u32), (0.9, 1), (0.5, 2), (0.9, 3)].into_iter(), 3), [1, 3, 2]);
        assert_eq!(rayon_free::par_rows(1000, &|i| i as f32).iter().sum::<f32>(), 499_500.0);
    }
}
