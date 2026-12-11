//! Headless Smriti: the same store and pipeline as the app, for checks and measurements.
//!
//!   smriti-cli folders                      list the added folders
//!   smriti-cli add <path>                   add a folder
//!   smriti-cli remove <id>                  forget a folder and delete its index
//!   smriti-cli relocate <id> <new path>     the folder moved; keep its index
//!   smriti-cli index <id> [--no-models] [--no-text]   catalogue a folder and, with the models installed, embed and describe it
//!   smriti-cli redescribe <id>              forget a folder's captions and text; the next index run writes them again
//!   smriti-cli stats <id>                   counts, skipped files and the first errors
//!   smriti-cli check <id>                   look for anything half-written in a folder's index (after a killed run)
//!   smriti-cli gallery <id> [offset limit]  a page of the gallery
//!   smriti-cli hardware [runtime library]   graphics cards and the GPU provider check
//!   smriti-cli generate <dir> <count>       write <count> small distinct JPEGs (for scale tests)
//!   smriti-cli places <geonames dir> <out>  cut the GeoNames files down to the place table
//!   smriti-cli where <lat> <lon>            look a coordinate up in the place table
//!   smriti-cli models                       which model files are installed
//!   smriti-cli download                     fetch the missing model files
//!   smriti-cli selftest [--write <file>]    load and time every model; --write stores references
//!   smriti-cli describe <image>...          caption and text of single pictures, as indexing would store them
//!   smriti-cli search <id[,id]> <text>      search by text
//!   smriti-cli similar <id[,id]> <image> [scene weight 0..1] [x1,y1,x2,y2]   search by image
//!   smriti-cli eval <id> [gold file]        the gold set: recall@10 and MRR per type
//!   smriti-cli eval-text <id> [gold file]   the gold set's text queries under each combination of the three lists
//!   smriti-cli eval-english <id> [gold file]   the Bengali queries with and without their English version
//!   smriti-cli eval-parts <id> [file]       compound queries with and without their parts (eval/compound.tsv)
//!   smriti-cli search-parts <id[,id]> <text> <part | part>   search by text with the parts given by hand
//!   smriti-cli translate <text>...          Bengali to English with the model on this PC
//!   smriti-cli events <id[,id]>             the events of a folder
//!   smriti-cli spaces <id[,id]>             the API embedding spaces of a folder
//!   smriti-cli eval-spaces <id> [gold file] the gold set with the local models and with each complete API space (sends the queries; needs the key saved in the app)
//!   smriti-cli space-check <id> [gold file] search through a space copied from the local vectors: no API, same ranking
//!   smriti-cli captions <id>                every caption and text in a folder's index
//!   smriti-cli kinds <id>                   each picture's kind (photo, screenshot, document, graphic) and margin
//!   smriti-cli facets <id[,id]>             the years, places, cameras and kinds to filter by
//!   smriti-cli point <image> <phrase>       where Florence-2 sees the phrase in a picture
//!   smriti-cli bench <id[,id]>              query timings
//!   smriti-cli bench-vectors <pictures> <vectors per picture> <size>   the exact search alone, on made-up vectors
//!   smriti-cli bench-quant <ids> <space> [gold file]   8-bit and 1-bit vectors with a second look, on the folders' own vectors
//!   smriti-cli objects <ids>                 how many objects the pictures have
//!   smriti-cli eval-weights <id> [gold file] the gold set under a grid of list weights
//!   smriti-cli eval-scores <id> [absent file]   the similarity scores of right and wrong pictures
//!   smriti-cli eval-floors <id> [short]      the gold set under a grid of lowest scores
//!
//! Options, anywhere on the line: --light (the light model profile), --cpu (no graphics card).
//!
//! Data lives where the app keeps it; set SMRITI_DATA_DIR to use another place.
mod models;
mod search;
mod tune;

use anyhow::{Context, Result, bail};
use smriti_core::Profile;
use smriti_pipeline::Control;
use smriti_store::{AppStore, IndexDb};
use std::path::Path;
use std::time::Instant;

fn main() -> Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut flag = |name: &str| {
        let found = args.iter().any(|a| a == name);
        args.retain(|a| a != name);
        found
    };
    let profile = if flag("--light") { Profile::Light } else { Profile::Standard };
    let use_gpu = !flag("--cpu");
    let no_models = flag("--no-models");
    let no_text = flag("--no-text");
    let arg = |i: usize| args.get(i).map(String::as_str).with_context(|| format!("missing argument {i}; run without arguments for help"));
    let store = || AppStore::open(&smriti_platform::data_dir()?);
    match args.first().map(String::as_str) {
        Some("folders") => {
            for f in store()?.folders()? {
                println!("{}  {}{}", f.id, f.path, if f.missing { "  (missing)" } else { "" });
            }
        }
        Some("add") => match store()?.add_folder(Path::new(arg(1)?)) {
            Ok(f) => println!("{}  {}", f.id, f.path),
            Err(e) => bail!("{e}"),
        },
        Some("remove") => store()?.remove_folder(arg(1)?)?,
        Some("relocate") => match store()?.relocate_folder(arg(1)?, Path::new(arg(2)?)) {
            Ok(f) => println!("{}  {}", f.id, f.path),
            Err(e) => bail!("{e}"),
        },
        Some("index") => {
            let store = store()?;
            let folder = store.folder(arg(1)?)?;
            let t = Instant::now();
            let mut last = Instant::now();
            let places = geocoder();
            if places.is_none() {
                eprintln!("no place table found: pictures get no place names");
            }
            let engine = if no_models { None } else { Some(models::engine(profile, use_gpu)?) };
            let describer = engine.as_ref().filter(|e| !no_text && smriti_pipeline::LocalDescriber::installed(e)).map(|e| smriti_pipeline::LocalDescriber::new(e, smriti_inference::Priority::Indexing));
            let options = smriti_pipeline::Options { geocoder: places.as_ref(), engine: engine.as_ref(), max_objects: 0, drop_gps: false, describer: describer.as_ref().map(|d| d as &dyn smriti_core::roles::Describer) };
            let mut stage = (smriti_core::Stage::Catalogue, Instant::now());
            let p = smriti_pipeline::index_folder(&folder.id, Path::new(&folder.path), &store.index_dir(&folder.id), &options, &Control::default(), &mut |p| {
                if p.stage != stage.0 {
                    eprintln!("  {:?} took {:.1} s; now {:?}", stage.0, stage.1.elapsed().as_secs_f64(), p.stage);
                    stage = (p.stage, Instant::now());
                }
                if last.elapsed().as_secs() >= 2 {
                    eprintln!("  files {} of {}{}  vectors {} of {}  objects {} of {}  captions {} of {}", p.done, p.found, if p.scanning { "+" } else { "" }, p.vectors_done, p.vectors_total, p.objects_done, p.objects_total, p.text_done, p.text_total);
                    last = Instant::now();
                }
            })?;
            eprintln!("  {:?} took {:.1} s", stage.0, stage.1.elapsed().as_secs_f64());
            if let Some(m) = &p.message {
                eprintln!("  note: {m}");
            }
            store.mark_indexed(&folder.id)?;
            let secs = t.elapsed().as_secs_f64();
            println!("{:?} in {secs:.1} s: found {}, unchanged {}, linked {}, added {}, errors {}, vectors {} of {}, objects {} of {}, captions {} of {}", p.state, p.found, p.unchanged, p.linked, p.added, p.errors, p.vectors_done, p.vectors_total, p.objects_done, p.objects_total, p.text_done, p.text_total);
            if p.added > 0 {
                println!("{:.1} new images a second", p.added as f64 / secs);
            }
        }
        Some("stats") => {
            let store = store()?;
            let ix = IndexDb::open(&store.index_dir(&store.folder(arg(1)?)?.id))?;
            let s = ix.stats()?;
            println!("files {}  assets {}  aliases {}  errors {}  with vector {}  with objects {}  of {}  with caption {} of {}  index {:.1} MB", s.files, s.assets, s.aliases, s.errors, s.embedded, s.with_objects, s.to_embed, s.described, s.to_describe, s.index_bytes / 1e6);
            for c in &s.skipped {
                println!("not decoded: {} {}", c.count, c.kind);
            }
            for e in ix.errors(20)? {
                println!("error: {}: {}", e.rel_path, e.message);
            }
        }
        Some("check") => {
            let store = store()?;
            let ix = IndexDb::open(&store.index_dir(&store.folder(arg(1)?)?.id))?;
            let problems = ix.check()?;
            for p in &problems {
                println!("problem: {p}");
            }
            for space in ["sem", "inst", "cap"] {
                println!("{space}: {} vectors, model {}", ix.vector_count(space)?, ix.space(space)?.map_or("none".to_owned(), |(model, dim)| format!("{model} ({dim})")));
            }
            if !problems.is_empty() {
                bail!("{} problems found", problems.len());
            }
            println!("the index is whole");
        }
        Some("redescribe") => {
            let store = store()?;
            let dir = store.index_dir(&store.folder(arg(1)?)?.id);
            let _lock = smriti_store::WriterLock::acquire(&dir)?;
            IndexDb::open(&dir)?.clear_text()?;
            println!("captions and text forgotten; run index to write them again");
        }
        Some("gallery") => {
            let store = store()?;
            let ix = IndexDb::open(&store.index_dir(&store.folder(arg(1)?)?.id))?;
            let (offset, limit) = (args.get(2).map_or(Ok(0), |s| s.parse())?, args.get(3).map_or(Ok(20), |s| s.parse())?);
            let t = Instant::now();
            let page = ix.gallery(offset, limit)?;
            println!("{} images, page read in {:.1} ms", page.total, t.elapsed().as_secs_f64() * 1e3);
            for i in page.items {
                println!("{:>6}  {} x {}  taken {:?}  copies {}  {}", i.asset_id, i.width, i.height, i.taken_at, i.copies, i.rel_path);
            }
        }
        Some("hardware") => {
            println!("memory: {} MB", smriti_platform::memory_mb());
            for c in smriti_platform::graphics_cards() {
                println!("card: {} ({} MB)", c.name, c.dedicated_mb);
            }
            if let Some(lib) = args.get(1) {
                println!("{} present: {:?}", smriti_platform::GPU_PROVIDER_NAME, smriti_inference::gpu_provider_present(Path::new(lib)));
            }
        }
        Some("models") => models::list(profile)?,
        Some("download") => models::download(profile)?,
        Some("selftest") => models::self_test(profile, use_gpu, args.iter().position(|a| a == "--write").and_then(|i| args.get(i + 1)).map(Path::new))?,
        Some("describe") => models::describe(profile, use_gpu, &args[1..])?,
        Some("search") => search::text(profile, use_gpu, arg(1)?, arg(2)?, 20)?,
        Some("similar") => {
            let region = match args.get(4) {
                Some(text) => {
                    let n: Vec<f32> = text.split(',').map(|x| x.trim().parse()).collect::<std::result::Result<_, _>>()?;
                    Some(<[f32; 4]>::try_from(n).ok().context("a region is x1,y1,x2,y2")?)
                }
                None => None,
            };
            search::similar(profile, use_gpu, arg(1)?, Path::new(arg(2)?), args.get(3).map_or(Ok(0.5), |s| s.parse())?, region, 20)?
        }
        Some("eval") => search::eval(profile, use_gpu, arg(1)?, Path::new(args.get(2).map_or("eval/gold.tsv", String::as_str)))?,
        Some("eval-english") => search::eval_english(profile, use_gpu, arg(1)?, Path::new(args.get(2).map_or("eval/gold.tsv", String::as_str)))?,
        Some("eval-parts") => search::eval_parts(profile, use_gpu, arg(1)?, Path::new(args.get(2).map_or("eval/compound.tsv", String::as_str)))?,
        Some("search-parts") => search::text_parts(profile, use_gpu, arg(1)?, arg(2)?, arg(3)?, 20)?,
        Some("translate") => search::translate(profile, use_gpu, &args[1..])?,
        Some("events") => search::events(arg(1)?)?,
        Some("spaces") => search::spaces(arg(1)?)?,
        Some("eval-spaces") => search::eval_spaces(profile, use_gpu, arg(1)?, Path::new(args.get(2).map_or("eval/gold.tsv", String::as_str)))?,
        Some("space-check") => search::space_check(profile, use_gpu, arg(1)?, Path::new(args.get(2).map_or("eval/gold.tsv", String::as_str)))?,
        Some("eval-text") => search::eval_text(profile, use_gpu, arg(1)?, Path::new(args.get(2).map_or("eval/gold.tsv", String::as_str)))?,
        Some("captions") => {
            let store = store()?;
            let ix = IndexDb::open(&store.index_dir(&store.folder(arg(1)?)?.id))?;
            for item in ix.gallery(0, 100_000)?.items {
                let t = ix.asset_text(item.asset_id as i64)?;
                println!("{}\t{}\t{}\t{}", item.rel_path, t.text_model.unwrap_or_default(), t.caption.unwrap_or_default(), t.ocr_text.unwrap_or_default().replace('\n', " | "));
            }
        }
        Some("kinds") => {
            let store = store()?;
            let ix = IndexDb::open(&store.index_dir(&store.folder(arg(1)?)?.id))?;
            for (path, kind, margin) in ix.kinds()? {
                println!("{path}\t{}\t{margin:.4}", kind.unwrap_or_else(|| "-".into()));
            }
        }
        Some("facets") => {
            let store = store()?;
            let scopes: Vec<smriti_search::Scope> = arg(1)?.split(',').map(|id| Ok(smriti_search::Scope { folder_id: store.folder(id)?.id, index_dir: store.index_dir(&store.folder(id)?.id) })).collect::<Result<_>>()?;
            let f = smriti_search::Searcher::default().facets(&scopes)?;
            for (name, values) in [("years", f.years), ("places", f.places), ("cameras", f.cameras), ("kinds", f.kinds)] {
                println!("{name}: {}", values.iter().map(|v| format!("{} ({})", v.label, v.count)).collect::<Vec<_>>().join(", "));
            }
        }
        Some("point") => {
            let engine = models::engine(profile, use_gpu)?;
            let img = search::picture(Path::new(arg(1)?))?;
            let t = Instant::now();
            let boxes = engine.ground(smriti_inference::Priority::Search, smriti_inference::prep::florence(&img), arg(2)?)?;
            println!("{} boxes in {:.0} ms (the first call includes loading the model)", boxes.len(), t.elapsed().as_secs_f64() * 1e3);
            for b in boxes {
                println!("  {:.3},{:.3},{:.3},{:.3}", b[0], b[1], b[2], b[3]);
            }
        }
        Some("bench") => search::bench(profile, use_gpu, arg(1)?)?,
        Some("eval-weights") => tune::eval_weights(profile, use_gpu, arg(1)?, Path::new(args.get(2).map_or("eval/gold.tsv", String::as_str)), None, false)?,
        Some("eval-floors") => tune::eval_weights(profile, use_gpu, arg(1)?, Path::new("eval/gold.tsv"), Some(Path::new("eval/absent.tsv")), args.get(2).is_some_and(|a| a == "short"))?,
        Some("eval-scores") => tune::eval_scores(profile, use_gpu, arg(1)?, Path::new("eval/gold.tsv"), Path::new(args.get(2).map_or("eval/absent.tsv", String::as_str)))?,
        Some("bench-quant") => tune::bench_quant(profile, use_gpu, arg(1)?, arg(2)?, args.get(3).map(Path::new))?,
        Some("objects") => tune::objects(arg(1)?)?,
        Some("similar-shots") => tune::similar(arg(1)?, args.get(2).map(|s| s.parse()).transpose()?, args.get(3).map(|s| s.parse()).transpose()?)?,
        Some("bench-vectors") => search::bench_vectors(arg(1)?.parse()?, arg(2)?.parse()?, arg(3)?.parse()?)?,
        Some("generate") => generate(Path::new(arg(1)?), arg(2)?.parse()?)?,
        Some("places") => {
            let (count, bengali) = smriti_pipeline::geocode::build(Path::new(arg(1)?), Path::new(arg(2)?))?;
            println!("{count} places written, {bengali} with a Bengali name");
        }
        Some("where") => match geocoder().context("no place table found")?.lookup(arg(1)?.parse()?, arg(2)?.parse()?) {
            Some(p) => println!("{} | {} | {} | {} | {}", p.city, p.city_bn, p.region, p.region_bn, p.country),
            None => println!("no place within reach"),
        },
        _ => println!("{}", include_str!("main.rs").lines().skip(2).take_while(|l| l.starts_with("//!")).map(|l| l.trim_start_matches("//!").trim_start_matches(' ')).collect::<Vec<_>>().join("\n")),
    }
    Ok(())
}

/// The place table: where `SMRITI_PLACES` points, or beside this program.
fn geocoder() -> Option<smriti_pipeline::geocode::Geocoder> {
    let beside = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf));
    let path = smriti_pipeline::geocode::find_table(&beside.into_iter().collect::<Vec<_>>())?;
    smriti_pipeline::geocode::Geocoder::load(&path).inspect_err(|e| eprintln!("{e:#}")).ok()
}

/// Small JPEGs that all differ, 1,000 to a sub-folder: enough to exercise the scanner, the
/// database and the gallery at the design size without 50,000 real photos.
fn generate(dir: &Path, count: u32) -> Result<()> {
    for i in 0..count {
        let sub = dir.join(format!("{:03}", i / 1000));
        if i % 1000 == 0 {
            std::fs::create_dir_all(&sub)?;
        }
        let (a, b, c) = (i % 251, i / 251 % 241, i / 60491);
        let img = image::RgbImage::from_fn(160, 120, |x, y| {
            let wave = ((x * (a + 3) + y * (b + 5)) / 16 + c * 37) % 256;
            image::Rgb([wave as u8, ((x * 255 / 160) ^ a) as u8, ((y * 255 / 120) ^ b) as u8])
        });
        let mut out = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 80).encode_image(&img)?;
        std::fs::write(sub.join(format!("img_{i:06}.jpg")), out)?;
    }
    println!("wrote {count} files under {}", dir.display());
    Ok(())
}
