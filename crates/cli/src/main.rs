//! Headless Smriti: the same store and pipeline as the app, for checks and measurements.
//!
//!   smriti-cli folders                      list the added folders
//!   smriti-cli add <path>                   add a folder
//!   smriti-cli remove <id>                  forget a folder and delete its index
//!   smriti-cli relocate <id> <new path>     the folder moved; keep its index
//!   smriti-cli index <id>                   catalogue a folder
//!   smriti-cli stats <id>                   counts, skipped files and the first errors
//!   smriti-cli gallery <id> [offset limit]  a page of the gallery
//!   smriti-cli hardware [runtime library]   graphics cards and the GPU provider check
//!   smriti-cli generate <dir> <count>       write <count> small distinct JPEGs (for scale tests)
//!   smriti-cli places <geonames dir> <out>  cut the GeoNames files down to the place table
//!   smriti-cli where <lat> <lon>            look a coordinate up in the place table
//!
//! Data lives where the app keeps it; set SMRITI_DATA_DIR to use another place.
use anyhow::{Context, Result, bail};
use smriti_pipeline::Control;
use smriti_store::{AppStore, IndexDb};
use std::path::Path;
use std::time::Instant;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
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
            let p = smriti_pipeline::index_folder(&folder.id, Path::new(&folder.path), &store.index_dir(&folder.id), places.as_ref(), &Control::default(), &mut |p| {
                if last.elapsed().as_secs() >= 2 {
                    eprintln!("  {} of {}{}", p.done, p.found, if p.scanning { "+" } else { "" });
                    last = Instant::now();
                }
            })?;
            store.mark_indexed(&folder.id)?;
            let secs = t.elapsed().as_secs_f64();
            println!("{:?} in {secs:.1} s: found {}, unchanged {}, linked {}, added {}, errors {}", p.state, p.found, p.unchanged, p.linked, p.added, p.errors);
            if p.added > 0 {
                println!("{:.1} new images a second", p.added as f64 / secs);
            }
        }
        Some("stats") => {
            let store = store()?;
            let ix = IndexDb::open(&store.index_dir(&store.folder(arg(1)?)?.id))?;
            let s = ix.stats()?;
            println!("files {}  assets {}  aliases {}  errors {}  index {:.1} MB", s.files, s.assets, s.aliases, s.errors, s.index_bytes / 1e6);
            for c in &s.skipped {
                println!("not decoded: {} {}", c.count, c.kind);
            }
            for e in ix.errors(20)? {
                println!("error: {}: {}", e.rel_path, e.message);
            }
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
            for c in smriti_platform::graphics_cards() {
                println!("card: {} ({} MB)", c.name, c.dedicated_mb);
            }
            if let Some(lib) = args.get(1) {
                println!("{} present: {:?}", smriti_platform::GPU_PROVIDER_NAME, smriti_inference::gpu_provider_present(Path::new(lib)));
            }
        }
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
