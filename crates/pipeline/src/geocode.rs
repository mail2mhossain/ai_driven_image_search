//! Offline reverse geocoding: GPS coordinates to the nearest town, from a table cut down
//! from GeoNames (CC BY 4.0, geonames.org). Nothing is sent anywhere.
//!
//! The table is one line per place with 1,000 people or more:
//! `lat  lon  city  city_bn  region  region_bn  country`, tab-separated. `build` makes it from
//! the GeoNames download files; the app and the command-line tool `load` it.
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

/// A photo farther than this from every place in the table gets no place (open sea, desert).
const MAX_KM: f64 = 60.0;
pub const TABLE_NAME: &str = "places.tsv";

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Place {
    pub city: String,
    /// Bengali name, where GeoNames has one.
    pub city_bn: String,
    pub region: String,
    pub region_bn: String,
    pub country: String,
}

impl Place {
    /// Every name of the place in one line, for the keyword index: a search for "Dhaka" and
    /// one for "ঢাকা" both find the photo.
    pub fn search_text(&self) -> String {
        [&self.city, &self.city_bn, &self.region, &self.region_bn, &self.country].iter().filter(|s| !s.is_empty()).map(|s| s.as_str()).collect::<Vec<_>>().join(" ")
    }
}

pub struct Geocoder {
    places: Vec<(f32, f32, Place)>,
    /// Indexes into `places` by one-degree cell.
    cells: HashMap<(i16, i16), Vec<u32>>,
}

impl Geocoder {
    pub fn load(path: &Path) -> Result<Geocoder> {
        let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut g = Geocoder { places: Vec::new(), cells: HashMap::new() };
        for line in BufReader::new(file).lines() {
            let line = line?;
            let f: Vec<&str> = line.split('\t').collect();
            let (Some(lat), Some(lon)) = (f.first().and_then(|v| v.parse::<f32>().ok()), f.get(1).and_then(|v| v.parse::<f32>().ok())) else { continue };
            if f.len() < 7 {
                continue;
            }
            g.cells.entry((lat.floor() as i16, lon.floor() as i16)).or_default().push(g.places.len() as u32);
            g.places.push((lat, lon, Place { city: f[2].into(), city_bn: f[3].into(), region: f[4].into(), region_bn: f[5].into(), country: f[6].into() }));
        }
        anyhow::ensure!(!g.places.is_empty(), "{} holds no places", path.display());
        Ok(g)
    }

    pub fn len(&self) -> usize {
        self.places.len()
    }

    pub fn is_empty(&self) -> bool {
        self.places.is_empty()
    }

    /// The nearest place within 60 km.
    pub fn lookup(&self, lat: f64, lon: f64) -> Option<&Place> {
        let (cy, cx) = (lat.floor() as i16, lon.floor() as i16);
        // One degree of longitude shrinks towards the poles, so look farther sideways there.
        let reach = (1.0 / lat.to_radians().cos().max(0.05)).ceil().min(8.0) as i16;
        let mut best: Option<(f64, u32)> = None;
        for dy in -1..=1 {
            for dx in -reach..=reach {
                let x = (cx + dx + 180).rem_euclid(360) - 180;
                for &i in self.cells.get(&(cy + dy, x)).map(Vec::as_slice).unwrap_or(&[]) {
                    let (plat, plon, _) = &self.places[i as usize];
                    let d = km(lat, lon, *plat as f64, *plon as f64);
                    if best.is_none_or(|(b, _)| d < b) {
                        best = Some((d, i));
                    }
                }
            }
        }
        best.filter(|(d, _)| *d <= MAX_KM).map(|(_, i)| &self.places[i as usize].2)
    }
}

/// Great-circle distance in kilometres.
fn km(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let (p1, p2) = (lat1.to_radians(), lat2.to_radians());
    let a = ((p2 - p1) / 2.0).sin().powi(2) + p1.cos() * p2.cos() * ((lon2 - lon1).to_radians() / 2.0).sin().powi(2);
    2.0 * 6371.0 * a.sqrt().asin()
}

/// Where the table is: `SMRITI_PLACES`, then each of `dirs` (the app's resource folder, the
/// folder of the program).
pub fn find_table(dirs: &[PathBuf]) -> Option<PathBuf> {
    std::env::var_os("SMRITI_PLACES").map(PathBuf::from).into_iter().chain(dirs.iter().map(|d| d.join(TABLE_NAME))).find(|p| p.is_file())
}

/// Bengali script only, and none of the two letters that only Assamese uses.
fn looks_bengali(name: &str) -> bool {
    !name.is_empty() && name.chars().all(|c| ('\u{0980}'..='\u{09FF}').contains(&c) || matches!(c, ' ' | '-' | '.')) && !name.contains(['\u{09F0}', '\u{09F1}'])
}

/// Cut the GeoNames files in `raw` down to the table at `out`. Needs `cities1000.txt`,
/// `admin1CodesASCII.txt` and `countryInfo.txt`; any `alt/<country>.txt` alternate-name files
/// present supply Bengali names tagged as such. Elsewhere a city's Bengali name is taken from
/// its untagged list of alternate names when one of them is in Bengali script.
pub fn build(raw: &Path, out: &Path) -> Result<(usize, usize)> {
    let lines = |name: &str| -> Result<Vec<String>> {
        let path = raw.join(name);
        BufReader::new(std::fs::File::open(&path).with_context(|| format!("open {}", path.display()))?).lines().map(|l| Ok(l?)).collect()
    };
    let countries: HashMap<String, String> = lines("countryInfo.txt")?.iter().filter(|l| !l.starts_with('#')).filter_map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        Some((f.first()?.to_string(), f.get(4)?.to_string()))
    }).collect();
    // "BD.81" -> (name, geoname id)
    let regions: HashMap<String, (String, String)> = lines("admin1CodesASCII.txt")?.iter().filter_map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        Some((f.first()?.to_string(), (f.get(1)?.to_string(), f.get(3)?.to_string())))
    }).collect();

    // geoname id -> Bengali name, from the per-country alternate-name files. A preferred name
    // wins; historic and colloquial ones are left out.
    let mut tagged: HashMap<String, (bool, String)> = HashMap::new();
    if let Ok(dir) = std::fs::read_dir(raw.join("alt")) {
        for entry in dir.flatten().filter(|e| e.path().extension().is_some_and(|x| x == "txt")) {
            for line in BufReader::new(std::fs::File::open(entry.path())?).lines() {
                let line = line?;
                let f: Vec<&str> = line.split('\t').collect();
                // Some names tagged Bengali are Latin transliterations ("Chôţţogram"): script decides.
                if f.len() < 4 || f[2] != "bn" || !looks_bengali(f[3]) || f.get(6) == Some(&"1") || f.get(7) == Some(&"1") {
                    continue;
                }
                let preferred = f.get(4) == Some(&"1");
                if preferred || !tagged.contains_key(f[1]) {
                    tagged.insert(f[1].to_owned(), (preferred, f[3].to_owned()));
                }
            }
        }
    }
    let bn = |id: &str| tagged.get(id).map(|(_, name)| name.clone());

    let mut file = std::io::BufWriter::new(std::fs::File::create(out).with_context(|| format!("create {}", out.display()))?);
    let (mut count, mut with_bn) = (0, 0);
    for line in lines("cities1000.txt")? {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 11 || f[4].parse::<f32>().is_err() || f[5].parse::<f32>().is_err() {
            continue;
        }
        let city_bn = bn(f[0]).or_else(|| f[3].split(',').find(|n| looks_bengali(n)).map(str::to_owned)).unwrap_or_default();
        let (region, region_bn) = match regions.get(&format!("{}.{}", f[8], f[10])) {
            Some((name, id)) => (name.as_str(), bn(id).unwrap_or_default()),
            None => ("", String::new()),
        };
        let country = countries.get(f[8]).map(String::as_str).unwrap_or(f[8]);
        writeln!(file, "{}\t{}\t{}\t{}\t{}\t{}\t{}", f[4], f[5], f[1], city_bn, region, region_bn, country)?;
        count += 1;
        with_bn += !city_bn.is_empty() as usize;
    }
    file.flush()?;
    Ok((count, with_bn))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_place_and_the_limit() {
        let dir = tempfile::tempdir().unwrap();
        let table = dir.path().join(TABLE_NAME);
        std::fs::write(&table, "23.7104\t90.40744\tDhaka\tঢাকা\tDhaka Division\tঢাকা বিভাগ\tBangladesh\n22.3384\t91.83168\tChattogram\tচট্টগ্রাম\tChittagong\t\tBangladesh\n51.50853\t-0.12574\tLondon\t\tEngland\t\tUnited Kingdom\n").unwrap();
        let g = Geocoder::load(&table).unwrap();
        assert_eq!(g.len(), 3);
        let p = g.lookup(23.81, 90.4125).unwrap();
        assert_eq!((p.city.as_str(), p.city_bn.as_str()), ("Dhaka", "ঢাকা"));
        assert_eq!(p.search_text(), "Dhaka ঢাকা Dhaka Division ঢাকা বিভাগ Bangladesh");
        assert_eq!(g.lookup(22.36, 91.80).unwrap().city, "Chattogram");
        // Across the zero meridian, and nothing in the middle of the Bay of Bengal.
        assert_eq!(g.lookup(51.48, 0.01).unwrap().city, "London");
        assert!(g.lookup(15.0, 88.0).is_none());
    }

    #[test]
    fn bengali_script_test() {
        assert!(looks_bengali("ঢাকা"));
        assert!(looks_bengali("কক্স বাজার"));
        assert!(!looks_bengali("Dhaka"));
        assert!(!looks_bengali("গুৱাহাটী")); // Assamese spelling
        assert!(!looks_bengali(""));
    }
}
