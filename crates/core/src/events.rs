//! Events: a folder's dated pictures grouped by the gaps between them into a party, a day
//! out, a trip. No model takes part: the grouping reads times and places, and an event's
//! summary is made of its dates, its place and the commonest words of its captions.
use crate::query::civil_from_days;
use std::collections::HashMap;

/// Pictures further apart in time than this belong to different events.
pub const GAP_SECONDS: i64 = 6 * 3600;
/// Two pictures in a row this far apart, and more than an hour apart, are two events.
pub const FAR_KM: f64 = 50.0;
/// Days of a trip are joined into one event: both away from home, no more than this apart
/// in time, and no further apart than `TRIP_KM`.
pub const TRIP_GAP_SECONDS: i64 = 36 * 3600;
pub const TRIP_KM: f64 = 200.0;
/// Fewer pictures than this are not an event.
pub const MIN_PICTURES: usize = 4;
/// Changing the rules above makes every folder group its pictures again.
pub const VERSION: &str = "1";

/// A picture with the time it was taken, and where if that is known.
#[derive(Clone, Debug, Default)]
pub struct Dated {
    pub asset_id: i64,
    pub taken_at: i64,
    /// Latitude and longitude.
    pub at: Option<(f64, f64)>,
    pub city: String,
    pub country: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Group {
    /// In the order they were taken.
    pub assets: Vec<i64>,
    pub start: i64,
    pub end: i64,
    /// "City, Country", when most of its placed pictures agree.
    pub place: Option<String>,
}

pub fn km(a: (f64, f64), b: (f64, f64)) -> f64 {
    let (la, lb) = (a.0.to_radians(), b.0.to_radians());
    let h = ((lb - la) / 2.0).sin().powi(2) + la.cos() * lb.cos() * ((b.1 - a.1).to_radians() / 2.0).sin().powi(2);
    2.0 * 6371.0 * h.sqrt().asin()
}

struct Part<'a> {
    pictures: &'a [Dated],
    city: String,
    centre: Option<(f64, f64)>,
}

fn commonest<'a>(names: impl Iterator<Item = &'a str>) -> String {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    names.filter(|n| !n.is_empty()).for_each(|n| *counts.entry(n).or_default() += 1);
    // The name itself breaks a tie, so the answer does not depend on the order of a map.
    counts.into_iter().max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(a.0))).map(|(n, _)| n.to_owned()).unwrap_or_default()
}

fn part(pictures: &[Dated]) -> Part<'_> {
    let city = commonest(pictures.iter().map(|p| p.city.as_str()));
    let placed: Vec<(f64, f64)> = pictures.iter().filter_map(|p| p.at).collect();
    let centre = (!placed.is_empty()).then(|| (placed.iter().map(|p| p.0).sum::<f64>() / placed.len() as f64, placed.iter().map(|p| p.1).sum::<f64>() / placed.len() as f64));
    Part { pictures, city, centre }
}

/// Group pictures given in the order they were taken.
pub fn group(pictures: &[Dated]) -> Vec<Group> {
    // Cut where the time or the distance jumps.
    let mut cuts = vec![0];
    for (i, pair) in pictures.windows(2).enumerate() {
        let gap = pair[1].taken_at - pair[0].taken_at;
        let far = matches!((pair[0].at, pair[1].at), (Some(a), Some(b)) if km(a, b) > FAR_KM);
        if gap > GAP_SECONDS || (far && gap > 3600) {
            cuts.push(i + 1);
        }
    }
    cuts.push(pictures.len());
    let parts: Vec<Part> = cuts.windows(2).filter(|w| w[1] > w[0]).map(|w| part(&pictures[w[0]..w[1]])).collect();
    // Home is where most pictures were taken; a trip is a run of days somewhere else.
    let home = commonest(pictures.iter().map(|p| p.city.as_str()));
    let mut runs: Vec<Vec<&Part>> = Vec::new();
    for p in &parts {
        let joins = runs.last().and_then(|run| run.last()).is_some_and(|last| {
            let away = |x: &Part| !x.city.is_empty() && x.city != home;
            let near = matches!((last.centre, p.centre), (Some(a), Some(b)) if km(a, b) <= TRIP_KM);
            away(last) && away(p) && near && p.pictures[0].taken_at - last.pictures[last.pictures.len() - 1].taken_at <= TRIP_GAP_SECONDS
        });
        if joins {
            runs.last_mut().expect("joins a run").push(p);
        } else {
            runs.push(vec![p]);
        }
    }
    runs.into_iter()
        .filter_map(|run| {
            let all: Vec<&Dated> = run.iter().flat_map(|p| p.pictures.iter()).collect();
            if all.len() < MIN_PICTURES {
                return None;
            }
            let city = commonest(all.iter().map(|p| p.city.as_str()));
            let country = commonest(all.iter().filter(|p| city.is_empty() || p.city == city).map(|p| p.country.as_str()));
            // A place is named when at least half the pictures that have one agree on it.
            let placed = all.iter().filter(|p| !p.country.is_empty()).count();
            let agree = all.iter().filter(|p| !p.country.is_empty() && p.city == city && p.country == country).count();
            let place = (placed > 0 && 2 * agree >= placed).then(|| if city.is_empty() { country.clone() } else { format!("{city}, {country}") });
            Some(Group { assets: all.iter().map(|p| p.asset_id).collect(), start: all[0].taken_at, end: all[all.len() - 1].taken_at, place })
        })
        .collect()
}

const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/// "14 Feb 2023", "12 to 14 Feb 2023", "28 Jan to 2 Feb 2023", "30 Dec 2022 to 2 Jan 2023".
pub fn dates(start: i64, end: i64) -> String {
    let (a, b) = (civil_from_days(start.div_euclid(86_400)), civil_from_days(end.div_euclid(86_400)));
    let month = |m: i64| MONTHS[(m - 1) as usize];
    if a == b {
        format!("{} {} {}", a.2, month(a.1), a.0)
    } else if (a.0, a.1) == (b.0, b.1) {
        format!("{} to {} {} {}", a.2, b.2, month(a.1), a.0)
    } else if a.0 == b.0 {
        format!("{} {} to {} {} {}", a.2, month(a.1), b.2, month(b.1), a.0)
    } else {
        format!("{} {} {} to {} {} {}", a.2, month(a.1), a.0, b.2, month(b.1), b.0)
    }
}

/// Words a caption uses whatever the picture shows.
const PLAIN: [&str; 52] = [
    "screen", "shot", "word", "words", "laying", "lying", "walking", "person", "standing", "sitting", "front", "next", "top", "side", "background", "close", "view", "looking", "holding", "wearing", "posing", "taken", "shows", "showing", "has", "have", "his", "her", "their", "its", "one", "two", "three",
    "group", "couple", "other", "each", "into", "over", "under", "near", "up", "down", "out", "while", "who", "which", "very", "large", "small", "black", "white",
];

/// The commonest words of an event's captions: those in at least two captions and a tenth
/// of them, most frequent first.
pub fn top_words<'a>(captions: impl Iterator<Item = &'a str>, limit: usize) -> Vec<String> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut total = 0;
    for caption in captions.filter(|c| !c.trim().is_empty()) {
        total += 1;
        for w in crate::keywords::words(caption) {
            if w.is_ascii() && w.len() > 2 && !w.bytes().any(|b| b.is_ascii_digit()) && !PLAIN.contains(&w.as_str()) {
                *counts.entry(w).or_default() += 1;
            }
        }
    }
    let mut words: Vec<(String, usize)> = counts.into_iter().filter(|(_, n)| *n >= 2 && 10 * n >= total).collect();
    words.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    words.into_iter().take(limit).map(|(w, _)| w).collect()
}

/// The sentence shown under an event's title, written without a language model.
pub fn summary(count: usize, words: &[String], objects: &[String]) -> String {
    let mut out = format!("{count} pictures");
    if !words.is_empty() {
        out.push_str(&format!(". Captions mention: {}", words.join(", ")));
    }
    if !objects.is_empty() {
        out.push_str(&format!(". Objects seen: {}", objects.join(", ")));
    }
    out.push('.');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const DAY: i64 = 86_400;
    const DHAKA: (f64, f64) = (23.81, 90.41);
    const COX: (f64, f64) = (21.43, 92.01);
    const TEKNAF: (f64, f64) = (20.86, 92.30);

    fn shot(id: i64, t: i64, at: Option<(f64, f64)>, city: &str) -> Dated {
        Dated { asset_id: id, taken_at: t, at, city: city.into(), country: if city.is_empty() { String::new() } else { "Bangladesh".into() } }
    }

    #[test]
    fn gaps_trips_and_small_groups() {
        let t0 = crate::query::date_to_unix("2023-02-10").unwrap();
        let mut all = Vec::new();
        let mut id = 0;
        let mut add = |all: &mut Vec<Dated>, t: i64, n: usize, at: Option<(f64, f64)>, city: &str| {
            for k in 0..n {
                id += 1;
                all.push(shot(id, t + 600 * k as i64, at, city));
            }
        };
        // Home, twelve pictures on one evening: one event.
        add(&mut all, t0 + 18 * 3600, 12, Some(DHAKA), "Dhaka");
        // Two stray pictures the next morning: too few.
        add(&mut all, t0 + DAY + 9 * 3600, 2, Some(DHAKA), "Dhaka");
        // Three days away, two towns within reach of each other: one trip.
        add(&mut all, t0 + 3 * DAY + 10 * 3600, 6, Some(COX), "Cox's Bazar");
        add(&mut all, t0 + 4 * DAY + 10 * 3600, 6, Some(COX), "Cox's Bazar");
        add(&mut all, t0 + 5 * DAY + 10 * 3600, 3, Some(TEKNAF), "Teknaf");
        // Home again on two days running: two events, not a trip.
        add(&mut all, t0 + 7 * DAY + 10 * 3600, 5, Some(DHAKA), "Dhaka");
        add(&mut all, t0 + 8 * DAY + 10 * 3600, 5, Some(DHAKA), "Dhaka");
        // No place at all: time alone decides.
        add(&mut all, t0 + 20 * DAY, 4, None, "");
        let groups = group(&all);
        assert_eq!(groups.iter().map(|g| g.assets.len()).collect::<Vec<_>>(), [12, 15, 5, 5, 4]);
        assert_eq!(groups[0].place.as_deref(), Some("Dhaka, Bangladesh"));
        assert_eq!(groups[1].place.as_deref(), Some("Cox's Bazar, Bangladesh"));
        assert_eq!(groups[4].place, None);
        assert_eq!(dates(groups[1].start, groups[1].end), "13 to 15 Feb 2023");
        assert_eq!(dates(groups[0].start, groups[0].end), "10 Feb 2023");
        // A jump of 300 km within the hour gap rule: the same afternoon, two events.
        let flight = [shot(1, t0, Some(DHAKA), "Dhaka"), shot(2, t0 + 60, Some(DHAKA), "Dhaka"), shot(3, t0 + 120, Some(DHAKA), "Dhaka"), shot(4, t0 + 180, Some(DHAKA), "Dhaka"), shot(5, t0 + 3 * 3600, Some(COX), "Cox's Bazar"), shot(6, t0 + 3 * 3600 + 60, Some(COX), "Cox's Bazar"), shot(7, t0 + 3 * 3600 + 120, Some(COX), "Cox's Bazar"), shot(8, t0 + 3 * 3600 + 180, Some(COX), "Cox's Bazar")];
        assert_eq!(group(&flight).len(), 2);
        assert!(group(&[]).is_empty());
    }

    #[test]
    fn labels_and_words() {
        let d = |s: &str| crate::query::date_to_unix(s).unwrap();
        assert_eq!(dates(d("2023-01-28"), d("2023-02-02")), "28 Jan to 2 Feb 2023");
        assert_eq!(dates(d("2022-12-30"), d("2023-01-02") + 3600), "30 Dec 2022 to 2 Jan 2023");
        let captions = ["A woman standing on a beach.", "Two children playing on the beach", "A boat on the beach at sunset.", "A dog."];
        assert_eq!(top_words(captions.iter().copied(), 5), ["beach"]);
        assert_eq!(summary(4, &["beach".into()], &["person".into(), "boat".into()]), "4 pictures. Captions mention: beach. Objects seen: person, boat.");
        assert!((km(DHAKA, COX) - 312.0).abs() < 15.0);
    }
}

#[cfg(test)]
mod timing {
    use super::*;

    /// `cargo test --release -p smriti-core fifty_thousand -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn fifty_thousand() {
        let all: Vec<Dated> = (0..50_000i64).map(|i| Dated { asset_id: i, taken_at: 1_500_000_000 + i * 1800 + (i / 12) * 40_000, at: Some((23.0 + (i / 600) as f64 * 0.01, 90.0)), city: format!("c{}", i / 600), country: "X".into() }).collect();
        let t = std::time::Instant::now();
        let groups = group(&all);
        println!("{} events from {} pictures in {:.0} ms", groups.len(), all.len(), t.elapsed().as_secs_f64() * 1e3);
    }
}
