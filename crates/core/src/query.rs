//! Reading a query with fixed rules: the parts that say when, where, with which camera and
//! what sort of picture are taken out and become filters; what is left is what the picture
//! shows. English and Bengali. No model is involved, so the same query always reads the same.
use crate::keywords::fold;
use crate::roles::ParsedQuery;
use crate::{AppliedFilter, Filters};

/// One place of a folder under every name a query may use for it.
#[derive(Clone, Debug, Default)]
pub struct PlaceNames {
    /// The name as the index stores it: a city, a region or a country, in English.
    pub value: String,
    /// That name and its other spellings (the Bengali name, where one is known).
    pub names: Vec<String>,
}

/// What a folder's own pictures offer to filter by. A place or camera that no picture has
/// is never taken out of a query: "Paris" stays a word to look for unless a picture was
/// taken there.
#[derive(Clone, Debug, Default)]
pub struct Vocabulary {
    pub places: Vec<PlaceNames>,
    /// Camera models, as the picture files name them.
    pub cameras: Vec<String>,
}

/// Parts the rules must leave in the query as plain words: the user removed that filter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Skip {
    pub date: bool,
    pub place: bool,
    pub camera: bool,
    pub kind: bool,
}

/// Days since 1 January 1970 of a date in the Gregorian calendar.
pub fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468
}

/// The date of a day counted from 1 January 1970.
pub fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

fn month_length(y: i64, m: i64) -> i64 {
    days_from_civil(if m == 12 { y + 1 } else { y }, if m == 12 { 1 } else { m + 1 }, 1) - days_from_civil(y, m, 1)
}

/// The first second of an ISO date (YYYY-MM-DD), as Unix seconds. None if it is not a date.
pub fn date_to_unix(iso: &str) -> Option<i64> {
    let mut parts = iso.split('-').map(|p| p.parse::<i64>().ok());
    let (y, m, d) = (parts.next()??, parts.next()??, parts.next()??);
    (parts.next().is_none() && (1..=12).contains(&m) && (1..=month_length(y, m)).contains(&d)).then(|| days_from_civil(y, m, d) * 86_400)
}

fn iso(y: i64, m: i64, d: i64) -> String {
    format!("{y:04}-{m:02}-{d:02}")
}

struct Token {
    raw: String,
    /// Lower case, Bengali digits as 0 to 9, one spelling per Bengali letter, no punctuation
    /// at either end.
    low: String,
    used: bool,
}

fn bengali(c: char) -> bool {
    ('\u{0980}'..='\u{09FF}').contains(&c)
}

fn low(word: &str) -> String {
    let folded: String = fold(word).chars().map(|c| if ('০'..='৯').contains(&c) { char::from(b'0' + (c as u32 - '০' as u32) as u8) } else { c }).collect();
    folded.to_lowercase().trim_matches(|c: char| !c.is_alphanumeric() && !bengali(c)).to_owned()
}

/// "2023", "২০২৩", "2023-এ", "২০২৩ সালে" as one word: the year.
fn year(t: &str) -> Option<i64> {
    let digits: String = t.chars().take_while(char::is_ascii_digit).collect();
    let rest = &t[digits.len()..];
    let y: i64 = digits.parse().ok()?;
    (digits.len() == 4 && (1900..=2099).contains(&y) && rest.chars().all(|c| c == '-' || bengali(c))).then_some(y)
}

const MONTHS: [(&str, &str); 12] =
    [("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may", "may"), ("june", "jun"), ("july", "jul"), ("august", "aug"), ("september", "sep"), ("october", "oct"), ("november", "nov"), ("december", "dec")];
const MONTHS_BN: [&[&str]; 12] =
    [&["জানুয়ারি", "জানুয়ারী"], &["ফেব্রুয়ারি", "ফেব্রুয়ারী"], &["মার্চ"], &["এপ্রিল"], &["মে"], &["জুন"], &["জুলাই"], &["আগস্ট", "অগাস্ট"], &["সেপ্টেম্বর"], &["অক্টোবর"], &["নভেম্বর"], &["ডিসেম্বর"]];

/// A month name. It counts only beside a year: "may" and "march" are also plain words.
fn month(t: &str) -> Option<i64> {
    if let Some(i) = MONTHS.iter().position(|(full, short)| t == *full || t == *short || (t.len() == 4 && t == "sept" && *short == "sep")) {
        return Some(i as i64 + 1);
    }
    // Bengali adds endings to the word (জানুয়ারিতে), so the beginning is compared; the two
    // short names are also the beginning of everyday words (মেয়ে), so they must match whole.
    MONTHS_BN.iter().position(|names| names.iter().any(|n| { let n = fold(n); if n.chars().count() <= 3 { t == n } else { t.starts_with(&n) } })).map(|i| i as i64 + 1)
}

const KINDS: [(&str, &[&str]); 4] = [
    ("screenshot", &["screenshot", "screenshots", "স্ক্রিনশট"]),
    ("document", &["document", "documents", "scan", "scans", "ডকুমেন্ট", "দলিল", "নথি"]),
    ("photo", &["photo", "photos", "photograph", "photographs", "ফটো"]),
    ("graphic", &["graphic", "graphics", "poster", "posters", "drawing", "drawings", "illustration", "illustrations", "পোস্টার", "গ্রাফিক"]),
];

fn kind(t: &str) -> Option<&'static str> {
    KINDS.iter().find(|(_, words)| words.iter().any(|w| if w.is_ascii() { t == *w } else { t.starts_with(&fold(w)) })).map(|(k, _)| *k)
}

/// Mark the token before `i` as used if it is one of the small words that lead up to a filter.
fn take_before(tokens: &mut [Token], i: usize, words: &[&str]) {
    if i > 0 && !tokens[i - 1].used && words.contains(&tokens[i - 1].low.as_str()) {
        tokens[i - 1].used = true;
    }
}

fn is(tokens: &[Token], i: usize, words: &[&str]) -> bool {
    tokens.get(i).is_some_and(|t| !t.used && words.iter().any(|w| if w.is_ascii() { t.low == *w } else { t.low.starts_with(&fold(w)) }))
}

fn dates(tokens: &mut [Token], today: (i64, i64, i64), out: &mut ParsedQuery) {
    let whole_year = |a: i64, b: i64| (Some(iso(a.min(b), 1, 1)), Some(iso(a.max(b), 12, 31)));
    let n = tokens.len();
    // "2019 to 2021", "২০১৯ থেকে ২০২১ পর্যন্ত", "2019-2021".
    for i in 0..n {
        if let Some((a, b)) = tokens[i].low.split_once(['-', '–']).and_then(|(a, b)| Some((year(a)?, year(b).filter(|_| b.len() == 4)?))) {
            (out.after, out.before) = whole_year(a, b);
            tokens[i].used = true;
            take_before(tokens, i, &["from", "between", "in", "during"]);
            return;
        }
        if let (Some(a), true, Some(b)) = (year(&tokens[i].low), is(tokens, i + 1, &["to", "until", "through", "and", "থেকে"]) || tokens.get(i + 1).is_some_and(|t| t.raw == "-" || t.raw == "–"), tokens.get(i + 2).and_then(|t| year(&t.low))) {
            (out.after, out.before) = whole_year(a, b);
            tokens[i..=i + 2].iter_mut().for_each(|t| t.used = true);
            if is(tokens, i + 3, &["পর্যন্ত"]) {
                tokens[i + 3].used = true;
            }
            take_before(tokens, i, &["from", "between", "in", "during"]);
            return;
        }
    }
    // One year, perhaps with a month beside it, perhaps as "after 2020" or "২০২০ সালের আগে".
    if let Some(i) = (0..n).find(|&i| year(&tokens[i].low).is_some()) {
        let y = year(&tokens[i].low).expect("found above");
        tokens[i].used = true;
        let mut end = i;
        if is(tokens, i + 1, &["সাল", "এর"]) {
            tokens[i + 1].used = true;
            end = i + 1;
        }
        let beside = [i.checked_sub(1), Some(end + 1)].into_iter().flatten().find(|&j| j < n && !tokens[j].used && month(&tokens[j].low).is_some());
        if let Some(j) = beside {
            let m = month(&tokens[j].low).expect("checked above");
            tokens[j].used = true;
            (out.after, out.before) = (Some(iso(y, m, 1)), Some(iso(y, m, month_length(y, m))));
            take_before(tokens, i.min(j), &["in", "from", "during", "of"]);
        } else if is(tokens, end + 1, &["পর"]) || i > 0 && is(tokens, i - 1, &["after"]) {
            out.after = Some(iso(y + 1, 1, 1));
            tokens[if is(tokens, end + 1, &["পর"]) { end + 1 } else { i - 1 }].used = true;
        } else if is(tokens, end + 1, &["আগে"]) || i > 0 && is(tokens, i - 1, &["before"]) {
            out.before = Some(iso(y - 1, 12, 31));
            tokens[if is(tokens, end + 1, &["আগে"]) { end + 1 } else { i - 1 }].used = true;
        } else if i > 0 && is(tokens, i - 1, &["since"]) {
            out.after = Some(iso(y, 1, 1));
            tokens[i - 1].used = true;
        } else {
            (out.after, out.before) = whole_year(y, y);
            take_before(tokens, i, &["in", "from", "during", "of"]);
        }
        return;
    }
    // "last year", "গত বছর", "this month", "আজ".
    let (y, m, d) = today;
    for i in 0..n {
        let first = if is(tokens, i, &["last", "গত"]) { -1 } else if is(tokens, i, &["this", "এই", "এ"]) { 0 } else { continue };
        let range = if is(tokens, i + 1, &["year", "বছর"]) {
            whole_year(y + first, y + first)
        } else if is(tokens, i + 1, &["month", "মাস"]) {
            let (my, mm) = if first == 0 { (y, m) } else if m == 1 { (y - 1, 12) } else { (y, m - 1) };
            (Some(iso(my, mm, 1)), Some(iso(my, mm, month_length(my, mm))))
        } else {
            continue;
        };
        (out.after, out.before) = range;
        tokens[i].used = true;
        tokens[i + 1].used = true;
        take_before(tokens, i, &["from", "in", "during"]);
        return;
    }
    for i in 0..n {
        let back = if is(tokens, i, &["today", "আজ"]) && (tokens[i].low == "today" || ["আজ", "আজকে", "আজকের"].contains(&tokens[i].low.as_str())) {
            0
        } else if is(tokens, i, &["yesterday", "গতকাল"]) {
            1
        } else {
            continue;
        };
        let (y, m, d) = civil_from_days(days_from_civil(y, m, d) - back);
        (out.after, out.before) = (Some(iso(y, m, d)), Some(iso(y, m, d)));
        tokens[i].used = true;
        return;
    }
}

/// Where a name's words stand in the query, if they do: the index of the first.
fn find(tokens: &[Token], name: &str) -> Option<(usize, usize)> {
    let words: Vec<String> = name.split_whitespace().map(low).filter(|w| !w.is_empty()).collect();
    if words.is_empty() || words.iter().map(|w| w.chars().count()).sum::<usize>() < 3 {
        return None;
    }
    (0..tokens.len().saturating_sub(words.len() - 1)).find(|&i| {
        words.iter().enumerate().all(|(k, w)| {
            let t = &tokens[i + k];
            // Bengali adds its endings to the last word of a name: ঢাকা, ঢাকায়, ঢাকার.
            !t.used && (t.low == *w || (k + 1 == words.len() && w.chars().any(bengali) && t.low.starts_with(w.as_str())))
        })
    }).map(|i| (i, words.len()))
}

/// Take a query apart. `today` is the date (year, month, day) that "last year" counts from.
pub fn parse(query: &str, today: (i64, i64, i64), vocabulary: &Vocabulary, skip: Skip) -> ParsedQuery {
    let mut tokens: Vec<Token> = query.split_whitespace().map(|w| Token { raw: w.to_owned(), low: low(w), used: false }).collect();
    let mut out = ParsedQuery::default();
    if !skip.date {
        dates(&mut tokens, today, &mut out);
    }
    if !skip.place {
        // The longest name first, so "New York" is not read as "York".
        let mut names: Vec<(&str, &str)> = vocabulary.places.iter().flat_map(|p| p.names.iter().map(move |n| (p.value.as_str(), n.as_str()))).collect();
        names.sort_by_key(|(_, n)| std::cmp::Reverse(n.chars().count()));
        if let Some((value, (i, len))) = names.iter().find_map(|(value, name)| Some((*value, find(&tokens, name)?))) {
            tokens[i..i + len].iter_mut().for_each(|t| t.used = true);
            take_before(&mut tokens, i, &["in", "at", "near", "from"]);
            out.place = Some(value.to_owned());
        }
    }
    if !skip.camera {
        let mut models: Vec<&String> = vocabulary.cameras.iter().collect();
        models.sort_by_key(|m| std::cmp::Reverse(m.len()));
        if let Some((model, (i, len))) = models.iter().find_map(|m| Some((*m, find(&tokens, m)?))) {
            tokens[i..i + len].iter_mut().for_each(|t| t.used = true);
            take_before(&mut tokens, i, &["with", "on", "from", "by"]);
            out.camera = Some(model.clone());
        }
    }
    if !skip.kind {
        // Only when the query says so outright ("only screenshots", "স্ক্রিনশট ছাড়া"): in
        // "a screenshot of a web page" the word describes the picture and stays.
        for i in 0..tokens.len() {
            let Some(k) = kind(&tokens[i].low).filter(|_| !tokens[i].used) else { continue };
            let before = |words: &[&str]| i > 0 && is(&tokens, i - 1, words);
            let (wanted, other) = if before(&["only", "just", "শুধু", "কেবল"]) {
                (true, i - 1)
            } else if is(&tokens, i + 1, &["only"]) {
                (true, i + 1)
            } else if before(&["no", "without", "hide", "not", "except"]) {
                (false, i - 1)
            } else if is(&tokens, i + 1, &["ছাড়া", "বাদে", "বাদ"]) {
                (false, i + 1)
            } else {
                continue;
            };
            tokens[i].used = true;
            tokens[other].used = true;
            if wanted {
                out.kind = Some(k.to_owned());
            } else {
                out.not_kind = Some(k.to_owned());
            }
            break;
        }
    }
    out.visual_query = tokens.iter().filter(|t| !t.used).map(|t| t.raw.as_str()).collect::<Vec<_>>().join(" ");
    out
}

/// A date range in words: "2023", "February 2024", "from 3 Mar 2021", "2019 to 2021".
fn date_label(after: Option<&str>, before: Option<&str>) -> String {
    let parts = |d: &str| -> Option<(i64, i64, i64)> {
        date_to_unix(d)?;
        let mut p = d.split('-').map(|x| x.parse::<i64>().unwrap_or(0));
        Some((p.next()?, p.next()?, p.next()?))
    };
    let name = |m: i64| {
        let full = MONTHS[(m - 1) as usize].0;
        format!("{}{}", full[..1].to_uppercase(), &full[1..])
    };
    let day = |(y, m, d): (i64, i64, i64)| format!("{d} {} {y}", &name(m)[..3]);
    match (after.and_then(parts), before.and_then(parts)) {
        (Some(a), Some(b)) if a.0 == b.0 && (a.1, a.2, b.1, b.2) == (1, 1, 12, 31) => a.0.to_string(),
        (Some(a), Some(b)) if (a.1, a.2, b.1, b.2) == (1, 1, 12, 31) => format!("{} to {}", a.0, b.0),
        (Some(a), Some(b)) if (a.0, a.1) == (b.0, b.1) && a.2 == 1 && b.2 == month_length(b.0, b.1) => format!("{} {}", name(a.1), a.0),
        (Some(a), Some(b)) if a == b => day(a),
        (Some(a), Some(b)) => format!("{} to {}", day(a), day(b)),
        (Some(a), None) => format!("from {}", day(a)),
        (None, Some(b)) => format!("until {}", day(b)),
        (None, None) => String::new(),
    }
}

/// The filters a search runs with: what the filter bar says, and for anything it leaves
/// open, what was read out of the query. Returned with one chip per filter.
pub fn combine(parsed: &ParsedQuery, chosen: &Filters) -> (Filters, Vec<AppliedFilter>) {
    // An API may call a graphic a drawing.
    let kind_name = |k: &String| if k == "drawing" { "graphic".to_owned() } else { k.clone() };
    let mut chips = Vec::new();
    let mut chip = |field: &str, label: String, from_query: bool| chips.push(AppliedFilter { field: field.into(), label, from_query });
    let dates_chosen = chosen.after.is_some() || chosen.before.is_some();
    let (after, before) = if dates_chosen { (chosen.after.clone(), chosen.before.clone()) } else { (parsed.after.clone(), parsed.before.clone()) };
    let label = date_label(after.as_deref(), before.as_deref());
    if !label.is_empty() {
        chip("date", label, !dates_chosen);
    }
    let place = chosen.place.clone().or_else(|| parsed.place.clone());
    if let Some(p) = &place {
        chip("place", p.clone(), chosen.place.is_none());
    }
    let camera = chosen.camera.clone().or_else(|| parsed.camera.clone());
    if let Some(c) = &camera {
        chip("camera", c.clone(), chosen.camera.is_none());
    }
    let kind_chosen = chosen.kind.is_some() || chosen.not_kind.is_some();
    let (kind, not_kind) = if kind_chosen { (chosen.kind.clone(), chosen.not_kind.clone()) } else { (parsed.kind.as_ref().map(kind_name), parsed.not_kind.as_ref().map(kind_name)) };
    if let Some(k) = &kind {
        chip("kind", format!("{k}s only"), !kind_chosen);
    } else if let Some(k) = &not_kind {
        chip("kind", format!("no {k}s"), !kind_chosen);
    }
    if chosen.event.is_some() {
        // Whoever knows the event puts its title here.
        chip("event", "one event".to_owned(), false);
    }
    (Filters { after, before, place, camera, kind, not_kind, event: chosen.event.clone() }, chips)
}

/// Today's date, from the clock, for "last year".
pub fn today() -> (i64, i64, i64) {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    civil_from_days(secs.div_euclid(86_400))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocabulary() -> Vocabulary {
        Vocabulary {
            places: vec![
                PlaceNames { value: "Dhaka".into(), names: vec!["Dhaka".into(), "ঢাকা".into()] },
                PlaceNames { value: "Cox's Bazar".into(), names: vec!["Cox's Bazar".into(), "কক্সবাজার".into()] },
                PlaceNames { value: "Bangladesh".into(), names: vec!["Bangladesh".into(), "বাংলাদেশ".into()] },
            ],
            cameras: vec!["iPhone 13 Pro".into(), "Canon EOS 80D".into()],
        }
    }

    fn read(q: &str) -> (String, Option<String>, Option<String>, Option<String>) {
        let p = parse(q, (2026, 12, 9), &vocabulary(), Skip::default());
        (p.visual_query, p.after, p.before, p.place)
    }

    fn range(a: &str, b: &str) -> (Option<String>, Option<String>) {
        (Some(a.into()), Some(b.into()))
    }

    #[test]
    fn years_months_and_ranges() {
        let got = |q: &str| {
            let r = read(q);
            (r.0, (r.1, r.2))
        };
        assert_eq!(got("beach 2023"), ("beach".into(), range("2023-01-01", "2023-12-31")));
        assert_eq!(got("সমুদ্র সৈকত ২০২৩"), ("সমুদ্র সৈকত".into(), range("2023-01-01", "2023-12-31")));
        assert_eq!(got("২০২৩ সালে সমুদ্র সৈকত"), ("সমুদ্র সৈকত".into(), range("2023-01-01", "2023-12-31")));
        assert_eq!(got("wedding in February 2024"), ("wedding".into(), range("2024-02-01", "2024-02-29")));
        assert_eq!(got("ফেব্রুয়ারি ২০২৩ এর বিয়ে"), ("বিয়ে".into(), range("2023-02-01", "2023-02-28")));
        assert_eq!(got("trips from 2019 to 2021"), ("trips".into(), range("2019-01-01", "2021-12-31")));
        assert_eq!(got("২০১৯ থেকে ২০২১ পর্যন্ত ভ্রমণ"), ("ভ্রমণ".into(), range("2019-01-01", "2021-12-31")));
        assert_eq!(got("snow 2019-2021"), ("snow".into(), range("2019-01-01", "2021-12-31")));
        assert_eq!(got("birthday last year"), ("birthday".into(), range("2025-01-01", "2025-12-31")));
        assert_eq!(got("গত বছরের জন্মদিন"), ("জন্মদিন".into(), range("2025-01-01", "2025-12-31")));
        assert_eq!(got("this month"), ("".into(), range("2026-12-01", "2026-12-31")));
        assert_eq!(got("dog after 2020"), ("dog".into(), (Some("2021-01-01".into()), None)));
        assert_eq!(got("২০২০ সালের আগে"), ("".into(), (None, Some("2019-12-31".into()))));
        assert_eq!(got("yesterday"), ("".into(), range("2026-12-08", "2026-12-08")));
        // Not dates: a month without a year, a number that is not a year, a house number.
        assert_eq!(got("a walk in may"), ("a walk in may".into(), (None, None)));
        assert_eq!(got("মেয়ে ২০ টাকা 12345"), ("মেয়ে ২০ টাকা 12345".into(), (None, None)));
    }

    #[test]
    fn places_cameras_and_kinds() {
        assert_eq!(read("rain in Dhaka 2022"), ("rain".into(), Some("2022-01-01".into()), Some("2022-12-31".into()), Some("Dhaka".into())));
        assert_eq!(read("ঢাকায় বৃষ্টি").3.as_deref(), Some("Dhaka"));
        assert_eq!(read("ঢাকায় বৃষ্টি").0, "বৃষ্টি");
        assert_eq!(read("sunset at cox's bazar"), ("sunset".into(), None, None, Some("Cox's Bazar".into())));
        // A place no picture has stays a word.
        assert_eq!(read("eiffel tower in Paris"), ("eiffel tower in Paris".into(), None, None, None));
        let p = parse("portraits with iphone 13 pro", (2026, 1, 1), &vocabulary(), Skip::default());
        assert_eq!((p.visual_query.as_str(), p.camera.as_deref()), ("portraits", Some("iPhone 13 Pro")));
        let p = parse("only screenshots 2024", (2026, 1, 1), &vocabulary(), Skip::default());
        assert_eq!((p.visual_query.as_str(), p.kind.as_deref(), p.after.as_deref()), ("", Some("screenshot"), Some("2024-01-01")));
        let p = parse("বিড়াল স্ক্রিনশট ছাড়া", (2026, 1, 1), &vocabulary(), Skip::default());
        assert_eq!((p.visual_query.as_str(), p.not_kind.as_deref()), ("বিড়াল", Some("screenshot")));
        let p = parse("a screenshot of a web page", (2026, 1, 1), &vocabulary(), Skip::default());
        assert_eq!((p.visual_query.as_str(), p.kind), ("a screenshot of a web page", None));
        // A removed filter leaves its words in the query.
        let p = parse("rain in Dhaka 2022", (2026, 1, 1), &vocabulary(), Skip { date: true, place: true, ..Skip::default() });
        assert_eq!((p.visual_query.as_str(), p.after, p.place), ("rain in Dhaka 2022", None, None));
    }

    #[test]
    fn filters_and_their_chips() {
        let parsed = parse("only screenshots in Dhaka February 2024", (2026, 1, 1), &vocabulary(), Skip::default());
        let (filters, chips) = combine(&parsed, &Filters::default());
        assert_eq!((filters.after.as_deref(), filters.before.as_deref(), filters.place.as_deref(), filters.kind.as_deref()), (Some("2024-02-01"), Some("2024-02-29"), Some("Dhaka"), Some("screenshot")));
        assert_eq!(chips.iter().map(|c| (c.field.as_str(), c.label.as_str(), c.from_query)).collect::<Vec<_>>(), [("date", "February 2024", true), ("place", "Dhaka", true), ("kind", "screenshots only", true)]);
        // The filter bar wins over the query.
        let chosen = Filters { after: Some("2020-01-01".into()), before: Some("2021-12-31".into()), not_kind: Some("document".into()), ..Filters::default() };
        let (filters, chips) = combine(&parsed, &chosen);
        assert_eq!((filters.after.as_deref(), filters.kind, filters.not_kind.as_deref()), (Some("2020-01-01"), None, Some("document")));
        assert_eq!(chips.iter().map(|c| (c.label.as_str(), c.from_query)).collect::<Vec<_>>(), [("2020 to 2021", false), ("Dhaka", true), ("no documents", false)]);
        assert_eq!(date_label(Some("2021-03-03"), None), "from 3 Mar 2021");
    }

    #[test]
    fn calendar() {
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(civil_from_days(days_from_civil(2024, 2, 29)), (2024, 2, 29));
        assert_eq!(date_to_unix("2023-01-01"), Some(1_672_531_200));
        assert_eq!(date_to_unix("2023-02-30"), None);
        assert_eq!(date_to_unix("last year"), None);
    }
}
