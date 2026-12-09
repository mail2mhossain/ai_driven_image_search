//! The four roles, served by any API that can be asked a question about pictures. Each
//! client implements `Chat`; the prompts and the reading of the answers are here, once.
use crate::outbound::{Consent, OutboundImage, prepare};
use crate::registry::ModelInfo;
use crate::router::UsageSink;
use crate::transport::Policy;
use image::RgbImage;
use serde_json::{Value, json};
use smriti_core::roles::*;

pub struct Ask<'a> {
    pub prompt: &'a str,
    /// Sent before the prompt, in this order.
    pub images: &'a [OutboundImage],
    /// A name and a JSON Schema the answer must follow.
    pub schema: Option<(&'static str, Value)>,
    /// Room for the answer itself, without any thinking.
    pub max_tokens: u32,
}

pub struct Answer {
    pub text: String,
    pub input_tokens: u32,
    pub output_tokens: u32,
}

pub trait Chat: Send + Sync {
    fn ask(&self, ask: &Ask, policy: Policy) -> EngineResult<Answer>;
}

/// What a client needs to reach its API.
pub struct Link {
    pub key: String,
    pub model: &'static ModelInfo,
    pub transport: std::sync::Arc<dyn crate::transport::Transport>,
    pub limiter: std::sync::Arc<crate::transport::Limiter>,
}

pub(crate) fn tokens(v: &Value) -> u32 {
    v.as_u64().unwrap_or(0) as u32
}

pub const DESCRIBE: &str = "Line 1: describe this photo in one sentence, for a photo search index. \
Line 2: any text visible in the photo, copied exactly in its own script, or the word none.";

fn object(properties: Value) -> Value {
    let required: Vec<&String> = properties.as_object().map(|m| m.keys().collect()).unwrap_or_default();
    json!({"type": "object", "properties": properties, "required": required, "additionalProperties": false})
}

fn strings() -> Value {
    json!({"type": "array", "items": {"type": "string"}})
}

/// The first JSON object in a reply, whatever is written around it.
fn json_in(text: &str) -> Option<Value> {
    let start = text.find('{')?;
    let end = text.rfind('}')?;
    serde_json::from_str(text.get(start..=end)?).ok()
}

fn unreadable(what: &str) -> EngineError {
    EngineError::new(ErrorKind::BadReply, format!("The answer for {what} could not be read."))
}

/// The two lines of a description. A model may label them or leave the second out.
pub fn read_description(text: &str) -> Option<(String, String)> {
    let clean = |line: &str| {
        let line = line.trim().trim_start_matches(['-', '*']).trim();
        let lower = line.to_ascii_lowercase();
        let rest = if lower.starts_with("line 1") || lower.starts_with("line 2") { line[6..].trim_start_matches([':', '.', ' ']) } else { line };
        rest.trim().trim_matches('"').to_owned()
    };
    let mut lines = text.lines().map(clean).filter(|l| !l.is_empty());
    let caption = lines.next()?;
    let seen = lines.collect::<Vec<_>>().join("\n");
    let none = matches!(seen.trim_end_matches('.').to_ascii_lowercase().as_str(), "" | "none" | "n/a");
    Some((caption, if none { String::new() } else { seen }))
}

/// Boxes from `{"boxes": [{"box_2d": [ymin, xmin, ymax, xmax]}]}` on a 0-1000 scale, as
/// x1 y1 x2 y2 in 0..1.
pub fn read_boxes(text: &str) -> Option<Vec<[f32; 4]>> {
    let v = json_in(text)?;
    let mut out = Vec::new();
    for b in v["boxes"].as_array()? {
        let n: Vec<f32> = b["box_2d"].as_array()?.iter().filter_map(|x| x.as_f64()).map(|x| (x as f32 / 1000.0).clamp(0.0, 1.0)).collect();
        if let [y1, x1, y2, x2] = n[..]
            && x2 > x1
            && y2 > y1
        {
            out.push([x1, y1, x2, y2]);
        }
    }
    Some(out)
}

/// The order from `{"order": [3, 1, 2]}` (numbered from 1), as positions from 0. Numbers out
/// of range or given twice are dropped, and pictures left out keep their place at the end.
pub fn read_order(text: &str, count: usize) -> Option<Vec<usize>> {
    let v = json_in(text)?;
    let mut order: Vec<usize> = Vec::new();
    for n in v["order"].as_array()?.iter().filter_map(|x| x.as_u64()) {
        let i = (n as usize).wrapping_sub(1);
        if i < count && !order.contains(&i) {
            order.push(i);
        }
    }
    if order.is_empty() && count > 0 {
        return None;
    }
    order.extend((0..count).filter(|i| !order.contains(i)).collect::<Vec<_>>());
    Some(order)
}

pub fn read_query(text: &str, query: &str) -> Option<ParsedQuery> {
    let v = json_in(text)?;
    let word = |k: &str| v[k].as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned);
    let list = |k: &str| v[k].as_array().map(|a| a.iter().filter_map(|x| x.as_str()).map(|s| s.trim().to_owned()).filter(|s| !s.is_empty()).collect()).unwrap_or_default();
    let date = |k: &str| word(k).filter(|d| d.len() == 10 && d.bytes().enumerate().all(|(i, b)| if i == 4 || i == 7 { b == b'-' } else { b.is_ascii_digit() }));
    Some(ParsedQuery {
        visual_query: word("visual_query").unwrap_or_else(|| query.trim().to_owned()),
        rewrites: list("rewrites"),
        sub_queries: list("sub_queries"),
        after: date("after"),
        before: date("before"),
        place: word("place"),
        kind: word("kind").filter(|k| ["photo", "screenshot", "document", "drawing"].contains(&k.as_str())),
        ..ParsedQuery::default()
    })
}

/// Today as YYYY-MM-DD (UTC), so "last year" in a query can be turned into dates.
fn today() -> String {
    let days = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() / 86_400).unwrap_or(0) as i64;
    // Civil date from a day count (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let (era, doe) = (z.div_euclid(146_097), z.rem_euclid(146_097));
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    format!("{:04}-{m:02}-{d:02}", yoe + era * 400 + i64::from(m <= 2))
}

/// An API serving the roles for one run: one model, one consent, one patience.
pub struct ApiEngine {
    pub chat: Box<dyn Chat>,
    pub engine: &'static str,
    pub model: &'static ModelInfo,
    pub consent: Consent,
    pub policy: Policy,
    pub sink: UsageSink,
}

impl ApiEngine {
    fn provenance(&self) -> Provenance {
        Provenance { engine: self.engine.to_owned(), model: self.model.id.to_owned() }
    }

    /// Ask, and enter what it used in the ledger.
    fn ask(&self, ask: &Ask) -> EngineResult<(String, Usage)> {
        let answer = self.chat.ask(ask, self.policy)?;
        let usage = crate::registry::usage(self.model, answer.input_tokens, answer.output_tokens);
        (self.sink)(self.engine, self.model.id, &usage);
        Ok((answer.text, usage))
    }
}

impl Describer for ApiEngine {
    fn describe(&self, picture: &RgbImage) -> EngineResult<Described> {
        let images = [prepare(picture, self.consent)?];
        let (text, usage) = self.ask(&Ask { prompt: DESCRIBE, images: &images, schema: None, max_tokens: 400 })?;
        let (caption, text) = read_description(&text).ok_or_else(|| unreadable("the description"))?;
        Ok(Described { caption, text, provenance: self.provenance(), usage })
    }
}

impl Grounder for ApiEngine {
    fn ground(&self, picture: &RgbImage, phrase: &str) -> EngineResult<Grounded> {
        let images = [prepare(picture, self.consent)?];
        let prompt = format!(
            "Find every instance of this in the picture: \"{phrase}\". Reply with JSON only: {{\"boxes\": [{{\"box_2d\": [ymin, xmin, ymax, xmax]}}]}}. \
The box_2d should be [ymin, xmin, ymax, xmax] normalized to 0-1000. Give an empty list if it is not in the picture."
        );
        let schema = object(json!({"boxes": {"type": "array", "items": object(json!({"box_2d": {"type": "array", "items": {"type": "integer"}}}))}}));
        let (text, usage) = self.ask(&Ask { prompt: &prompt, images: &images, schema: Some(("boxes", schema)), max_tokens: 400 })?;
        Ok(Grounded { boxes: read_boxes(&text).ok_or_else(|| unreadable("the boxes"))?, provenance: self.provenance(), usage })
    }
}

impl Reranker for ApiEngine {
    fn rerank(&self, query: &str, thumbs: &[RgbImage]) -> EngineResult<Reranked> {
        let images = thumbs.iter().map(|t| prepare(t, self.consent)).collect::<EngineResult<Vec<_>>>()?;
        let prompt = format!(
            "The {n} pictures above are numbered 1 to {n} in the order they were given. Order them from the best to the worst match for this photo search: \"{query}\". \
Reply with JSON only: {{\"order\": [numbers]}}, every number once.",
            n = images.len()
        );
        let schema = object(json!({"order": {"type": "array", "items": {"type": "integer"}}}));
        let (text, usage) = self.ask(&Ask { prompt: &prompt, images: &images, schema: Some(("order", schema)), max_tokens: 300 })?;
        Ok(Reranked { order: read_order(&text, thumbs.len()).ok_or_else(|| unreadable("the order"))?, provenance: self.provenance(), usage })
    }
}

impl QueryRewriter for ApiEngine {
    fn understand(&self, query: &str) -> EngineResult<Understood> {
        let prompt = format!(
            "Someone typed this into the search box of a photo app, in English or Bengali: \"{query}\". Today is {today}. Reply with JSON only, with these keys. \
visual_query: what the wanted pictures show, in English, leaving out dates and place names. \
rewrites: up to three other English phrasings of visual_query. \
sub_queries: the parts, in English, if the query asks for several separate things; otherwise an empty list. \
after and before: dates as YYYY-MM-DD if the query names a time; otherwise empty strings. \
place: the place name if one is given; otherwise an empty string. \
kind: photo, screenshot, document or drawing if the query says which; otherwise an empty string.",
            today = today()
        );
        let text_field = || json!({"type": "string"});
        let schema = object(json!({"visual_query": text_field(), "rewrites": strings(), "sub_queries": strings(), "after": text_field(), "before": text_field(), "place": text_field(), "kind": text_field()}));
        let (text, usage) = self.ask(&Ask { prompt: &prompt, images: &[], schema: Some(("query", schema)), max_tokens: 500 })?;
        Ok(Understood { parsed: read_query(&text, query).ok_or_else(|| unreadable("the query"))?, provenance: self.provenance(), usage })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptions() {
        assert_eq!(read_description("A red house on a hill.\nSMRITI 42").unwrap(), ("A red house on a hill.".into(), "SMRITI 42".into()));
        assert_eq!(read_description("Line 1: A cat.\n\nLine 2: none").unwrap(), ("A cat.".into(), String::new()));
        assert_eq!(read_description("A cat.").unwrap().1, "");
        assert_eq!(read_description("Line 1: সাইনবোর্ড\nLine 2: ঢাকা\nবাংলাদেশ").unwrap().1, "ঢাকা\nবাংলাদেশ");
        assert!(read_description("  \n").is_none());
    }

    #[test]
    fn boxes_orders_and_queries() {
        assert_eq!(read_boxes("```json\n{\"boxes\":[{\"box_2d\":[100,200,500,800]},{\"box_2d\":[5,5,5,5]}]}\n```").unwrap(), vec![[0.2, 0.1, 0.8, 0.5]]);
        assert_eq!(read_boxes("{\"boxes\":[]}").unwrap().len(), 0);
        assert!(read_boxes("no boxes here").is_none());
        assert_eq!(read_order("{\"order\":[3,1,3,9]}", 4).unwrap(), vec![2, 0, 1, 3]);
        assert!(read_order("{\"order\":[]}", 3).is_none());
        let q = read_query(r#"{"visual_query":"children playing football","rewrites":["kids playing soccer"],"sub_queries":[],"after":"2025-01-01","before":"last year","place":"Dhaka","kind":""}"#, "x").unwrap();
        assert_eq!((q.visual_query.as_str(), q.after.as_deref(), q.before, q.place.as_deref(), q.kind), ("children playing football", Some("2025-01-01"), None, Some("Dhaka"), None));
    }

    #[test]
    fn date() {
        let t = today();
        assert!(t.len() == 10 && t.as_str() >= "2026-12-01", "{t}");
    }
}
