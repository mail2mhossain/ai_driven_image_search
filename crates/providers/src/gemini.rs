//! Google Gemini: the Interactions API, and the embedding model that takes pictures and text.
use crate::chat::{Answer, Ask, Chat, Link, tokens};
use crate::outbound::OutboundImage;
use crate::registry::{EngineInfo, ModelInfo};
use crate::transport::{Policy, Request, call};
use serde_json::{Value, json};
use smriti_core::roles::{EngineError, EngineResult, ErrorKind, Role};

const ROLES: &[Role] = &Role::ALL;

// A picture up to 768 pixels a side counts as one tile of 258 tokens.
const fn gemini(id: &'static str, label: &'static str, usd_in: f64, usd_out: f64, note: &'static str) -> ModelInfo {
    ModelInfo { id, label, roles: ROLES, usd_in, usd_out, image_tokens: 258, files: &[], available: true, note }
}

pub static INFO: EngineInfo = EngineInfo {
    id: "gemini",
    name: "Google Gemini",
    api: true,
    models: &[
        gemini("gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite", 0.30, 2.50, "The cheapest current Gemini."),
        // The price from 1 January 2027; half that until then.
        gemini("gemini-3.8-flash", "Gemini 3.8 Flash", 1.50, 7.50, "About four times the price of Flash-Lite."),
    ],
    retention: "Smriti sends requests one at a time and asks Google not to store them. What Google keeps and uses depends on the plan the key belongs to; its terms say which.",
};

pub const URL: &str = "https://generativelanguage.googleapis.com/v1beta/interactions";
pub const REVISION: &str = "2026-05-20";
pub const EMBEDDING_MODEL: &str = "gemini-embedding-2";
/// US dollars for one picture, and per million text tokens.
pub const EMBEDDING_USD: (f64, f64) = (0.00012, 0.20);

fn auth(key: &str) -> Vec<(&'static str, String)> {
    vec![("x-goog-api-key", key.to_owned())]
}

pub fn request(key: &str, model: &str, ask: &Ask) -> Request {
    let mut input: Vec<Value> = ask.images.iter().map(|i| json!({"type": "image", "data": i.base64(), "mime_type": "image/jpeg"})).collect();
    input.push(json!({"type": "text", "text": ask.prompt}));
    // "minimal" exists on the Flash-Lite models only; the others start at "low".
    let thinking = if model.contains("flash-lite") { "minimal" } else { "low" };
    let mut body = json!({"model": model, "input": input, "generation_config": {"thinking_level": thinking}, "store": false});
    if let Some((_, schema)) = &ask.schema {
        body["response_format"] = json!({"type": "text", "mime_type": "application/json", "schema": schema});
    }
    let mut headers = auth(key);
    headers.push(("api-revision", REVISION.into()));
    Request { url: URL.into(), headers, body }
}

pub fn read(v: &Value) -> EngineResult<Answer> {
    let text_of = |items: &Value| -> Vec<String> { items.as_array().into_iter().flatten().filter(|c| c["type"] == "text").filter_map(|c| c["text"].as_str()).map(str::to_owned).collect() };
    // The answer is in the steps of type "model_output". An earlier revision of the API
    // put the same content objects in a top-level "outputs" list.
    let mut text: Vec<String> = v["steps"].as_array().into_iter().flatten().filter(|s| s["type"] == "model_output").flat_map(|s| text_of(&s["content"])).collect();
    if text.is_empty() {
        text = text_of(&v["outputs"]);
    }
    if text.is_empty() {
        let status = v["status"].as_str().unwrap_or("unknown");
        return Err(EngineError::new(ErrorKind::BadReply, format!("Gemini's answer held no text (status: {status}).")));
    }
    let u = &v["usage"];
    Ok(Answer { text: text.join("\n"), input_tokens: tokens(&u["total_input_tokens"]), output_tokens: tokens(&u["total_output_tokens"]) + tokens(&u["total_thought_tokens"]) })
}

pub struct Client(pub Link);

impl Chat for Client {
    fn ask(&self, ask: &Ask, policy: Policy) -> EngineResult<Answer> {
        let l = &self.0;
        read(&call(l.transport.as_ref(), &l.limiter, INFO.id, INFO.name, &request(&l.key, l.model.id, ask), policy)?)
    }
}

/// What to embed. The model takes no task type; a query and a document are told apart by
/// the prefix its guide gives.
pub enum Embed<'a> {
    Picture(&'a OutboundImage),
    Query(&'a str),
    Document(&'a str),
}

pub fn embedding_request(key: &str, what: &Embed, dimensions: usize) -> Request {
    let part = match what {
        Embed::Picture(i) => json!({"inline_data": {"mime_type": "image/jpeg", "data": i.base64()}}),
        Embed::Query(q) => json!({"text": format!("task: search result | query: {q}")}),
        Embed::Document(d) => json!({"text": format!("title: none | text: {d}")}),
    };
    Request {
        url: format!("https://generativelanguage.googleapis.com/v1beta/models/{EMBEDDING_MODEL}:embedContent"),
        headers: auth(key),
        body: json!({"model": format!("models/{EMBEDDING_MODEL}"), "content": {"parts": [part]}, "output_dimensionality": dimensions}),
    }
}

pub fn read_embedding(v: &Value) -> EngineResult<Vec<f32>> {
    // One embedding arrives as "embedding"; the client libraries show a list, "embeddings".
    let values = if v["embedding"]["values"].is_array() { &v["embedding"]["values"] } else { &v["embeddings"][0]["values"] };
    let vector: Vec<f32> = values.as_array().into_iter().flatten().filter_map(|x| x.as_f64()).map(|x| x as f32).collect();
    if vector.is_empty() {
        return Err(EngineError::new(ErrorKind::BadReply, "Gemini's answer held no vector."));
    }
    Ok(vector)
}
