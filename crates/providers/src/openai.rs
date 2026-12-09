//! OpenAI's Responses API, and its text embeddings.
use crate::chat::{Answer, Ask, Chat, Link, tokens};
use crate::registry::{EngineInfo, ModelInfo};
use crate::transport::{Policy, Request, call};
use serde_json::{Value, json};
use smriti_core::roles::{EngineError, EngineResult, ErrorKind, Role};

const ROLES: &[Role] = &Role::ALL;

// OpenAI counts a picture in 32-pixel patches times a factor per model. Its pages give no
// factor for these two models; 1.2, the factor of the model before them, is assumed.
const fn gpt(id: &'static str, label: &'static str, usd_in: f64, usd_out: f64, note: &'static str) -> ModelInfo {
    ModelInfo { id, label, roles: ROLES, usd_in, usd_out, image_tokens: 310, files: &[], available: true, note }
}

pub static INFO: EngineInfo = EngineInfo {
    id: "openai",
    name: "OpenAI",
    api: true,
    models: &[gpt("gpt-6-luna", "GPT-6 Luna", 0.10, 0.50, "The cheapest GPT."), gpt("gpt-6.1-terra", "GPT-6.1 Terra", 1.0, 5.0, "Ten times the price of Luna.")],
    retention: "Smriti sends requests one at a time and asks OpenAI not to store them. OpenAI keeps abuse-monitoring logs for up to 30 days by default. The cheaper batch route, which Smriti does not use, keeps data until it is deleted and cannot have zero data retention.",
};

pub const URL: &str = "https://api.openai.com/v1/responses";
pub const EMBEDDINGS_URL: &str = "https://api.openai.com/v1/embeddings";
/// US dollars per million tokens.
pub const EMBEDDING_MODELS: &[(&str, usize, f64)] = &[("text-embedding-3-small", 1536, 0.02), ("text-embedding-3-large", 3072, 0.13)];

fn auth(key: &str) -> Vec<(&'static str, String)> {
    vec![("authorization", format!("Bearer {key}"))]
}

pub fn request(key: &str, model: &str, ask: &Ask) -> Request {
    let mut content: Vec<Value> = ask.images.iter().map(|i| json!({"type": "input_image", "image_url": format!("data:image/jpeg;base64,{}", i.base64()), "detail": "auto"})).collect();
    content.push(json!({"type": "input_text", "text": ask.prompt}));
    let mut body = json!({
        "model": model,
        "input": [{"role": "user", "content": content}],
        // Both models list "none"; reasoning would count against max_output_tokens.
        "reasoning": {"effort": "none"},
        "max_output_tokens": ask.max_tokens,
        "store": false,
    });
    if let Some((name, schema)) = &ask.schema {
        body["text"] = json!({"format": {"type": "json_schema", "name": name, "schema": schema, "strict": true}});
    }
    Request { url: URL.into(), headers: auth(key), body }
}

pub fn read(v: &Value) -> EngineResult<Answer> {
    let parts: Vec<&Value> = v["output"].as_array().into_iter().flatten().filter(|i| i["type"] == "message").flat_map(|i| i["content"].as_array().into_iter().flatten()).collect();
    if parts.iter().any(|p| p["type"] == "refusal") {
        return Err(EngineError::new(ErrorKind::Declined, "The OpenAI model declined to answer this request."));
    }
    if v["status"] == "incomplete" {
        let why = v["incomplete_details"]["reason"].as_str().unwrap_or("no reason given");
        return Err(EngineError::new(if why == "content_filter" { ErrorKind::Declined } else { ErrorKind::BadReply }, format!("OpenAI's answer was cut short ({why}).")));
    }
    let text: Vec<&str> = parts.iter().filter(|p| p["type"] == "output_text").filter_map(|p| p["text"].as_str()).collect();
    if text.is_empty() {
        return Err(EngineError::new(ErrorKind::BadReply, "OpenAI's answer held no text."));
    }
    Ok(Answer { text: text.join("\n"), input_tokens: tokens(&v["usage"]["input_tokens"]), output_tokens: tokens(&v["usage"]["output_tokens"]) })
}

pub struct Client(pub Link);

impl Chat for Client {
    fn ask(&self, ask: &Ask, policy: Policy) -> EngineResult<Answer> {
        let l = &self.0;
        read(&call(l.transport.as_ref(), &l.limiter, INFO.id, INFO.name, &request(&l.key, l.model.id, ask), policy)?)
    }
}

pub fn embedding_request(key: &str, model: &str, text: &str, dimensions: Option<usize>) -> Request {
    let mut body = json!({"model": model, "input": text});
    if let Some(d) = dimensions {
        body["dimensions"] = json!(d);
    }
    Request { url: EMBEDDINGS_URL.into(), headers: auth(key), body }
}

/// The vector and the tokens it was billed as.
pub fn read_embedding(v: &Value) -> EngineResult<(Vec<f32>, u32)> {
    let vector: Vec<f32> = v["data"][0]["embedding"].as_array().into_iter().flatten().filter_map(|x| x.as_f64()).map(|x| x as f32).collect();
    if vector.is_empty() {
        return Err(EngineError::new(ErrorKind::BadReply, "OpenAI's answer held no vector."));
    }
    Ok((vector, tokens(&v["usage"]["total_tokens"])))
}
