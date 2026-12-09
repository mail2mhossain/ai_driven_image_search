//! Anthropic's Messages API.
use crate::chat::{Answer, Ask, Chat, Link, tokens};
use crate::registry::{EngineInfo, ModelInfo};
use crate::transport::{Policy, Request, call};
use serde_json::{Value, json};
use smriti_core::roles::{EngineError, EngineResult, ErrorKind, Role};

const ROLES: &[Role] = &Role::ALL;

// A picture counts as ceil(width / 28) x ceil(height / 28) tokens: 361 for a square thumbnail.
const fn claude(id: &'static str, label: &'static str, usd_in: f64, usd_out: f64, note: &'static str) -> ModelInfo {
    ModelInfo { id, label, roles: ROLES, usd_in, usd_out, image_tokens: 361, files: &[], available: true, note }
}

pub static INFO: EngineInfo = EngineInfo {
    id: "anthropic",
    name: "Anthropic",
    api: true,
    models: &[
        claude("claude-haiku-5-5", "Claude Haiku 5.5", 0.10, 0.50, "The cheapest Claude."),
        claude("claude-sonnet-5-5", "Claude Sonnet 5.5", 2.0, 10.0, "About twenty times the price of Haiku."),
        claude("claude-opus-5-5", "Claude Opus 5.5", 4.0, 20.0, "About forty times the price of Haiku."),
    ],
    retention: "Smriti sends requests one at a time. It does not use Anthropic's batch route, which is cheaper but keeps what is sent for 29 days and cannot have zero data retention.",
};

pub const URL: &str = "https://api.anthropic.com/v1/messages";
pub const VERSION: &str = "2026-10-21";

pub fn request(key: &str, model: &str, ask: &Ask) -> Request {
    let mut content: Vec<Value> = ask.images.iter().map(|i| json!({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": i.base64()}})).collect();
    content.push(json!({"type": "text", "text": ask.prompt}));
    // Thinking counts against max_tokens. Haiku can answer without it; on the other models
    // it cannot be turned off, so they get room for it and the lowest effort.
    let haiku = model.starts_with("claude-haiku");
    let mut body = json!({
        "model": model,
        "max_tokens": if haiku { ask.max_tokens } else { ask.max_tokens + 4000 },
        "output_config": {"effort": "low"},
        "messages": [{"role": "user", "content": content}],
    });
    if haiku {
        body["thinking"] = json!({"type": "disabled"});
    }
    if let Some((_, schema)) = &ask.schema {
        body["output_config"]["format"] = json!({"type": "json_schema", "schema": schema});
    }
    Request { url: URL.into(), headers: vec![("x-api-key", key.to_owned()), ("anthropic-version", VERSION.into())], body }
}

pub fn read(v: &Value) -> EngineResult<Answer> {
    match v["stop_reason"].as_str() {
        Some("refusal") => return Err(EngineError::new(ErrorKind::Declined, "Claude declined to answer this request.")),
        Some("max_tokens") => return Err(EngineError::new(ErrorKind::BadReply, "Claude's answer was cut short.")),
        _ => {}
    }
    let text: Vec<&str> = v["content"].as_array().into_iter().flatten().filter(|b| b["type"] == "text").filter_map(|b| b["text"].as_str()).collect();
    if text.is_empty() {
        return Err(EngineError::new(ErrorKind::BadReply, "Claude's answer held no text."));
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
