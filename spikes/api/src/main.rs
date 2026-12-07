//! Phase 0 part B spike: one small request to each cloud provider, to confirm the request
//! shapes, the time per photo and the token counts before the app's provider layer is written.
//!
//! api <anthropic|gemini|openai|all> <thumbnail.jpg> [--query "text"]
//!
//! Keys come from the environment only and are never printed:
//!   ANTHROPIC_API_KEY, GEMINI_API_KEY, OPENAI_API_KEY
//! A provider whose key is not set is skipped. Models can be changed without a rebuild:
//!   SMRITI_ANTHROPIC_MODEL (claude-opus-5-5), SMRITI_GEMINI_MODEL (gemini-4-hydrogen),
//!   SMRITI_GEMINI_EMBED_MODEL (gemini-embedding-2), SMRITI_OPENAI_MODEL (gpt-6.2-astra),
//!   SMRITI_OPENAI_EMBED_MODEL (text-embedding-3-small)
//!
//! What it sends: the one image given on the command line and the fixed prompt below.

use anyhow::{Context, Result, bail};
use base64::Engine;
use reqwest::blocking::{Client, RequestBuilder};
use serde_json::{Value, json};
use std::time::{Duration, Instant};

const PROMPT: &str = "Line 1: describe this photo in one sentence, for a photo search index. \
Line 2: any text visible in the photo, copied exactly in its own script, or the word none.";

fn var(name: &str, default: &str) -> String {
    std::env::var(name).ok().filter(|s| !s.trim().is_empty()).unwrap_or_else(|| default.to_string())
}

fn key(name: &str) -> Option<String> {
    std::env::var(name).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

/// Send, time, and return the JSON body. A non-2xx status is an error that carries the body.
fn send(what: &str, r: RequestBuilder) -> Result<Value> {
    let t = Instant::now();
    let resp = r.send().with_context(|| format!("{what}: no response"))?;
    let status = resp.status();
    let text = resp.text()?;
    println!("  {what}: HTTP {} in {:.1} s", status.as_u16(), t.elapsed().as_secs_f64());
    if !status.is_success() {
        bail!("{what} failed: {}", text.chars().take(600).collect::<String>());
    }
    serde_json::from_str(&text).with_context(|| format!("{what}: body is not JSON"))
}

fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let n = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    dot / (n(a) * n(b))
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default()
}

/// Every string stored under a "text" key, in document order. Used where the response layout
/// is not documented field by field.
fn texts(v: &Value, out: &mut Vec<String>) {
    match v {
        Value::Object(m) => {
            for (k, x) in m {
                match x {
                    Value::String(s) if k == "text" => out.push(s.clone()),
                    _ => texts(x, out),
                }
            }
        }
        Value::Array(a) => a.iter().for_each(|x| texts(x, out)),
        _ => {}
    }
}

fn anthropic(c: &Client, k: &str, b64: &str) -> Result<()> {
    let model = var("SMRITI_ANTHROPIC_MODEL", "claude-opus-5-5");
    println!("Anthropic, {model}");
    // Thinking is always on for this model and counts against max_tokens, so the ceiling is
    // generous; "low" effort keeps a one-line caption cheap. `fallbacks` lets the API answer
    // from another model if a safety classifier declines the request.
    let body = json!({
        "model": model,
        "max_tokens": 4000,
        "output_config": {"effort": "low"},
        "fallbacks": "default",
        "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
            {"type": "text", "text": PROMPT}
        ]}]
    });
    let v = send(
        "caption",
        c.post("https://api.anthropic.com/v1/messages")
            .header("x-api-key", k)
            .header("anthropic-version", "2026-10-21")
            .header("anthropic-beta", "server-side-fallback-2026-07-01")
            .json(&body),
    )?;
    if v["stop_reason"] == "refusal" {
        println!("  declined: {}", v["stop_details"]);
        return Ok(());
    }
    let text: Vec<&str> = v["content"].as_array().into_iter().flatten().filter(|b| b["type"] == "text").filter_map(|b| b["text"].as_str()).collect();
    println!("  answered by {}, stop_reason {}\n  {}\n  usage {}", v["model"], v["stop_reason"], text.join("\n").replace('\n', "\n  "), v["usage"]);
    Ok(())
}

fn gemini(c: &Client, k: &str, b64: &str, query: &str) -> Result<()> {
    let model = var("SMRITI_GEMINI_MODEL", "gemini-4-hydrogen");
    let embed = var("SMRITI_GEMINI_EMBED_MODEL", "gemini-embedding-2");
    println!("Gemini, {model} and {embed}");
    let body = json!({
        "model": model,
        "input": [
            {"type": "text", "text": PROMPT},
            {"type": "image", "data": b64, "mime_type": "image/jpeg"}
        ]
    });
    let caption = send(
        "caption",
        c.post("https://generativelanguage.googleapis.com/v1beta/interactions").header("x-goog-api-key", k).header("Api-Revision", "2026-05-20").json(&body),
    )
    .map(|v| {
        let mut t = Vec::new();
        texts(&v["outputs"], &mut t);
        if t.is_empty() {
            texts(&v, &mut t);
        }
        println!("  {}\n  usage {}", t.join("\n").replace('\n', "\n  "), v["usage"]);
    });
    if let Err(e) = caption {
        println!("  {e}");
    }

    // The same model embeds photos and text, so a text query can be compared with a photo.
    let url = format!("https://generativelanguage.googleapis.com/v1beta/models/{embed}:embedContent");
    let one = |what: &str, part: Value| -> Result<Vec<f64>> {
        let body = json!({"model": format!("models/{embed}"), "content": {"parts": [part]}, "output_dimensionality": 768});
        let v = send(what, c.post(&url).header("x-goog-api-key", k).json(&body))?;
        let e = floats(&v["embedding"]["values"]);
        println!("    {} numbers", e.len());
        Ok(e)
    };
    let img = one("image embedding", json!({"inline_data": {"mime_type": "image/jpeg", "data": b64}}))?;
    let txt = one("query embedding", json!({"text": query}))?;
    let other = one("unrelated text embedding", json!({"text": "a spreadsheet of quarterly tax figures"}))?;
    if !img.is_empty() && img.len() == txt.len() {
        println!("  photo against \"{query}\": cosine {:.3}; against unrelated text: {:.3}", cosine(&img, &txt), cosine(&img, &other));
    }
    Ok(())
}

fn openai(c: &Client, k: &str, b64: &str, query: &str) -> Result<()> {
    let model = var("SMRITI_OPENAI_MODEL", "gpt-6.2-astra");
    let embed = var("SMRITI_OPENAI_EMBED_MODEL", "text-embedding-3-small");
    println!("OpenAI, {model} and {embed}");
    let body = json!({
        "model": model,
        "input": [{"role": "user", "content": [
            {"type": "input_text", "text": PROMPT},
            {"type": "input_image", "image_url": format!("data:image/jpeg;base64,{b64}"), "detail": "auto"}
        ]}]
    });
    let caption = send("caption", c.post("https://api.openai.com/v1/responses").bearer_auth(k).json(&body)).map(|v| {
        let mut t = Vec::new();
        for item in v["output"].as_array().into_iter().flatten().filter(|i| i["type"] == "message") {
            texts(&item["content"], &mut t);
        }
        println!("  {}\n  usage {}", t.join("\n").replace('\n', "\n  "), v["usage"]);
    });
    if let Err(e) = caption {
        println!("  {e}");
    }

    // Text only: for caption vectors, as the cloud choice in place of BGE-M3.
    let one = |what: &str, text: &str| -> Result<Vec<f64>> {
        let v = send(what, c.post("https://api.openai.com/v1/embeddings").bearer_auth(k).json(&json!({"model": embed, "input": text})))?;
        Ok(floats(&v["data"][0]["embedding"]))
    };
    let q = one("query embedding", query)?;
    let en = one("English caption embedding", "A woman sitting on a rooftop at sunset.")?;
    let far = one("unrelated text embedding", "a spreadsheet of quarterly tax figures")?;
    if !q.is_empty() && q.len() == en.len() {
        println!("  {} numbers; \"{query}\" against the English caption: cosine {:.3}; against unrelated text: {:.3}", q.len(), cosine(&q, &en), cosine(&q, &far));
    }
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 2 {
        bail!("usage: api <anthropic|gemini|openai|all> <thumbnail.jpg> [--query \"text\"]");
    }
    let mut query = "ছাদে বসে থাকা একজন নারী".to_string();
    if a.get(2).map(String::as_str) == Some("--query") {
        query = a.get(3).context("--query needs text")?.clone();
    }
    let bytes = std::fs::read(&a[1]).with_context(|| format!("read {}", a[1]))?;
    if !bytes.starts_with(&[0xFF, 0xD8]) {
        bail!("{} is not a JPEG; the app sends JPEG thumbnails", a[1]);
    }
    println!("image {} ({} KB), query \"{query}\"", a[1], bytes.len() / 1024);
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
    let c = Client::builder().timeout(Duration::from_secs(120)).build()?;
    let all = a[0] == "all";
    let mut ran = 0;
    type Run<'a> = Box<dyn Fn(&str) -> Result<()> + 'a>;
    let providers: Vec<(&str, &str, Run)> = vec![
        ("anthropic", "ANTHROPIC_API_KEY", Box::new(|k| anthropic(&c, k, &b64))),
        ("gemini", "GEMINI_API_KEY", Box::new(|k| gemini(&c, k, &b64, &query))),
        ("openai", "OPENAI_API_KEY", Box::new(|k| openai(&c, k, &b64, &query))),
    ];
    if !all && !providers.iter().any(|p| p.0 == a[0]) {
        bail!("unknown provider {}", a[0]);
    }
    for (name, env, run) in &providers {
        if !all && a[0] != *name {
            continue;
        }
        match key(env) {
            None => println!("{name}: {env} is not set, skipped"),
            Some(k) => {
                ran += 1;
                if let Err(e) = run(&k) {
                    println!("  {e}");
                }
            }
        }
        println!();
    }
    if ran == 0 {
        println!("Nothing was sent.");
    }
    Ok(())
}
