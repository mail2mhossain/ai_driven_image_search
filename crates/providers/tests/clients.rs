//! The clients, the roles and the routing against stored replies: no key, no network.
use serde_json::{Value, json};
use smriti_core::roles::*;
use smriti_providers::chat::Ask;
use smriti_providers::outbound::{Consent, prepare, sample};
use smriti_providers::transport::{Reply, Request};
use smriti_providers::{KeyStore, MemoryKeys, Router, Transport, anthropic, gemini, openai};
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn recorded(name: &str) -> String {
    std::fs::read_to_string(format!("{}/tests/recorded/{name}.json", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

fn value(name: &str) -> Value {
    serde_json::from_str(&recorded(name)).unwrap()
}

/// A request as it was sent: address, headers, body and the time allowed.
type Sent = (String, Vec<(&'static str, String)>, Value, Duration);

/// Answers every request with one stored reply and keeps what was sent.
struct Playback {
    status: u16,
    body: String,
    sent: Mutex<Vec<Sent>>,
}

impl Playback {
    fn new(status: u16, name: &str) -> Arc<Playback> {
        Arc::new(Playback { status, body: recorded(name), sent: Mutex::new(Vec::new()) })
    }
}

impl Transport for Playback {
    fn post(&self, r: &Request, timeout: Duration) -> EngineResult<Reply> {
        self.sent.lock().unwrap().push((r.url.clone(), r.headers.clone(), r.body.clone(), timeout));
        Ok(Reply { status: self.status, retry_after: None, body: self.body.clone() })
    }
}

type Ledger = Arc<Mutex<Vec<(String, String, Usage)>>>;

fn router(transport: Arc<Playback>, engines: Engines, keys: &[&str]) -> (Router, Ledger) {
    let store = MemoryKeys::default();
    for k in keys {
        store.save(k, "test-key").unwrap();
    }
    let ledger: Ledger = Default::default();
    let l = ledger.clone();
    let sink = Arc::new(move |e: &str, m: &str, u: &Usage| l.lock().unwrap().push((e.to_owned(), m.to_owned(), *u)));
    (Router { engines, send_query_text: true, keys: Arc::new(store), transport, sink }, ledger)
}

fn choice(engine: &str, model: &str) -> Choice {
    Choice { engine: engine.into(), model: model.into() }
}

fn ask_with_picture(schema: bool) -> (Vec<smriti_providers::OutboundImage>, Option<(&'static str, Value)>) {
    (vec![prepare(&sample(), Consent::Sample).unwrap()], schema.then(|| ("boxes", json!({"type": "object"}))))
}

#[test]
fn anthropic_request_and_replies() {
    let (images, schema) = ask_with_picture(true);
    let ask = Ask { prompt: "Describe.", images: &images, schema, max_tokens: 400 };
    let r = anthropic::request("k", "claude-haiku-5-5", &ask);
    assert_eq!(r.url, "https://api.anthropic.com/v1/messages");
    assert!(r.headers.contains(&("x-api-key", "k".into())) && r.headers.contains(&("anthropic-version", "2026-10-21".into())));
    let content = &r.body["messages"][0]["content"];
    // The picture comes before the text, as a base64 JPEG.
    assert_eq!((content[0]["type"].as_str(), content[0]["source"]["media_type"].as_str(), content[1]["text"].as_str()), (Some("image"), Some("image/jpeg"), Some("Describe.")));
    assert!(content[0]["source"]["data"].as_str().unwrap().starts_with("/9j/"));
    assert_eq!((&r.body["thinking"]["type"], &r.body["max_tokens"], &r.body["output_config"]["effort"]), (&json!("disabled"), &json!(400), &json!("low")));
    assert_eq!(r.body["output_config"]["format"]["type"], "json_schema");
    // Thinking cannot be turned off on Opus: the field is left out and there is room for it.
    let opus = anthropic::request("k", "claude-opus-5-5", &ask);
    assert!(opus.body.get("thinking").is_none() && opus.body["max_tokens"] == 4400);

    let a = anthropic::read(&value("anthropic_describe")).unwrap();
    assert_eq!((a.input_tokens, a.output_tokens), (318, 34));
    assert!(a.text.ends_with("SMRITI 42"));
    assert_eq!(anthropic::read(&value("anthropic_thinking")).unwrap().text, "{\"boxes\": [{\"box_2d\": [364, 351, 781, 615]}]}");
    assert_eq!(anthropic::read(&value("anthropic_refusal")).err().unwrap().kind, ErrorKind::Declined);
}

#[test]
fn openai_request_and_replies() {
    let (images, schema) = ask_with_picture(true);
    let r = openai::request("k", "gpt-6-luna", &Ask { prompt: "Describe.", images: &images, schema, max_tokens: 400 });
    assert_eq!(r.url, "https://api.openai.com/v1/responses");
    assert_eq!(r.headers, vec![("authorization", "Bearer k".to_string())]);
    let content = &r.body["input"][0]["content"];
    assert!(content[0]["image_url"].as_str().unwrap().starts_with("data:image/jpeg;base64,/9j/"));
    assert_eq!((content[0]["type"].as_str(), content[1]["type"].as_str()), (Some("input_image"), Some("input_text")));
    assert_eq!((&r.body["reasoning"]["effort"], &r.body["store"], &r.body["max_output_tokens"]), (&json!("none"), &json!(false), &json!(400)));
    assert_eq!((&r.body["text"]["format"]["type"], &r.body["text"]["format"]["strict"]), (&json!("json_schema"), &json!(true)));

    let a = openai::read(&value("openai_describe")).unwrap();
    assert_eq!((a.input_tokens, a.output_tokens), (371, 29));
    assert_eq!(openai::read(&value("openai_order")).unwrap().text, "{\"order\":[2,3,1]}");
    assert_eq!(openai::read(&value("openai_refusal")).err().unwrap().kind, ErrorKind::Declined);
    assert_eq!(openai::read(&value("openai_incomplete")).err().unwrap().kind, ErrorKind::BadReply);

    let e = openai::embedding_request("k", "text-embedding-3-small", "a rooftop at sunset", Some(768));
    assert_eq!((e.url.as_str(), &e.body["dimensions"], &e.body["input"]), ("https://api.openai.com/v1/embeddings", &json!(768), &json!("a rooftop at sunset")));
    assert_eq!(openai::read_embedding(&value("openai_embedding")).unwrap(), (vec![0.6, -0.8, 0.0], 5));
}

#[test]
fn gemini_request_and_replies() {
    let (images, schema) = ask_with_picture(true);
    let ask = Ask { prompt: "Describe.", images: &images, schema, max_tokens: 400 };
    let r = gemini::request("k", "gemini-3.5-flash-lite", &ask);
    assert_eq!(r.url, "https://generativelanguage.googleapis.com/v1beta/interactions");
    assert!(r.headers.contains(&("x-goog-api-key", "k".into())) && r.headers.contains(&("api-revision", "2026-05-20".into())));
    assert_eq!((r.body["input"][0]["type"].as_str(), r.body["input"][0]["mime_type"].as_str(), r.body["input"][1]["text"].as_str()), (Some("image"), Some("image/jpeg"), Some("Describe.")));
    assert_eq!((&r.body["generation_config"]["thinking_level"], &r.body["store"], &r.body["response_format"]["mime_type"]), (&json!("minimal"), &json!(false), &json!("application/json")));
    assert_eq!(gemini::request("k", "gemini-3.8-flash", &ask).body["generation_config"]["thinking_level"], "low");

    let a = gemini::read(&value("gemini_describe")).unwrap();
    assert_eq!((a.input_tokens, a.output_tokens), (322, 27));
    assert!(a.text.starts_with("A cartoon red house"));
    // Thinking is billed as output.
    assert_eq!(gemini::read(&value("gemini_query")).unwrap().output_tokens, 101);
    assert_eq!(gemini::read(&value("gemini_outputs")).unwrap().text, "A red house on a hill.\nnone");
    assert_eq!(gemini::read(&json!({"status": "failed", "steps": []})).err().unwrap().kind, ErrorKind::BadReply);

    let e = gemini::embedding_request("k", &gemini::Embed::Picture(&images[0]), 768);
    assert!(e.url.ends_with("/models/gemini-embedding-2:embedContent"));
    assert_eq!((&e.body["output_dimensionality"], e.body["content"]["parts"][0]["inline_data"]["mime_type"].as_str()), (&json!(768), Some("image/jpeg")));
    assert_eq!(gemini::embedding_request("k", &gemini::Embed::Query("ছাদে একজন নারী"), 768).body["content"]["parts"][0]["text"], "task: search result | query: ছাদে একজন নারী");
    assert_eq!(gemini::read_embedding(&value("gemini_embedding")).unwrap(), vec![0.0, 1.0, 0.0]);
    assert_eq!(gemini::read_embedding(&json!({"embeddings": [{"values": [1.0]}]})).unwrap(), vec![1.0]);
}

#[test]
fn test_button_describes_the_sample_and_enters_the_ledger() {
    for (engine, file, model) in [("anthropic", "anthropic_describe", "claude-haiku-5-5"), ("openai", "openai_describe", "gpt-6-luna"), ("gemini", "gemini_describe", "gemini-3.5-flash-lite")] {
        let play = Playback::new(200, file);
        let (router, ledger) = router(play.clone(), Engines::default(), &[engine]);
        let t = router.test(engine).unwrap();
        assert!(t.caption.contains("red house") && t.text == "SMRITI 42", "{engine}: {t:?}");
        assert!(t.usage.cost_usd > 0.0 && t.usage.cost_usd < 0.001);
        let sent = play.sent.lock().unwrap();
        assert_eq!((sent.len(), sent[0].2["model"].as_str(), sent[0].3), (1, Some(model), Duration::from_secs(60)));
        assert!(sent[0].1.iter().any(|(_, v)| v.contains("test-key")));
        let ledger = ledger.lock().unwrap();
        assert_eq!((ledger.len(), ledger[0].0.as_str(), ledger[0].1.as_str()), (1, engine, model));
    }
}

#[test]
fn no_key_bad_key_and_unknown_engines() {
    let play = Playback::new(401, "anthropic_error_401");
    let (r, ledger) = router(play.clone(), Engines::default(), &[]);
    assert_eq!(r.test("anthropic").unwrap_err().kind, ErrorKind::NoKey);
    assert!(play.sent.lock().unwrap().is_empty(), "nothing is sent without a key");
    assert_eq!(r.test("local").unwrap_err().kind, ErrorKind::NotAvailable);
    assert_eq!(r.test("ollama").unwrap_err().kind, ErrorKind::NotAvailable);

    let (r, _) = router(play, Engines::default(), &["anthropic"]);
    let e = r.test("anthropic").unwrap_err();
    assert_eq!(e.kind, ErrorKind::BadKey);
    assert!(e.message.contains("invalid x-api-key") && !e.message.contains("test-key"));
    assert!(ledger.lock().unwrap().is_empty());
}

#[test]
fn every_default_is_local() {
    let play = Playback::new(200, "anthropic_describe");
    let (r, _) = router(play.clone(), Engines::default(), &["anthropic", "gemini", "openai"]);
    assert!(r.describer(Consent::Folder { confirmed: true }).unwrap().is_none());
    assert!(r.grounder(Consent::Folder { confirmed: true }).unwrap().is_none());
    let local = ParsedQuery::plain("ছাদে বসে থাকা একজন নারী");
    assert_eq!(r.understand("ছাদে বসে থাকা একজন নারী", local.clone()), (local, None));
    assert_eq!(r.rerank("x", &[sample(), sample(), sample()], Consent::Folder { confirmed: true }), (vec![0, 1, 2], None));
    assert!(play.sent.lock().unwrap().is_empty(), "with the defaults nothing leaves the PC");
}

#[test]
fn indexing_roles_do_not_switch_engines() {
    let engines = Engines { describe: choice("anthropic", "claude-haiku-5-5"), ground: choice("anthropic", "claude-opus-5-5"), ..Engines::default() };
    // No key: the run cannot start, and the local model does not step in.
    let (r, _) = router(Playback::new(200, "anthropic_describe"), engines.clone(), &[]);
    assert_eq!(r.describer(Consent::Folder { confirmed: true }).err().unwrap().kind, ErrorKind::NoKey);

    // An unconfirmed folder: refused before anything is sent.
    let play = Playback::new(200, "anthropic_describe");
    let (r, _) = router(play.clone(), engines.clone(), &["anthropic"]);
    let d = r.describer(Consent::Folder { confirmed: false }).unwrap().unwrap();
    assert_eq!(d.describe(&sample()).unwrap_err().kind, ErrorKind::NotConfirmed);
    assert!(play.sent.lock().unwrap().is_empty());

    let d = r.describer(Consent::Folder { confirmed: true }).unwrap().unwrap().describe(&sample()).unwrap();
    assert_eq!((d.provenance.engine.as_str(), d.provenance.model.as_str(), d.text.as_str()), ("anthropic", "claude-haiku-5-5", "SMRITI 42"));
    assert_eq!(play.sent.lock().unwrap()[0].3, Duration::from_secs(120));

    let (r, _) = router(Playback::new(200, "anthropic_thinking"), engines.clone(), &["anthropic"]);
    let g = r.grounder(Consent::Folder { confirmed: true }).unwrap().unwrap().ground(&sample(), "the house").unwrap();
    assert_eq!(g.boxes, vec![[0.351, 0.364, 0.615, 0.781]]);

    // The API fails for good: the error comes back for the job to pause on.
    let (r, _) = router(Playback::new(400, "anthropic_error_401"), engines, &["anthropic"]);
    assert_eq!(r.describer(Consent::Folder { confirmed: true }).unwrap().unwrap().describe(&sample()).unwrap_err().kind, ErrorKind::Rejected);
}

#[test]
fn search_roles_fall_back_to_local_with_a_note() {
    let engines = Engines { understand: choice("gemini", "gemini-3.8-flash"), rerank: choice("openai", "gpt-6.1-terra"), ..Engines::default() };
    let local = ParsedQuery::plain("গত বছর ঢাকায় বৃষ্টিতে ফুটবল");

    let play = Playback::new(200, "gemini_query");
    let (mut r, ledger) = router(play.clone(), engines.clone(), &["gemini", "openai"]);
    let (parsed, note) = r.understand("গত বছর ঢাকায় বৃষ্টিতে ফুটবল", local.clone());
    assert_eq!((parsed.visual_query.as_str(), parsed.place.as_deref(), parsed.kind.as_deref(), note), ("children playing football in the rain", Some("Dhaka"), Some("photo"), None));
    {
        let sent = play.sent.lock().unwrap();
        // One short try, the query text and no picture.
        assert_eq!((sent.len(), sent[0].3), (1, Duration::from_secs(8)));
        assert!(sent[0].2["input"].as_array().unwrap().iter().all(|p| p["type"] == "text"));
        assert!(ledger.lock().unwrap()[0].2.cost_usd > 0.0);
    }

    // The switch for sending query text is off: nothing is sent.
    r.send_query_text = false;
    let (parsed, note) = r.understand("x", local.clone());
    assert!(parsed == local && note.unwrap().contains("not sent") && play.sent.lock().unwrap().len() == 1);

    // The API is overloaded: the local reading, and a note that says so.
    let (r, _) = router(Playback::new(503, "gemini_error_503"), engines.clone(), &["gemini", "openai"]);
    let (parsed, note) = r.understand("x", local.clone());
    assert!(parsed == local && note.as_deref().unwrap().contains("overloaded") && note.unwrap().contains("on this PC"));
    // No key: the same.
    let (r, _) = router(Playback::new(200, "gemini_query"), engines.clone(), &[]);
    assert!(r.understand("x", local.clone()).1.unwrap().contains("No Google Gemini key"));

    let thumbs = [sample(), sample(), sample()];
    let play = Playback::new(200, "openai_order");
    let (r, _) = router(play.clone(), engines.clone(), &["openai"]);
    assert_eq!(r.rerank("a red house", &thumbs, Consent::Folder { confirmed: true }), (vec![1, 2, 0], None));
    assert_eq!(play.sent.lock().unwrap()[0].2["input"][0]["content"].as_array().unwrap().len(), 4);
    // An unconfirmed folder's thumbnails are not sent, and the order stays.
    let (order, note) = r.rerank("a red house", &thumbs, Consent::Folder { confirmed: false });
    assert!(order == [0, 1, 2] && note.unwrap().contains("not been confirmed") && play.sent.lock().unwrap().len() == 1);
    let (r, _) = router(Playback::new(429, "openai_error_429_quota"), engines, &["openai"]);
    let (order, note) = r.rerank("a red house", &thumbs, Consent::Folder { confirmed: true });
    assert!(order == [0, 1, 2] && note.unwrap().contains("quota or spending limit"));
}

/// No network at all.
struct Down;

impl Transport for Down {
    fn post(&self, _: &Request, _: Duration) -> EngineResult<Reply> {
        Err(EngineError::new(ErrorKind::Unreachable, "The API cannot be reached. Check the network."))
    }
}

#[test]
fn embedding_spaces_through_the_router() {
    use smriti_providers::Policy;
    let reply = |body: Value| Arc::new(Playback { status: 200, body: body.to_string(), sent: Mutex::new(Vec::new()) });
    let mut values = vec![0.0f32; 768];
    (values[0], values[1]) = (3.0, 4.0);

    // A picture into Gemini's space: sent as a thumbnail, back with length one, and paid for.
    let transport = reply(json!({"embedding": {"values": values}}));
    let (routed, ledger) = router(transport.clone(), Engines::default(), &["gemini"]);
    let space = routed.space("gemini-pictures", Consent::Sample, Policy::INDEXING).unwrap();
    let v = JointEncoder::embed_images(&space, &[sample()]).unwrap().remove(0);
    assert_eq!((v.len(), v[0], v[1]), (768, 0.6, 0.8));
    let q = JointEncoder::embed_text(&space, &["a rooftop"]).unwrap().remove(0);
    assert_eq!(q.len(), 768);
    {
        let sent = transport.sent.lock().unwrap();
        assert!(sent[0].0.ends_with("gemini-embedding-2:embedContent"));
        assert_eq!(sent[0].2["output_dimensionality"], 768);
        assert!(sent[0].2["content"]["parts"][0]["inline_data"]["data"].as_str().is_some_and(|d| d.len() > 1000));
        assert_eq!(sent[1].2["content"]["parts"][0]["text"], "task: search result | query: a rooftop");
        assert_eq!(sent[1].3, Policy::INDEXING.timeout);
    }
    {
        let ledger = ledger.lock().unwrap();
        assert_eq!((ledger[0].0.as_str(), ledger[0].1.as_str(), ledger[0].2.cost_usd), ("gemini", "gemini-embedding-2", 0.00012));
        assert!(ledger[1].2.input_tokens > 0 && ledger[1].2.cost_usd > 0.0);
    }
    // A folder that was not confirmed sends nothing.
    let unconfirmed = routed.space("gemini-pictures", Consent::Folder { confirmed: false }, Policy::INDEXING).unwrap();
    assert_eq!(JointEncoder::embed_images(&unconfirmed, &[sample()]).unwrap_err().kind, ErrorKind::NotConfirmed);
    assert_eq!(transport.sent.lock().unwrap().len(), 2);

    // The model answers with another size: it was changed, and the vector is not taken.
    let (changed, _) = router(Playback::new(200, "gemini_embedding"), Engines::default(), &["gemini"]);
    let e = TextEncoder::embed_query(&changed.space("gemini-captions", Consent::Sample, Policy::SEARCH).unwrap(), "x").unwrap_err();
    assert_eq!(e.kind, ErrorKind::BadReply);
    assert!(e.message.contains("768"));

    // OpenAI: captions only, the model's full size, the tokens it billed.
    let mut values = vec![0.0f32; 1536];
    values[7] = 2.0;
    let transport = reply(json!({"data": [{"embedding": values}], "usage": {"total_tokens": 9}}));
    let (routed, ledger) = router(transport.clone(), Engines::default(), &["openai"]);
    let space = routed.space("openai-captions-small", Consent::Sample, Policy::SEARCH).unwrap();
    assert_eq!(TextEncoder::embed_passages(&space, &["a woman on a rooftop"]).unwrap()[0][7], 1.0);
    assert_eq!(JointEncoder::embed_images(&space, &[sample()]).unwrap_err().kind, ErrorKind::NotAvailable);
    {
        let sent = transport.sent.lock().unwrap();
        assert_eq!((sent.len(), &sent[0].2["model"], sent[0].2.get("dimensions")), (1, &json!("text-embedding-3-small"), None));
    }
    assert_eq!(ledger.lock().unwrap()[0].2.input_tokens, 9);

    // No key, no such space, no network: each is an error the search turns into a note.
    assert_eq!(routed.space("gemini-pictures", Consent::Sample, Policy::SEARCH).err().unwrap().kind, ErrorKind::NoKey);
    assert_eq!(routed.space("clip-pictures", Consent::Sample, Policy::SEARCH).err().unwrap().kind, ErrorKind::NotAvailable);
    let store = MemoryKeys::default();
    store.save("gemini", "test-key").unwrap();
    let offline = Router { engines: Engines::default(), send_query_text: true, keys: Arc::new(store), transport: Arc::new(Down), sink: Arc::new(|_, _, _| {}) };
    let e = JointEncoder::embed_text(&offline.space("gemini-pictures", Consent::Sample, Policy::SEARCH).unwrap(), &["a rooftop"]).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Unreachable);
}
