//! From the choice in Settings to the engine that does the work. A role runs with the
//! engine set for it and never quietly with another. The one exception is at search time:
//! when the API for query understanding or reranking fails, the local result is shown,
//! with a note saying so.
use crate::chat::{ApiEngine, Chat, Link};
use crate::keys::KeyStore;
use crate::outbound::Consent;
use crate::registry;
use crate::transport::{Limiter, Policy, Transport};
use image::RgbImage;
use smriti_core::KeyTest;
use smriti_core::roles::*;
use std::sync::Arc;

/// Told of every paid request: engine, model, what it used. The app writes these to the ledger.
pub type UsageSink = Arc<dyn Fn(&str, &str, &Usage) + Send + Sync>;

pub struct Router {
    pub engines: Engines,
    /// Query text may go to the API chosen for query understanding.
    pub send_query_text: bool,
    pub keys: Arc<dyn KeyStore>,
    pub transport: Arc<dyn Transport>,
    pub sink: UsageSink,
}

impl Router {
    /// The API engine for a choice, or None when the choice runs on this PC.
    fn api(&self, choice: &Choice, consent: Consent, policy: Policy) -> EngineResult<Option<ApiEngine>> {
        if choice.is_local() {
            return Ok(None);
        }
        let unknown = || EngineError::new(ErrorKind::NotAvailable, format!("This version has no engine \"{}\" with a model \"{}\".", choice.engine, choice.model));
        let info = registry::engine(&choice.engine).filter(|e| e.api).ok_or_else(unknown)?;
        let model = registry::model(choice).ok_or_else(unknown)?;
        let link = Link { key: self.keys.read(info.id)?, model, transport: self.transport.clone(), limiter: Limiter::shared() };
        let chat: Box<dyn Chat> = match info.id {
            "anthropic" => Box::new(crate::anthropic::Client(link)),
            "gemini" => Box::new(crate::gemini::Client(link)),
            "openai" => Box::new(crate::openai::Client(link)),
            _ => return Err(unknown()),
        };
        Ok(Some(ApiEngine { chat, engine: info.id, model, consent, policy, sink: self.sink.clone() }))
    }

    /// The API describer for an indexing run, or None: describe with the model on this PC.
    /// An error here, or from the describer later, pauses the job; nothing else steps in.
    pub fn describer(&self, consent: Consent) -> EngineResult<Option<Box<dyn Describer>>> {
        Ok(self.api(&self.engines.describe, consent, Policy::INDEXING)?.map(|e| Box::new(e) as Box<dyn Describer>))
    }

    pub fn grounder(&self, consent: Consent) -> EngineResult<Option<Box<dyn Grounder>>> {
        Ok(self.api(&self.engines.ground, consent, Policy::INDEXING)?.map(|e| Box::new(e) as Box<dyn Grounder>))
    }

    /// Take a query apart. `local` is the result of the rules on this PC; it is returned,
    /// with a note, when the chosen API cannot be asked or does not answer in time.
    pub fn understand(&self, query: &str, local: ParsedQuery) -> (ParsedQuery, Option<String>) {
        if self.engines.understand.is_local() {
            return (local, None);
        }
        if !self.send_query_text {
            return (local, Some("Query text is not sent to an API (Settings), so the query was read on this PC.".into()));
        }
        match self.api(&self.engines.understand, Consent::Sample, Policy::SEARCH).and_then(|e| e.expect("an API choice").understand(query)) {
            Ok(u) => (u.parsed, None),
            Err(e) => (local, Some(format!("{} The query was read on this PC instead.", e.message))),
        }
    }

    /// Reorder the top results by looking at their thumbnails. On any failure the order
    /// search gave is kept, with a note.
    pub fn rerank(&self, query: &str, thumbs: &[RgbImage], consent: Consent) -> (Vec<usize>, Option<String>) {
        let as_found: Vec<usize> = (0..thumbs.len()).collect();
        if self.engines.rerank.is_local() || thumbs.len() < 2 {
            return (as_found, None);
        }
        match self.api(&self.engines.rerank, consent, Policy::SEARCH).and_then(|e| e.expect("an API choice").rerank(query, thumbs)) {
            Ok(r) => (r.order, None),
            Err(e) => (as_found, Some(format!("{} Results are in the order search gave them.", e.message))),
        }
    }

    /// An API embedding space, for building it in a folder or for asking it a query.
    pub fn space(&self, id: &str, consent: Consent, policy: Policy) -> EngineResult<crate::spaces::ApiSpace> {
        let info = crate::spaces::space(id).ok_or_else(|| EngineError::new(ErrorKind::NotAvailable, format!("This version has no embedding space \"{id}\".")))?;
        Ok(crate::spaces::ApiSpace { info, key: self.keys.read(info.engine)?, transport: self.transport.clone(), limiter: Limiter::shared(), consent, policy, sink: self.sink.clone() })
    }

    /// The Test button: the sample picture that ships with the app, described by the API's
    /// cheapest model. Nothing of the user's is sent.
    pub fn test(&self, engine: &str) -> EngineResult<KeyTest> {
        let model = registry::test_model(engine).filter(|_| registry::engine(engine).is_some_and(|e| e.api)).ok_or_else(|| EngineError::new(ErrorKind::NotAvailable, format!("{engine} is not an API this app knows.")))?;
        let choice = Choice { engine: engine.to_owned(), model: model.id.to_owned() };
        let started = std::time::Instant::now();
        let d = self.api(&choice, Consent::Sample, Policy::TEST)?.expect("an API choice").describe(&crate::outbound::sample())?;
        Ok(KeyTest { model: model.label.to_owned(), caption: d.caption, text: d.text, seconds: started.elapsed().as_secs_f64(), usage: d.usage })
    }
}
