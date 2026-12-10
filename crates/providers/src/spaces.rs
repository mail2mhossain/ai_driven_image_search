//! Embedding spaces from an API, beside the ones of the models on this PC. Query and
//! picture vectors must come from the same model, so such a space needs every picture (or
//! caption) of a folder sent once, cannot be searched without the network, and is tied to
//! one model for good.
use crate::outbound::{Consent, prepare};
use crate::router::UsageSink;
use crate::transport::{Limiter, Policy, Transport, call};
use crate::{gemini, openai};
use image::RgbImage;
use smriti_core::SpaceKind;
use smriti_core::roles::{EngineError, EngineResult, ErrorKind, JointEncoder, TextEncoder, Usage};
use std::sync::Arc;

pub struct SpaceInfo {
    /// The name of the space in a folder's index and in Settings.
    pub id: &'static str,
    pub label: &'static str,
    pub engine: &'static str,
    pub model: &'static str,
    pub kind: SpaceKind,
    pub dim: usize,
    /// List price in US dollars: for one picture, and per million text tokens.
    pub usd_picture: f64,
    pub usd_m_tokens: f64,
}

/// Every API embedding space this version can build. Anthropic and OpenAI have no model
/// that embeds pictures, so the only space of pictures is Gemini's.
pub static SPACES: &[SpaceInfo] = &[
    SpaceInfo { id: "gemini-pictures", label: "Gemini Embedding 2, pictures", engine: "gemini", model: gemini::EMBEDDING_MODEL, kind: SpaceKind::Pictures, dim: 768, usd_picture: gemini::EMBEDDING_USD.0, usd_m_tokens: gemini::EMBEDDING_USD.1 },
    SpaceInfo { id: "gemini-captions", label: "Gemini Embedding 2, captions", engine: "gemini", model: gemini::EMBEDDING_MODEL, kind: SpaceKind::Captions, dim: 768, usd_picture: 0.0, usd_m_tokens: gemini::EMBEDDING_USD.1 },
    SpaceInfo { id: "openai-captions-small", label: "OpenAI text-embedding-3-small, captions", engine: "openai", model: openai::EMBEDDING_MODELS[0].0, kind: SpaceKind::Captions, dim: openai::EMBEDDING_MODELS[0].1, usd_picture: 0.0, usd_m_tokens: openai::EMBEDDING_MODELS[0].2 },
    SpaceInfo { id: "openai-captions-large", label: "OpenAI text-embedding-3-large, captions", engine: "openai", model: openai::EMBEDDING_MODELS[1].0, kind: SpaceKind::Captions, dim: openai::EMBEDDING_MODELS[1].1, usd_picture: 0.0, usd_m_tokens: openai::EMBEDDING_MODELS[1].2 },
];

pub fn space(id: &str) -> Option<&'static SpaceInfo> {
    SPACES.iter().find(|s| s.id == id)
}

/// About what a caption counts as: one sentence and the marking a model wants around it.
const CAPTION_TOKENS: f64 = 40.0;

/// List price of `items` vectors of a space.
pub fn estimate(info: &SpaceInfo, items: u32) -> f64 {
    match info.kind {
        SpaceKind::Pictures => items as f64 * info.usd_picture,
        SpaceKind::Captions => items as f64 * CAPTION_TOKENS * info.usd_m_tokens / 1e6,
    }
}

/// Tokens of a text, where the API does not say: about four characters each.
fn guess_tokens(text: &str) -> u32 {
    (text.chars().count() as u32).div_ceil(4).max(1)
}

/// One API embedding space, ready to be asked: for a build or for a query.
pub struct ApiSpace {
    pub info: &'static SpaceInfo,
    pub key: String,
    pub transport: Arc<dyn Transport>,
    pub limiter: Arc<Limiter>,
    pub consent: Consent,
    pub policy: Policy,
    pub sink: UsageSink,
}

enum Text<'a> {
    Query(&'a str),
    Passage(&'a str),
}

impl ApiSpace {
    fn name(&self) -> &'static str {
        crate::registry::engine(self.info.engine).map_or(self.info.engine, |e| e.name)
    }

    /// Check the vector is the size this space was made with, bring it to length one, and
    /// enter what the request used in the ledger.
    fn finish(&self, mut vector: Vec<f32>, usage: Usage) -> EngineResult<Vec<f32>> {
        (self.sink)(self.info.engine, self.info.model, &usage);
        if vector.len() != self.info.dim {
            return Err(EngineError::new(ErrorKind::BadReply, format!("{} answered with a vector of {} numbers where this space has {}. The model may have been changed.", self.name(), vector.len(), self.info.dim)));
        }
        let length = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
        if !(length.is_finite() && length > 0.0) {
            return Err(EngineError::new(ErrorKind::BadReply, format!("{} answered with an empty vector.", self.name())));
        }
        vector.iter_mut().for_each(|x| *x /= length);
        Ok(vector)
    }

    fn picture(&self, picture: &RgbImage) -> EngineResult<Vec<f32>> {
        if self.info.engine != "gemini" || self.info.kind != SpaceKind::Pictures {
            return Err(EngineError::new(ErrorKind::NotAvailable, format!("{} does not embed pictures.", self.info.label)));
        }
        let outbound = prepare(picture, self.consent)?;
        let request = gemini::embedding_request(&self.key, &gemini::Embed::Picture(&outbound), self.info.dim);
        let reply = call(self.transport.as_ref(), &self.limiter, self.info.engine, self.name(), &request, self.policy)?;
        self.finish(gemini::read_embedding(&reply)?, Usage { input_tokens: 0, output_tokens: 0, cost_usd: self.info.usd_picture })
    }

    fn text(&self, text: Text) -> EngineResult<Vec<f32>> {
        let cost = |tokens: u32| Usage { input_tokens: tokens, output_tokens: 0, cost_usd: tokens as f64 * self.info.usd_m_tokens / 1e6 };
        match self.info.engine {
            "gemini" => {
                let (what, words) = match text {
                    Text::Query(q) => (gemini::Embed::Query(q), q),
                    Text::Passage(p) => (gemini::Embed::Document(p), p),
                };
                let request = gemini::embedding_request(&self.key, &what, self.info.dim);
                let reply = call(self.transport.as_ref(), &self.limiter, self.info.engine, self.name(), &request, self.policy)?;
                // The answer does not say what was counted; the marking adds about ten tokens.
                self.finish(gemini::read_embedding(&reply)?, cost(guess_tokens(words) + 10))
            }
            "openai" => {
                let (Text::Query(words) | Text::Passage(words)) = text;
                // The vector's full size is asked for by leaving the size out.
                let request = openai::embedding_request(&self.key, self.info.model, words, None);
                let reply = call(self.transport.as_ref(), &self.limiter, self.info.engine, self.name(), &request, self.policy)?;
                let (vector, tokens) = openai::read_embedding(&reply)?;
                self.finish(vector, cost(if tokens > 0 { tokens } else { guess_tokens(words) }))
            }
            other => Err(EngineError::new(ErrorKind::NotAvailable, format!("This version has no embedding client for \"{other}\"."))),
        }
    }
}

// One request per picture or text: the requests of a build run side by side, as many at
// once as the limiter lets through.

impl JointEncoder for ApiSpace {
    fn dim(&self) -> usize {
        self.info.dim
    }

    fn embed_images(&self, pictures: &[RgbImage]) -> EngineResult<Vec<Vec<f32>>> {
        pictures.iter().map(|p| self.picture(p)).collect()
    }

    fn embed_text(&self, queries: &[&str]) -> EngineResult<Vec<Vec<f32>>> {
        queries.iter().map(|q| self.text(Text::Query(q))).collect()
    }
}

impl TextEncoder for ApiSpace {
    fn dim(&self) -> usize {
        self.info.dim
    }

    fn embed_passages(&self, passages: &[&str]) -> EngineResult<Vec<Vec<f32>>> {
        passages.iter().map(|p| self.text(Text::Passage(p))).collect()
    }

    fn embed_query(&self, query: &str) -> EngineResult<Vec<f32>> {
        self.text(Text::Query(query))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spaces_are_distinct_and_priced() {
        for (i, s) in SPACES.iter().enumerate() {
            assert!(SPACES[i + 1..].iter().all(|o| o.id != s.id));
            assert!(crate::registry::engine(s.engine).is_some_and(|e| e.api));
            assert!(s.dim > 0 && estimate(s, 1000) > 0.0, "{}", s.id);
            // The name is part of a file name in the index.
            assert!(s.id.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-'));
        }
        assert_eq!(SPACES.iter().filter(|s| s.kind == SpaceKind::Pictures).count(), 1);
        // The plan's figure: about $6 for a folder of 50,000 pictures.
        assert!((estimate(space("gemini-pictures").unwrap(), 50_000) - 6.0).abs() < 0.01);
    }
}
