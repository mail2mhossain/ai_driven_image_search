//! The jobs an engine can be chosen for, and what each one returns. There is one trait per
//! role, whoever serves it: a model on this PC or an API.
use image::RgbImage;
use serde::{Deserialize, Serialize};
use specta::Type;

/// A job whose engine is chosen in Settings. Detection and the two embeddings are not here:
/// they always run on this PC, so a folder is searchable with no network.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// Caption and visible text of a picture.
    Describe,
    /// The box of a phrase in a picture.
    Ground,
    /// Rewrites and filters from a free-form query.
    Understand,
    /// Reordering the top results by looking at them.
    Rerank,
}

impl Role {
    pub const ALL: [Role; 4] = [Role::Describe, Role::Ground, Role::Understand, Role::Rerank];
}

/// The engine id of everything that runs inside the app.
pub const LOCAL: &str = "local";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct Choice {
    /// "local", "anthropic", "gemini" or "openai".
    pub engine: String,
    pub model: String,
}

impl Choice {
    pub fn local(model: &str) -> Choice {
        Choice { engine: LOCAL.into(), model: model.into() }
    }

    pub fn is_local(&self) -> bool {
        self.engine == LOCAL
    }
}

/// The engine chosen for each role. Every default runs on this PC.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(default)]
pub struct Engines {
    pub describe: Choice,
    pub ground: Choice,
    pub understand: Choice,
    pub rerank: Choice,
}

impl Default for Engines {
    fn default() -> Engines {
        Engines { describe: Choice::local("florence-2-base"), ground: Choice::local("florence-2-base"), understand: Choice::local("rules"), rerank: Choice::local("off") }
    }
}

impl Engines {
    pub fn of(&self, role: Role) -> &Choice {
        match role {
            Role::Describe => &self.describe,
            Role::Ground => &self.ground,
            Role::Understand => &self.understand,
            Role::Rerank => &self.rerank,
        }
    }

    pub fn of_mut(&mut self, role: Role) -> &mut Choice {
        match role {
            Role::Describe => &mut self.describe,
            Role::Ground => &mut self.ground,
            Role::Understand => &mut self.understand,
            Role::Rerank => &mut self.rerank,
        }
    }
}

/// Which engine and model wrote a result. Stored with every caption and vector.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct Provenance {
    pub engine: String,
    pub model: String,
}

/// What one request used. Zero for a model on this PC.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, Type)]
pub struct Usage {
    pub input_tokens: u32,
    pub output_tokens: u32,
    /// From list prices.
    pub cost_usd: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Described {
    pub caption: String,
    /// Text visible in the picture, in its own script. Empty when there is none.
    pub text: String,
    pub provenance: Provenance,
    pub usage: Usage,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Grounded {
    /// x1, y1, x2, y2 in 0..1 of the upright picture. No scores: no engine gives a real one.
    pub boxes: Vec<[f32; 4]>,
    pub provenance: Provenance,
    pub usage: Usage,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Reranked {
    /// Positions in the list that was given, best first; every position once.
    pub order: Vec<usize>,
    pub provenance: Provenance,
    pub usage: Usage,
}

/// A free-form query, taken apart.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(default)]
pub struct ParsedQuery {
    /// What the picture shows, in English, without the dates and places.
    pub visual_query: String,
    /// Other phrasings of the same thing.
    pub rewrites: Vec<String>,
    /// The parts, when the query asks for several separate things.
    pub sub_queries: Vec<String>,
    /// ISO dates, when the query names a time.
    pub after: Option<String>,
    pub before: Option<String>,
    pub place: Option<String>,
    /// "photo", "screenshot", "document" or "graphic" (an API may say "drawing").
    pub kind: Option<String>,
    /// A kind of picture to leave out.
    pub not_kind: Option<String>,
    /// A camera model, as the picture files name it.
    pub camera: Option<String>,
}

impl ParsedQuery {
    /// The query as typed, with nothing taken out of it.
    pub fn plain(query: &str) -> ParsedQuery {
        ParsedQuery { visual_query: query.trim().to_owned(), ..ParsedQuery::default() }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Understood {
    pub parsed: ParsedQuery,
    pub provenance: Provenance,
    pub usage: Usage,
}

/// Why an engine did not answer. The kind decides what happens next: a retry, a pause with
/// a message, or (at search time only) the local result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    /// No key is saved for this API.
    NoKey,
    /// The API did not accept the key.
    BadKey,
    /// The key is fine and may not do this (project, country, model access).
    Refused,
    /// Credit used up or a spending cap reached at the provider.
    Billing,
    RateLimited,
    /// The provider's servers are overloaded or failing.
    Overloaded,
    /// No answer: no network, a timeout, the name not found.
    Unreachable,
    /// The API said the request itself was wrong.
    Rejected,
    /// The model declined to answer about this picture or query.
    Declined,
    /// An answer arrived and could not be read.
    BadReply,
    /// The folder's pictures have not been confirmed for sending.
    NotConfirmed,
    /// The engine or model is not one this build has.
    NotAvailable,
}

impl ErrorKind {
    /// Worth trying the same request again after a wait.
    pub fn retryable(self) -> bool {
        matches!(self, ErrorKind::RateLimited | ErrorKind::Overloaded | ErrorKind::Unreachable)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Type)]
pub struct EngineError {
    pub kind: ErrorKind,
    /// A sentence the window can show. Never contains a key.
    pub message: String,
    /// Seconds the provider asked to wait, when it said.
    pub retry_after: Option<f64>,
}

impl EngineError {
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> EngineError {
        EngineError { kind, message: message.into(), retry_after: None }
    }
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for EngineError {}

pub type EngineResult<T> = Result<T, EngineError>;

// The traits are blocking. Local calls run on the inference threads and API calls on the
// thread that asks, so nothing here may be called from the window's thread.

pub trait Describer: Send + Sync {
    fn describe(&self, picture: &RgbImage) -> EngineResult<Described>;
}

pub trait Grounder: Send + Sync {
    fn ground(&self, picture: &RgbImage, phrase: &str) -> EngineResult<Grounded>;
}

pub trait Reranker: Send + Sync {
    fn rerank(&self, query: &str, thumbs: &[RgbImage]) -> EngineResult<Reranked>;
}

pub trait QueryRewriter: Send + Sync {
    fn understand(&self, query: &str) -> EngineResult<Understood>;
}

// The two kinds of embedding space. Every vector comes back with length one, so that
// likeness is a dot product. The models on this PC are reached through the inference
// engine and not through these traits; an API embedding space implements them.

/// Pictures and text in one space: a query is compared with the pictures themselves.
pub trait JointEncoder: Send + Sync {
    fn dim(&self) -> usize;
    fn embed_images(&self, pictures: &[RgbImage]) -> EngineResult<Vec<Vec<f32>>>;
    fn embed_text(&self, queries: &[&str]) -> EngineResult<Vec<Vec<f32>>>;
}

/// Text only: a query is compared with the pictures' captions. A query and a passage are
/// told apart because some models want them marked.
pub trait TextEncoder: Send + Sync {
    fn dim(&self) -> usize;
    fn embed_passages(&self, passages: &[&str]) -> EngineResult<Vec<Vec<f32>>>;
    fn embed_query(&self, query: &str) -> EngineResult<Vec<f32>>;
}
