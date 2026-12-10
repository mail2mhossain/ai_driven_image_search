//! Engine registry, settings routing, key storage and the Anthropic, Gemini and OpenAI
//! clients. Adding an engine is one file here plus one line in `registry::engines`.
pub mod anthropic;
pub mod chat;
pub mod gemini;
pub mod keys;
pub mod local;
pub mod openai;
pub mod outbound;
pub mod registry;
pub mod router;
pub mod spaces;
pub mod transport;

pub use keys::{CredentialStore, KeyStore, MemoryKeys};
pub use outbound::{Consent, OutboundImage};
pub use router::{Router, UsageSink};
pub use transport::{Http, Policy, Transport};
