//! What engines there are, what each can do and what it costs.
use smriti_core::roles::{Choice, Engines, Role, Usage};

pub struct ModelInfo {
    pub id: &'static str,
    pub label: &'static str,
    pub roles: &'static [Role],
    /// List price in US dollars per million tokens. Zero on this PC.
    pub usd_in: f64,
    pub usd_out: f64,
    /// About what one 512-pixel thumbnail counts as.
    pub image_tokens: u32,
    /// Model files a local engine needs (ids in `models.toml`).
    pub files: &'static [&'static str],
    /// This build can run it.
    pub available: bool,
    pub note: &'static str,
}

pub struct EngineInfo {
    pub id: &'static str,
    pub name: &'static str,
    pub api: bool,
    pub models: &'static [ModelInfo],
    /// What the provider keeps, shown beside the key field.
    pub retention: &'static str,
}

/// Every engine. A new one is a file with an `INFO` and a line here.
pub fn engines() -> [&'static EngineInfo; 4] {
    [&crate::local::INFO, &crate::anthropic::INFO, &crate::gemini::INFO, &crate::openai::INFO]
}

pub fn engine(id: &str) -> Option<&'static EngineInfo> {
    engines().into_iter().find(|e| e.id == id)
}

pub fn model(choice: &Choice) -> Option<&'static ModelInfo> {
    engine(&choice.engine)?.models.iter().find(|m| m.id == choice.model)
}

/// The model the Test button asks: the engine's first that describes.
pub fn test_model(engine_id: &str) -> Option<&'static ModelInfo> {
    engine(engine_id)?.models.iter().find(|m| m.roles.contains(&Role::Describe))
}

pub fn valid(role: Role, choice: &Choice) -> bool {
    model(choice).is_some_and(|m| m.roles.contains(&role))
}

/// Put back the default for any role whose choice this build does not know.
pub fn sanitize(engines: &mut Engines) {
    let defaults = Engines::default();
    for role in Role::ALL {
        if !valid(role, engines.of(role)) {
            *engines.of_mut(role) = defaults.of(role).clone();
        }
    }
}

pub fn cost(m: &ModelInfo, input_tokens: u32, output_tokens: u32) -> f64 {
    (input_tokens as f64 * m.usd_in + output_tokens as f64 * m.usd_out) / 1e6
}

pub fn usage(m: &ModelInfo, input_tokens: u32, output_tokens: u32) -> Usage {
    Usage { input_tokens, output_tokens, cost_usd: cost(m, input_tokens, output_tokens) }
}

/// Thumbnails a rerank request carries.
pub const RERANK_THUMBS: u32 = 20;

/// About what `items` requests of a role cost with this model, from list prices: pictures
/// for describing and grounding, queries for the other two.
pub fn estimate(m: &ModelInfo, role: Role, items: u32) -> f64 {
    let (input, output) = match role {
        Role::Describe => (m.image_tokens + 60, 90),
        Role::Ground => (m.image_tokens + 90, 60),
        Role::Understand => (220, 150),
        Role::Rerank => (RERANK_THUMBS * m.image_tokens + 120, 80),
    };
    items as f64 * cost(m, input, output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_local_and_valid() {
        let e = Engines::default();
        for role in Role::ALL {
            assert!(e.of(role).is_local());
            assert!(valid(role, e.of(role)), "{role:?}");
        }
    }

    #[test]
    fn unknown_choices_go_back_to_the_default() {
        let choice = |engine: &str, model: &str| Choice { engine: engine.into(), model: model.into() };
        let mut e = Engines { describe: choice("anthropic", "claude-haiku-5-5"), ground: choice("ollama", "llava"), rerank: choice("openai", "text-embedding-3-small"), ..Engines::default() };
        sanitize(&mut e);
        assert_eq!(e.describe.engine, "anthropic");
        assert_eq!(e.ground, Engines::default().ground);
        assert_eq!(e.rerank, Engines::default().rerank);
    }

    #[test]
    fn every_api_can_describe_and_has_prices() {
        for e in engines().into_iter().filter(|e| e.api) {
            let m = test_model(e.id).unwrap();
            assert!(m.usd_in > 0.0 && m.usd_out > 0.0 && m.image_tokens > 0, "{}", e.id);
            assert!(!e.retention.is_empty());
            // 50,000 captions on the cheapest model of each API stay within the plan's range.
            let all = estimate(m, Role::Describe, 50_000);
            assert!((1.0..25.0).contains(&all), "{} {all}", e.id);
        }
        assert!(engines().iter().filter(|e| !e.api).all(|e| e.models.iter().all(|m| m.usd_in == 0.0)));
    }
}
