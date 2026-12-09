//! What sort of image a picture is: a photograph, a screenshot, a document or a graphic.
//! No model of its own: the picture's stored SigLIP 2 vector is compared with the vectors of
//! a few fixed phrases, which the query encoder makes once per run.
use anyhow::Result;
use smriti_inference::Engine;

/// Changing the phrases or the bar changes this, and every folder is sorted again.
pub const VERSION: &str = "1";

const PHRASES: [(&str, &[&str]); 4] = [
    ("photo", &["a photograph", "a photo taken with a camera"]),
    ("screenshot", &["a screenshot of a phone or computer screen", "a screenshot of an app or a web page"]),
    ("document", &["a scanned document", "a photo of a page of printed text"]),
    ("graphic", &["a poster or an illustration", "a drawing, a diagram or a digital artwork"]),
];

/// How far the best kind must be ahead of the second for the picture to get a label. Set on
/// the test pictures (docs/PLAN.md, Phase 5): below it the calls were as often wrong as right.
pub const MIN_MARGIN: f32 = 0.01;

pub struct Labels(Vec<(&'static str, Vec<Vec<f32>>)>);

impl Labels {
    pub fn make(engine: &Engine) -> Result<Labels> {
        let mut out = Vec::new();
        for (kind, phrases) in PHRASES {
            out.push((kind, phrases.iter().map(|p| engine.embed_text(p)).collect::<Result<Vec<_>>>()?));
        }
        Ok(Labels(out))
    }

    /// The kind whose phrases the picture is closest to, and its lead over the next kind.
    pub fn classify(&self, picture: &[f32]) -> (&'static str, f32) {
        let dot = |v: &Vec<f32>| v.iter().zip(picture).map(|(a, b)| a * b).sum::<f32>();
        let mut scores: Vec<(&'static str, f32)> = self.0.iter().map(|(kind, vs)| (*kind, vs.iter().map(dot).fold(f32::MIN, f32::max))).collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        (scores[0].0, scores[0].1 - scores[1].1)
    }
}
