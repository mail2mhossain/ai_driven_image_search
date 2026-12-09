//! Describing a picture with the models on this PC: Florence-2 writes the caption and reads
//! Latin text, the text reader reads Bengali.
use image::RgbImage;
use smriti_core::roles::{Described, Describer, EngineError, EngineResult, ErrorKind, LOCAL, Provenance, Usage};
use smriti_inference::{Engine, Kind, Priority, TextLine, prep};
use std::sync::Arc;

/// A line the reader is less sure of than this is dropped. Set on 26 photographs of Bengali
/// signs (spikes/data/bn_real): the lines read right scored 0.85 and up, and most of the
/// stray characters read out of other scripts, icons and small print scored under 0.8.
pub const MIN_LINE_CONFIDENCE: f32 = 0.8;
/// The share of a kept line that must be Bengali. A misread line has Latin letters and
/// digits in the middle of its words.
const MIN_BENGALI_SHARE: f32 = 0.7;
/// The bar for deciding that a picture has Latin text, which is what sends it to
/// Florence-2's own text reading. Real printed English scores 0.94 and up.
const MIN_HINT_CONFIDENCE: f32 = 0.85;

pub struct LocalDescriber<'a> {
    engine: &'a Engine,
    priority: Priority,
}

fn bengali(c: char) -> bool {
    ('\u{0980}'..='\u{09FF}').contains(&c)
}

/// The share of a line's characters, spaces apart, that are Bengali.
fn bengali_share(text: &str) -> f32 {
    let all = text.chars().filter(|c| !c.is_whitespace()).count();
    if all == 0 { 0.0 } else { text.chars().filter(|c| bengali(*c)).count() as f32 / all as f32 }
}

/// A line worth keeping as Bengali text: mostly Bengali, and more than a stray letter or
/// two. An icon or a logo comes back from the reader as one Bengali letter among symbols.
fn bengali_line(l: &TextLine) -> bool {
    l.confidence >= MIN_LINE_CONFIDENCE && bengali_share(&l.text) >= MIN_BENGALI_SHARE && l.text.chars().filter(|c| bengali(*c)).count() >= 3
}

/// Florence-2 reads only Latin script. Shown Bengali, it answers in Devanagari that means
/// nothing. This keeps the Latin words of its answer and drops everything else.
fn latin_only(text: &str) -> String {
    let kept: String = text.chars().map(|c| if (c as u32) < 0x250 || (0x2000..=0x20CF).contains(&(c as u32)) { c } else { ' ' }).collect();
    kept.split_whitespace().filter(|w| w.chars().any(char::is_alphanumeric)).collect::<Vec<_>>().join(" ")
}

/// What is stored as a picture's text: Florence-2's reading of the Latin text, then the
/// Bengali lines of the reader. The reader's Latin lines are left out, because Florence-2
/// reads the same lines better.
pub fn merge_text(latin: Option<&str>, lines: &[TextLine]) -> String {
    let mut parts: Vec<String> = latin.map(latin_only).filter(|t| !t.is_empty()).into_iter().collect();
    parts.extend(lines.iter().filter(|l| bengali_line(l)).map(|l| l.text.clone()));
    parts.join("\n")
}

impl<'a> LocalDescriber<'a> {
    /// The engine's describer, at indexing priority or (for a check from the command line)
    /// ahead of it.
    pub fn new(engine: &'a Engine, priority: Priority) -> LocalDescriber<'a> {
        LocalDescriber { engine, priority }
    }

    /// The files it needs are in the models folder.
    pub fn installed(engine: &Engine) -> bool {
        engine.files_installed(&[Kind::Describer, Kind::Reader])
    }
}

impl Describer for LocalDescriber<'_> {
    fn describe(&self, picture: &RgbImage) -> EngineResult<Described> {
        let failed = |e: anyhow::Error| EngineError::new(ErrorKind::NotAvailable, format!("{e:#}"));
        let lines = self.engine.read_text(self.priority, Arc::new(picture.clone())).map_err(failed)?;
        // Florence-2 invents text for a picture that has none, and writes Latin letters for
        // Bengali ones: it is asked only when the reader saw a line that is mostly Latin.
        let has_latin = lines.iter().any(|l| l.confidence >= MIN_HINT_CONFIDENCE && l.text.chars().filter(|c| c.is_ascii_alphanumeric()).count() >= 3 && bengali_share(&l.text) < 0.5);
        let (caption, latin) = self.engine.describe(self.priority, prep::florence(picture), has_latin).map_err(failed)?;
        Ok(Described { caption, text: merge_text(latin.as_deref(), &lines), provenance: Provenance { engine: LOCAL.into(), model: "florence-2-base".into() }, usage: Usage::default() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_is_merged_by_script() {
        let line = |text: &str, confidence: f32| TextLine { text: text.into(), confidence, bbox: [0.0; 4] };
        let lines = [line("ঢাকা বিশ্ববিদ্যালয়", 0.9), line("OPEN 9 AM", 0.9), line("ককক", 0.2), line("শুক্রবার বন্ধ 5 PM", 0.9), line("^ দ ` ` `", 0.9), line("| ০ @ | &৫", 0.9), line("চ9া6য়", 0.9), line("মিকোটী", 0.79)];
        assert_eq!(merge_text(Some("OPEN  9 AM\nto 5 PM"), &lines), "OPEN 9 AM to 5 PM\nঢাকা বিশ্ববিদ্যালয়\nশুক্রবার বন্ধ 5 PM");
        assert_eq!(merge_text(None, &lines[1..3]), "");
        assert_eq!(merge_text(Some("शश्रीक द्ारियोगDURGAPURMSL-73 ( २ ) - €5"), &[]), "DURGAPURMSL-73 €5");
        assert!(bengali_share("Dhaka 1971") == 0.0 && bengali_share("ঢাকা") == 1.0);
    }
}
