//! From what was typed to an expression for the keyword index (SQLite FTS5).
//!
//! Nothing typed reaches the index as syntax: the query is cut into words here, and each
//! word goes in between double quotes, where FTS5 reads it as text and nothing else.

/// English words that say nothing about a picture. With them in, every caption matches.
const STOP: [&str; 32] = [
    "a", "an", "the", "of", "in", "on", "at", "with", "and", "or", "to", "for", "is", "are", "by", "from", "my", "me", "i", "it", "this", "that", "as", "be", "was", "were", "some", "any", "there",
    "photo", "picture", "image",
];

/// A character that is part of a word: a letter or digit of any script, or a mark that
/// joins to one (Bengali vowel signs and the hasanta are marks, not letters).
fn in_word(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '\u{0300}'..='\u{036F}' | '\u{0900}'..='\u{0DFF}' | '\u{200C}' | '\u{200D}')
}

fn bengali(word: &str) -> bool {
    word.chars().any(|c| ('\u{0980}'..='\u{09FF}').contains(&c))
}

/// One spelling for the Bengali letters that Unicode can write two ways: ড়, ঢ় and য় as
/// one character or as the letter and a dot below, ো and ৌ as one sign or as two. A
/// keyboard gives one form and the text reader the other, and to the index they are
/// different words. Both the indexed text and the query pass through here.
pub fn fold(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match (out.chars().next_back(), c as u32) {
            (_, 0x09DC) => out.push_str("\u{09A1}\u{09BC}"),
            (_, 0x09DD) => out.push_str("\u{09A2}\u{09BC}"),
            (_, 0x09DF) => out.push_str("\u{09AF}\u{09BC}"),
            (Some('\u{09C7}'), 0x09BE) => {
                out.pop();
                out.push('\u{09CB}');
            }
            (Some('\u{09C7}'), 0x09D7) => {
                out.pop();
                out.push('\u{09CC}');
            }
            _ => out.push(c),
        }
    }
    out
}

/// The words of a query that are worth looking up, lower-cased, each once.
pub fn words(query: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for word in fold(query).split(|c: char| !in_word(c)).map(str::to_lowercase) {
        let long_enough = bengali(&word) || word.chars().count() >= 2;
        if !word.is_empty() && long_enough && !STOP.contains(&word.as_str()) && !out.contains(&word) {
            out.push(word);
        }
    }
    out
}

/// The FTS5 expression: any of the words. A Bengali word also matches as the beginning of
/// a longer one, because Bengali adds its case endings to the word (সৈকত finds সৈকতে).
/// None when the query has no word to look up.
pub fn expression(query: &str) -> Option<String> {
    let parts: Vec<String> = words(query).iter().map(|w| if bengali(w) { format!("\"{w}\"*") } else { format!("\"{w}\"") }).collect();
    (!parts.is_empty()).then(|| parts.join(" OR "))
}

/// Florence-2 writes the lines of a page one after another with nothing between them, so
/// the last word of a line and the first of the next arrive glued ("storyMidjourney").
/// This returns those words cut at each capital that follows a small letter, a digit or a
/// full stop, for the keyword index to hold beside the text as read. Words with nothing to
/// cut are left out.
pub fn unglued(text: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    for word in text.split_whitespace() {
        let mut cut = String::with_capacity(word.len() + 4);
        let mut before: Option<char> = None;
        for c in word.chars() {
            if c.is_uppercase() && before.is_some_and(|b| b.is_lowercase() || b.is_ascii_digit() || matches!(b, '.' | ',' | ':' | ';' | '!' | '?' | ')')) {
                cut.push(' ');
            }
            cut.push(c);
            before = Some(c);
        }
        if cut.len() != word.len() {
            out.push(cut);
        }
    }
    out.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expressions() {
        assert_eq!(expression("A dog on the beach").unwrap(), "\"dog\" OR \"beach\"");
        assert_eq!(expression("সৈকতে একটি কুকুর").unwrap(), "\"সৈকতে\"* OR \"একটি\"* OR \"কুকুর\"*");
        // Quotes, operators and brackets never reach the index.
        assert_eq!(expression("\"dog\" AND (cat* OR NEAR) -x col:y").unwrap(), "\"dog\" OR \"cat\" OR \"near\" OR \"col\"");
        assert_eq!(expression("Dog dog DOG 9").unwrap(), "\"dog\"");
        assert!(expression("the of a !!").is_none());
        assert_eq!(fold("পানী\u{09DF} বে\u{09BE}ন"), "পানী\u{09AF}\u{09BC} ব\u{09CB}ন");
        assert_eq!(words("পানী\u{09DF}"), words("পানী\u{09AF}\u{09BC}"));
        assert_eq!(unglued("MediumMember-only storyMidjourney and Nano read.Nov 24 USA"), "Medium Member-only story Midjourney read. Nov");
        assert_eq!(words("IMG_2031.jpg ঢাকা-২০২৪"), ["img", "2031", "jpg", "ঢাকা", "২০২৪"]);
    }
}
