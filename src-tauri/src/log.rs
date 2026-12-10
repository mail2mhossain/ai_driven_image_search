//! The app's log: one text file in the data folder, for finding out what went wrong on
//! someone else's PC. It records what the app did (started, scanned, failed), never what a
//! picture shows, and every line passes through `redact`, so an API key that an error
//! message happens to repeat is not written down.
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

static FILE: OnceLock<Mutex<std::fs::File>> = OnceLock::new();

/// The file is started again once it is this large; the one before is kept beside it.
const LARGEST: u64 = 1_000_000;

pub fn dir(data_dir: &Path) -> PathBuf {
    data_dir.join("logs")
}

/// Open the log. Without it (a read-only disk), `write` does nothing.
pub fn init(data_dir: &Path) {
    let dir = dir(data_dir);
    let path = dir.join("smriti.log");
    let _ = std::fs::create_dir_all(&dir);
    if std::fs::metadata(&path).is_ok_and(|m| m.len() > LARGEST) {
        let _ = std::fs::rename(&path, dir.join("smriti.old.log"));
    }
    if let Ok(file) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
        let _ = FILE.set(Mutex::new(file));
    }
}

pub fn write(line: impl AsRef<str>) {
    let Some(file) = FILE.get() else { return };
    let seconds = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let text = format!("{} {}\n", timestamp(seconds), redact(line.as_ref()).replace('\n', " | "));
    if let Ok(mut file) = file.lock() {
        let _ = file.write_all(text.as_bytes());
    }
}

/// Seconds since 1970 as "2026-12-10 14:03:22Z".
fn timestamp(seconds: u64) -> String {
    let (days, rest) = (seconds / 86_400, seconds % 86_400);
    // Days to a date in the Gregorian calendar (Howard Hinnant's algorithm).
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (day, month) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02}Z", rest / 3600, rest % 3600 / 60, rest % 60)
}

/// The text with anything that looks like a key, a token or encoded data taken out:
/// a word that starts the way the providers' keys do, a "key=" in an address, the word
/// after "Bearer" or "x-api-key", and any unbroken run of 40 or more letters, digits and "+/=_-" that has
/// both letters and digits (encoded picture data, a checksum, a token).
pub fn redact(text: &str) -> String {
    let secret = |c: char| c.is_ascii_alphanumeric() || matches!(c, '+' | '/' | '=' | '_' | '-');
    let mut out = String::with_capacity(text.len());
    let mut hide_next = false;
    let mut rest = text;
    while !rest.is_empty() {
        let end = rest.find(|c: char| !secret(c)).unwrap_or(rest.len());
        if end == 0 {
            let c = rest.chars().next().expect("not empty");
            out.push(c);
            rest = &rest[c.len_utf8()..];
            continue;
        }
        let word = &rest[..end];
        let lower = word.to_ascii_lowercase();
        let key_like = ["sk-", "sk_", "aiza", "anthropic-", "gsk_"].iter().any(|p| lower.starts_with(p)) && word.len() >= 12 || lower.contains("key=");
        let long = word.len() >= 40 && word.chars().any(|c| c.is_ascii_digit()) && word.chars().any(|c| c.is_ascii_alphabetic());
        if hide_next || key_like || long {
            out.push_str("[removed]");
        } else {
            out.push_str(word);
        }
        hide_next = matches!(lower.as_str(), "bearer" | "x-api-key" | "x-goog-api-key" | "api-key" | "authorization");
        rest = &rest[end..];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_and_data_are_taken_out_and_the_rest_stays() {
        assert_eq!(redact("Incorrect API key provided: sk-proj-abcDEF123456ghiJKL. Check it."), "Incorrect API key provided: [removed]. Check it.");
        assert_eq!(redact("Authorization: Bearer abc123"), "Authorization: [removed] [removed]");
        assert_eq!(redact("https://example.test/v1/models?key=AIzaSyA1234567890abcdefg&x=1"), "https://example.test/v1/models?[removed]&x=1");
        assert_eq!(redact("x-api-key: short"), "x-api-key: [removed]");
        let data = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk";
        assert_eq!(redact(&format!("image: {data} end")), "image: [removed] end");
        let plain = "scan of folder 72fa5d96398105af ended: done, 38 found, D:/ছবি/IMG_20230101_123456.jpg failed";
        assert_eq!(redact(plain), plain);
    }

    #[test]
    fn dates() {
        assert_eq!(timestamp(0), "1970-01-01 00:00:00Z");
        assert_eq!(timestamp(1_796_911_402), "2026-12-10 14:03:22Z");
        assert_eq!(timestamp(951_782_400), "2000-02-29 00:00:00Z");
    }
}
