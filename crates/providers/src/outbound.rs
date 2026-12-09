//! The one place a picture is made ready to leave this PC. An `OutboundImage` can only be
//! built here, and the API clients accept nothing else, so no other code can send image bytes.
use base64::Engine as _;
use image::RgbImage;
use smriti_core::roles::{EngineError, ErrorKind, EngineResult};

/// Long edge of what is sent: the size of a stored thumbnail.
pub const MAX_EDGE: u32 = smriti_core::THUMB_EDGE;
const QUALITY: u8 = 85;

/// Whether these pictures may be sent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Consent {
    /// A folder's pictures: the user has, or has not, confirmed sending them.
    Folder { confirmed: bool },
    /// The sample picture that ships with the app.
    Sample,
}

pub struct OutboundImage {
    jpeg: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

impl OutboundImage {
    pub fn base64(&self) -> String {
        base64::engine::general_purpose::STANDARD.encode(&self.jpeg)
    }

    pub fn bytes(&self) -> usize {
        self.jpeg.len()
    }
}

/// Downscale to a thumbnail and encode afresh as JPEG. Only pixels go in, so the file's
/// EXIF, GPS position and other metadata cannot come out. Refused for a folder whose
/// pictures have not been confirmed for sending.
pub fn prepare(picture: &RgbImage, consent: Consent) -> EngineResult<OutboundImage> {
    if consent == (Consent::Folder { confirmed: false }) {
        return Err(EngineError::new(ErrorKind::NotConfirmed, "Sending this folder's pictures to an API has not been confirmed."));
    }
    let (w, h) = picture.dimensions();
    if w == 0 || h == 0 {
        return Err(EngineError::new(ErrorKind::Rejected, "The picture is empty."));
    }
    let scale = (MAX_EDGE as f64 / w.max(h) as f64).min(1.0);
    let small;
    let picture = if scale < 1.0 {
        small = image::imageops::resize(picture, ((w as f64 * scale).round() as u32).max(1), ((h as f64 * scale).round() as u32).max(1), image::imageops::FilterType::Triangle);
        &small
    } else {
        picture
    };
    let mut jpeg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, QUALITY).encode_image(picture).map_err(|e| EngineError::new(ErrorKind::Rejected, format!("The picture could not be encoded: {e}")))?;
    Ok(OutboundImage { jpeg, width: picture.width(), height: picture.height() })
}

/// The picture the Test button sends: drawn for this app, with a house, a tree, the sun and
/// the words "SMRITI 42".
pub fn sample() -> RgbImage {
    image::load_from_memory(include_bytes!("../assets/sample.jpg")).expect("the bundled sample picture decodes").to_rgb8()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downscaled_reencoded_and_bare() {
        let big = RgbImage::from_fn(2000, 1000, |x, y| image::Rgb([(x % 255) as u8, (y % 255) as u8, 90]));
        let out = prepare(&big, Consent::Folder { confirmed: true }).unwrap();
        assert_eq!((out.width, out.height), (512, 256));
        let bytes = base64::engine::general_purpose::STANDARD.decode(out.base64()).unwrap();
        assert!(bytes.starts_with(&[0xFF, 0xD8]));
        // No EXIF block: the encoder writes pixels only.
        assert!(!bytes.windows(4).any(|w| w == b"Exif"));
        let small = prepare(&RgbImage::new(300, 200), Consent::Sample).unwrap();
        assert_eq!((small.width, small.height), (300, 200));
    }

    #[test]
    fn unconfirmed_folder_is_refused() {
        let e = prepare(&RgbImage::new(10, 10), Consent::Folder { confirmed: false }).err().unwrap();
        assert_eq!(e.kind, ErrorKind::NotConfirmed);
    }

    #[test]
    fn sample_is_a_thumbnail() {
        let s = sample();
        assert_eq!(s.dimensions(), (512, 384));
    }
}
