//! One file to an upright thumbnail, a perceptual hash and its EXIF facts.
use fast_image_resize as fr;
use image::RgbImage;
use smriti_core::{FileKind, THUMB_EDGE, THUMB_QUALITY, orientation_steps};
use smriti_platform::CodecError;
use std::path::Path;

pub struct Decoded {
    /// Size of the upright image.
    pub width: u32,
    pub height: u32,
    /// EXIF orientation value as stored in the file.
    pub orientation: Option<u32>,
    /// Unix seconds, reading the camera's clock as if it were UTC.
    pub taken_at: Option<i64>,
    pub camera_make: Option<String>,
    pub camera_model: Option<String>,
    /// Latitude, longitude, altitude in metres.
    pub gps: Option<(f64, f64, Option<f64>)>,
    pub thumb_jpeg: Vec<u8>,
    pub phash: u64,
    /// 256 x 256 RGB for SigLIP 2, upright, when asked for.
    pub sem_pixels: Option<Vec<u8>>,
}

#[derive(Debug)]
pub enum DecodeError {
    /// The operating system lacks the codec: nothing is recorded, so a later scan tries again.
    CodecMissing,
    Failed(String),
}

#[derive(Default)]
struct ExifFacts {
    orientation: Option<u32>,
    taken_at: Option<i64>,
    make: Option<String>,
    model: Option<String>,
    gps: Option<(f64, f64, Option<f64>)>,
}

/// The stored pixels of a file, and how to turn them upright.
fn load(bytes: &[u8], path: &Path, kind: FileKind, facts: &ExifFacts) -> Result<(RgbImage, u8, bool), DecodeError> {
    let fail = |e: image::ImageError| DecodeError::Failed(e.to_string());
    let (full, upright_already) = match kind {
        FileKind::Heic => match smriti_platform::decode_with_system_codec(path) {
            Ok(p) => (RgbImage::from_raw(p.width, p.height, p.rgb).ok_or_else(|| DecodeError::Failed("the codec returned a short buffer".into()))?, true),
            Err(CodecError::Missing(_)) => return Err(DecodeError::CodecMissing),
            Err(CodecError::Failed(m)) => return Err(DecodeError::Failed(m)),
        },
        FileKind::Jpeg => (image::load_from_memory_with_format(bytes, image::ImageFormat::Jpeg).map_err(fail)?.to_rgb8(), false),
        FileKind::Png => (image::load_from_memory_with_format(bytes, image::ImageFormat::Png).map_err(fail)?.to_rgb8(), false),
        FileKind::Bmp => (image::load_from_memory_with_format(bytes, image::ImageFormat::Bmp).map_err(fail)?.to_rgb8(), false),
        FileKind::Webp => (image::load_from_memory_with_format(bytes, image::ImageFormat::WebP).map_err(fail)?.to_rgb8(), false),
        _ => return Err(DecodeError::Failed("not an image format this app reads".into())),
    };
    if full.width() == 0 || full.height() == 0 {
        return Err(DecodeError::Failed("the image is empty".into()));
    }
    // The system codec hands HEIC back upright; applying the flag again would turn it twice.
    let (turns, mirror) = if upright_already { (0, false) } else { orientation_steps(facts.orientation.unwrap_or(1)) };
    Ok((full, turns, mirror))
}

fn turn(img: RgbImage, turns: u8, mirror: bool) -> RgbImage {
    let img = if mirror { image::imageops::flip_horizontal(&img) } else { img };
    match turns {
        1 => image::imageops::rotate90(&img),
        2 => image::imageops::rotate180(&img),
        3 => image::imageops::rotate270(&img),
        _ => img,
    }
}

/// The whole picture, upright, at full size: what the detector and the crops are made from.
pub fn upright(bytes: &[u8], path: &Path, kind: FileKind) -> Result<RgbImage, DecodeError> {
    let (full, turns, mirror) = load(bytes, path, kind, &read_exif(bytes))?;
    Ok(turn(full, turns, mirror))
}

/// Decode a file once and take from that one decode everything the catalogue needs. With
/// `for_model`, also the 256 x 256 pixels SigLIP 2 reads: they come from the decoded picture
/// and never from the saved thumbnail, whose JPEG compression moves the vector.
pub fn decode(bytes: &[u8], path: &Path, kind: FileKind, for_model: bool) -> Result<Decoded, DecodeError> {
    let facts = read_exif(bytes);
    let fail = |e: image::ImageError| DecodeError::Failed(e.to_string());
    let (full, turns, mirror) = load(bytes, path, kind, &facts)?;

    let scale = (THUMB_EDGE as f64 / full.width().max(full.height()) as f64).min(1.0);
    let (tw, th) = (((full.width() as f64 * scale).round() as u32).max(1), ((full.height() as f64 * scale).round() as u32).max(1));
    let thumb = turn(resize(&full, tw, th, fr::FilterType::Lanczos3).map_err(DecodeError::Failed)?, turns, mirror);
    let (width, height) = if turns % 2 == 1 { (full.height(), full.width()) } else { (full.width(), full.height()) };
    // Squeezing to a square and then turning gives the same pixels as turning first.
    let sem_pixels = for_model.then(|| {
        let side = smriti_inference::prep::SEM_SIZE;
        turn(RgbImage::from_raw(side, side, smriti_inference::prep::sem(&full)).expect("a square of the model's size"), turns, mirror).into_raw()
    });

    let mut thumb_jpeg = Vec::with_capacity(48 * 1024);
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut thumb_jpeg, THUMB_QUALITY).encode_image(&thumb).map_err(fail)?;
    let phash = perceptual_hash(&thumb).map_err(DecodeError::Failed)?;
    Ok(Decoded { width, height, orientation: facts.orientation, taken_at: facts.taken_at, camera_make: facts.make, camera_model: facts.model, gps: facts.gps, thumb_jpeg, phash, sem_pixels })
}

fn resize(src: &RgbImage, w: u32, h: u32, filter: fr::FilterType) -> Result<RgbImage, String> {
    if (w, h) == (src.width(), src.height()) {
        return Ok(src.clone());
    }
    let from = fr::images::ImageRef::new(src.width(), src.height(), src.as_raw(), fr::PixelType::U8x3).map_err(|e| e.to_string())?;
    let mut to = fr::images::Image::new(w, h, fr::PixelType::U8x3);
    fr::Resizer::new().resize(&from, &mut to, &fr::ResizeOptions::new().resize_alg(fr::ResizeAlg::Convolution(filter))).map_err(|e| e.to_string())?;
    RgbImage::from_raw(w, h, to.into_vec()).ok_or_else(|| "resize buffer".to_string())
}

/// 64-bit DCT hash: the image as 32 x 32 grey, its lowest 8 x 8 frequencies without the
/// average, one bit per frequency above their median.
pub fn perceptual_hash(img: &RgbImage) -> Result<u64, String> {
    const N: usize = 32;
    let small = resize(img, N as u32, N as u32, fr::FilterType::Box)?;
    let grey: Vec<f64> = small.pixels().map(|p| 0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64).collect();
    let cos: Vec<f64> = (0..8 * N).map(|i| ((2 * (i % N) + 1) as f64 * (i / N) as f64 * std::f64::consts::PI / (2 * N) as f64).cos()).collect();
    // rows[y][u] = sum over x; then low[v][u] = sum over y.
    let mut rows = vec![0f64; N * 8];
    for y in 0..N {
        for u in 0..8 {
            rows[y * 8 + u] = (0..N).map(|x| grey[y * N + x] * cos[u * N + x]).sum();
        }
    }
    let mut low = Vec::with_capacity(64);
    for v in 0..8 {
        for u in 0..8 {
            low.push((0..N).map(|y| rows[y * 8 + u] * cos[v * N + y]).sum::<f64>());
        }
    }
    let mut sorted: Vec<f64> = low[1..].to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median = sorted[sorted.len() / 2];
    Ok(low.iter().enumerate().skip(1).fold(0u64, |bits, (i, &v)| if v > median { bits | 1 << i } else { bits }))
}

fn read_exif(bytes: &[u8]) -> ExifFacts {
    use exif::{In, Tag, Value};
    let Ok(data) = exif::Reader::new().read_from_container(&mut std::io::Cursor::new(bytes)) else { return ExifFacts::default() };
    let text = |tag: Tag| -> Option<String> {
        match &data.get_field(tag, In::PRIMARY)?.value {
            Value::Ascii(parts) => parts.first().map(|b| String::from_utf8_lossy(b).trim_matches(['\0', ' ']).to_owned()).filter(|s| !s.is_empty()),
            _ => None,
        }
    };
    let degrees = |tag: Tag, reference: Tag, negative: &str| -> Option<f64> {
        let Value::Rational(r) = &data.get_field(tag, In::PRIMARY)?.value else { return None };
        if r.len() < 3 || r.iter().any(|x| x.denom == 0) {
            return None;
        }
        let d = r[0].to_f64() + r[1].to_f64() / 60.0 + r[2].to_f64() / 3600.0;
        Some(if text(reference).as_deref() == Some(negative) { -d } else { d })
    };
    let altitude = || -> Option<f64> {
        let Value::Rational(r) = &data.get_field(Tag::GPSAltitude, In::PRIMARY)?.value else { return None };
        let a = r.first().filter(|x| x.denom != 0)?.to_f64();
        let below = data.get_field(Tag::GPSAltitudeRef, In::PRIMARY).and_then(|f| f.value.get_uint(0)) == Some(1);
        Some(if below { -a } else { a })
    };
    let gps = match (degrees(Tag::GPSLatitude, Tag::GPSLatitudeRef, "S"), degrees(Tag::GPSLongitude, Tag::GPSLongitudeRef, "W")) {
        (Some(lat), Some(lon)) if lat.abs() <= 90.0 && lon.abs() <= 180.0 && (lat, lon) != (0.0, 0.0) => Some((lat, lon, altitude())),
        _ => None,
    };
    ExifFacts {
        orientation: data.get_field(Tag::Orientation, In::PRIMARY).and_then(|f| f.value.get_uint(0)).filter(|o| (1..=8).contains(o)),
        taken_at: text(Tag::DateTimeOriginal).or_else(|| text(Tag::DateTime)).as_deref().and_then(parse_exif_time),
        make: text(Tag::Make),
        model: text(Tag::Model),
        gps,
    }
}

/// "2024:03:09 14:05:33" as Unix seconds, taking the camera's clock as UTC.
pub fn parse_exif_time(s: &str) -> Option<i64> {
    let n: Vec<i64> = s.split([':', ' ', '-', 'T']).filter(|p| !p.is_empty()).take(6).map(|p| p.trim().parse().ok()).collect::<Option<_>>()?;
    let [y, m, d, hh, mm, ss] = n[..] else { return None };
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) || y < 1900 || hh > 23 || mm > 59 || ss > 60 {
        return None;
    }
    // Days from 1970-01-01 (Howard Hinnant's civil-date arithmetic).
    let y2 = if m <= 2 { y - 1 } else { y };
    let era = y2.div_euclid(400);
    let yoe = y2 - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some((era * 146097 + doe - 719468) * 86400 + hh * 3600 + mm * 60 + ss)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exif_time() {
        assert_eq!(parse_exif_time("1970:01:01 00:00:00"), Some(0));
        assert_eq!(parse_exif_time("2024:03:09 14:05:33"), Some(1709993133));
        assert_eq!(parse_exif_time("0000:00:00 00:00:00"), None);
        assert_eq!(parse_exif_time("garbage"), None);
    }

    fn picture(seed: u32) -> RgbImage {
        RgbImage::from_fn(640, 480, |x, y| {
            let v = ((x * (3 + seed % 5) + y * (7 + seed % 3)) / 9 + seed * 40) % 256;
            image::Rgb([v as u8, (v / 2 + y / 4) as u8, (x / 4) as u8])
        })
    }

    #[test]
    fn phash_survives_a_resave_and_separates_pictures() {
        let a = picture(1);
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 70).encode_image(&a).unwrap();
        let resaved = image::load_from_memory(&jpeg).unwrap().to_rgb8();
        let (ha, hr, hb) = (perceptual_hash(&a).unwrap(), perceptual_hash(&resaved).unwrap(), perceptual_hash(&picture(2)).unwrap());
        assert!(smriti_core::hamming(ha, hr) <= 3, "resave moved {} bits", smriti_core::hamming(ha, hr));
        assert!(smriti_core::hamming(ha, hb) > 3);
    }
}
