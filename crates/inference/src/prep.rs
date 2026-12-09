//! Resizing a decoded picture to what each model takes. These run on the decoding threads;
//! the inference thread only normalises and runs the model.
use fast_image_resize as fr;
use image::RgbImage;

pub const SEM_SIZE: u32 = 256;
pub const INST_SIZE: u32 = 224;
pub const DETECTOR_SIZE: u32 = 512;

pub(crate) fn resize(src: &RgbImage, w: u32, h: u32, filter: fr::FilterType) -> RgbImage {
    if (w, h) == (src.width(), src.height()) {
        return src.clone();
    }
    let from = fr::images::ImageRef::new(src.width(), src.height(), src.as_raw(), fr::PixelType::U8x3).expect("an RGB buffer of its own size");
    let mut to = fr::images::Image::new(w, h, fr::PixelType::U8x3);
    fr::Resizer::new().resize(&from, &mut to, &fr::ResizeOptions::new().resize_alg(fr::ResizeAlg::Convolution(filter))).expect("same pixel type on both sides");
    RgbImage::from_raw(w, h, to.into_vec()).expect("the buffer has the size asked for")
}

/// SigLIP 2: the whole picture squeezed to 256 x 256, no crop.
pub fn sem(img: &RgbImage) -> Vec<u8> {
    resize(img, SEM_SIZE, SEM_SIZE, fr::FilterType::Bilinear).into_raw()
}

/// Florence-2: the whole picture squeezed to 768 x 768.
pub fn florence(img: &RgbImage) -> Vec<u8> {
    let size = crate::text_models::FLORENCE_SIZE;
    resize(img, size, size, fr::FilterType::CatmullRom).into_raw()
}

/// The detector: the whole picture squeezed to 512 x 512.
pub fn detector(img: &RgbImage) -> Vec<u8> {
    resize(img, DETECTOR_SIZE, DETECTOR_SIZE, fr::FilterType::Bilinear).into_raw()
}

/// DINOv2: short edge to 256, then the middle 224 x 224.
pub fn inst(img: &RgbImage) -> Vec<u8> {
    let (w, h) = (img.width() as f64, img.height() as f64);
    let (nw, nh) = if w < h { (256, ((h * 256.0 / w) as u32).max(256)) } else { (((w * 256.0 / h) as u32).max(256), 256) };
    let r = resize(img, nw, nh, fr::FilterType::CatmullRom);
    image::imageops::crop_imm(&r, (nw - INST_SIZE) / 2, (nh - INST_SIZE) / 2, INST_SIZE, INST_SIZE).to_image().into_raw()
}

/// The part of a picture inside a box given in 0..1 coordinates.
pub fn crop(img: &RgbImage, b: [f32; 4]) -> RgbImage {
    let (w, h) = (img.width() as f32, img.height() as f32);
    let x1 = (b[0] * w).floor().clamp(0.0, w - 1.0) as u32;
    let y1 = (b[1] * h).floor().clamp(0.0, h - 1.0) as u32;
    let x2 = (b[2] * w).ceil().clamp(x1 as f32 + 1.0, w) as u32;
    let y2 = (b[3] * h).ceil().clamp(y1 as f32 + 1.0, h) as u32;
    image::imageops::crop_imm(img, x1, y1, x2 - x1, y2 - y1).to_image()
}

/// A fixed picture for the self-test: gradients, a disc and stripes, the same on every PC.
pub fn test_picture(size: u32) -> Vec<u8> {
    let s = size as i64;
    let mut out = Vec::with_capacity((size * size * 3) as usize);
    for y in 0..s {
        for x in 0..s {
            let disc = (x - s / 3).pow(2) + (y - s / 2).pow(2) < (s / 5).pow(2);
            let stripe = ((x + 2 * y) * 16 / s) % 2 == 0 && x > s / 2;
            let (r, g, b) = if disc { (230, 60 + 120 * y / s, 40) } else if stripe { (30, 90, 200 - 100 * x / s) } else { (255 * x / s, 255 * y / s, 128 + 100 * (x - y) / s) };
            out.extend([r.clamp(0, 255) as u8, g.clamp(0, 255) as u8, b.clamp(0, 255) as u8]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        let img = RgbImage::from_fn(400, 300, |x, y| image::Rgb([x as u8, y as u8, 7]));
        assert_eq!(sem(&img).len(), 256 * 256 * 3);
        assert_eq!(inst(&img).len(), 224 * 224 * 3);
        assert_eq!(detector(&img).len(), 512 * 512 * 3);
        // Narrower than the model's input in one direction: still the right size.
        let thin = RgbImage::new(40, 900);
        assert_eq!(inst(&thin).len(), 224 * 224 * 3);
        let c = crop(&img, [0.25, 0.5, 0.75, 1.0]);
        assert_eq!((c.width(), c.height()), (200, 150));
        assert_eq!(crop(&img, [0.999, 0.999, 1.5, 1.5]).dimensions(), (1, 1));
        assert_eq!(test_picture(64), test_picture(64));
    }
}
