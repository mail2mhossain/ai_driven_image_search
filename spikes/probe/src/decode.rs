//! Phase 0 spike: cost of the CPU side of indexing one photo: read + JPEG decode,
//! resize for the thumbnail (512 px) and for the model (256 x 256), thumbnail encode.
//! decode <image> [iters] [threads]
use anyhow::Result;
use fast_image_resize as fr;
use image::imageops::FilterType;
use rayon::prelude::*;
use std::time::Instant;

fn med(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn fast(src: &image::RgbImage, w: u32, h: u32, alg: fr::ResizeAlg) -> Result<Vec<u8>> {
    let s = fr::images::ImageRef::new(src.width(), src.height(), src.as_raw(), fr::PixelType::U8x3)?;
    let mut d = fr::images::Image::new(w, h, fr::PixelType::U8x3);
    fr::Resizer::new().resize(&s, &mut d, &fr::ResizeOptions::new().resize_alg(alg))?;
    Ok(d.into_vec())
}

fn one(path: &str) -> Result<[f64; 7]> {
    let t = Instant::now();
    let bytes = std::fs::read(path)?;
    let read = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let img = image::load_from_memory(&bytes)?.to_rgb8();
    let dec = t.elapsed().as_secs_f64() * 1e3;
    let (w, h) = img.dimensions();
    let (tw, th) = if w >= h { (512, (512 * h / w).max(1)) } else { ((512 * w / h).max(1), 512) };
    let t = Instant::now();
    let _slow = image::imageops::resize(&img, tw, th, FilterType::Lanczos3);
    let slow = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let thumb = fast(&img, tw, th, fr::ResizeAlg::Convolution(fr::FilterType::Lanczos3))?;
    let fast_thumb = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let _m = fast(&img, 256, 256, fr::ResizeAlg::Convolution(fr::FilterType::Bilinear))?;
    let fast_model = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let mut jpg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpg, 85).encode(&thumb, tw, th, image::ExtendedColorType::Rgb8)?;
    let enc_jpg = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let mut webp = Vec::new();
    image::codecs::webp::WebPEncoder::new_lossless(&mut webp).encode(&thumb, tw, th, image::ExtendedColorType::Rgb8)?;
    let enc_webp = t.elapsed().as_secs_f64() * 1e3;
    if std::env::var("SIZES").is_ok() {
        println!("{w} x {h}  file {} KB  thumb {tw} x {th}  jpeg q85 {} KB  lossless webp {} KB", bytes.len() / 1024, jpg.len() / 1024, webp.len() / 1024);
    }
    Ok([read, dec, slow, fast_thumb, fast_model, enc_jpg, enc_webp])
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let iters: usize = a.get(1).map(|x| x.parse().unwrap()).unwrap_or(10);
    let threads: usize = a.get(2).map(|x| x.parse().unwrap()).unwrap_or(8);
    unsafe { std::env::set_var("SIZES", "1") };
    one(&a[0])?;
    unsafe { std::env::remove_var("SIZES") };
    let runs: Vec<[f64; 7]> = (0..iters).map(|_| one(&a[0]).unwrap()).collect();
    let names = ["read file", "JPEG decode", "resize 512 (image crate, Lanczos)", "resize 512 (fast_image_resize, Lanczos)", "resize 256x256 (fast, bilinear)", "encode JPEG q85", "encode lossless WebP"];
    for (k, n) in names.iter().enumerate() {
        println!("{:>42}  {:7.1} ms", n, med(runs.iter().map(|r| r[k]).collect()));
    }
    // Throughput with several photos decoded at once (decode + both fast resizes + JPEG encode).
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
    let n = threads * 6;
    let t = Instant::now();
    pool.install(|| (0..n).into_par_iter().for_each(|_| { one(&a[0]).unwrap(); }));
    let s = t.elapsed().as_secs_f64();
    println!("{threads} threads: {n} photos in {s:.2} s = {:.1} photos/s (includes the slow resize and both encoders)", n as f64 / s);
    Ok(())
}
