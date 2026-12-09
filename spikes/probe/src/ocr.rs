//! Phase 0 part B spike: Bengali and Latin text reading with two ONNX models, the Rust port of
//! `spikes/py/ocr.py`. Detector: PP-OCRv5 mobile (a probability map of text). Recogniser:
//! EasyOCR's first-generation Bengali model (one character per time step, CTC).
//!
//! ocr <onnxruntime.dll> <det.onnx> <rec.onnx> <chars.txt> <cpu|dml> <image> [image...]
//!     [--rec-ep cpu|dml] [--threads N] [--widths N] [--fixed N] [--side N]
//!
//! --side N: the detector sees the image scaled down so that its longer side is at most N
//! (default 960, as in the Python spike).
//!
//! --widths N: the recogniser's input width is rounded up to a multiple of N and padded on the
//! right with the crop's last column, so that fewer different shapes reach the graphics card.
//! --fixed N: the recogniser is loaded for one width, N; every crop is padded to it (a longer
//! one is squeezed to it).

use anyhow::{Result, bail};
use fast_image_resize as fr;
use ort::ep;
use ort::session::Session;
use ort::value::Tensor;
use std::time::Instant;

/// Python's round(): halves go to the even neighbour.
fn round_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 { r - x.signum() } else { r }
}

fn open(env: &ort::environment::Environment, path: &str, provider: &str, threads: usize, fixed: usize) -> Result<Session> {
    let e = |x: ort::Error| anyhow::anyhow!("{x}");
    let mut b = Session::builder(env).map_err(|x| anyhow::anyhow!("{x}"))?.with_intra_threads(threads).map_err(|x| anyhow::anyhow!("{x}"))?;
    if provider == "dml" {
        b = b.with_memory_pattern(false).map_err(|x| anyhow::anyhow!("{x}"))?;
        b = b.with_parallel_execution(false).map_err(|x| anyhow::anyhow!("{x}"))?;
        let dml = ep::DirectML::default().with_performance_preference(ep::directml::PerformancePreference::HighPerformance).build().error_on_failure();
        b = b.with_execution_providers([dml]).map_err(|x| anyhow::anyhow!("DirectML did not register: {x}"))?;
    } else if provider != "cpu" {
        bail!("provider must be cpu or dml");
    }
    if fixed > 0 {
        b = b.with_dimension_override("batch_size", 1).map_err(|x| anyhow::anyhow!("{x}"))?;
        b = b.with_dimension_override("width", fixed as i64).map_err(|x| anyhow::anyhow!("{x}"))?;
    }
    b.commit_from_file(path).map_err(e)
}

/// Boxes (x0, y0, x1, y1, pixel count) of the connected regions of a boolean map.
fn components(mask: &[bool], w: usize, h: usize) -> Vec<(usize, usize, usize, usize, usize)> {
    let mut seen = vec![false; mask.len()];
    let mut out = Vec::new();
    for start in 0..mask.len() {
        if !mask[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        let mut stack = vec![start];
        let (mut x0, mut x1, mut y0, mut y1, mut n) = (start % w, start % w, start / w, start / w, 0usize);
        while let Some(p) = stack.pop() {
            let (cx, cy) = (p % w, p / w);
            n += 1;
            x0 = x0.min(cx); x1 = x1.max(cx); y0 = y0.min(cy); y1 = y1.max(cy);
            let mut push = |q: usize| if mask[q] && !seen[q] { seen[q] = true; stack.push(q); };
            if cy + 1 < h { push(p + w); }
            if cy > 0 { push(p - w); }
            if cx + 1 < w { push(p + 1); }
            if cx > 0 { push(p - 1); }
        }
        out.push((x0, y0, x1 + 1, y1 + 1, n));
    }
    out
}

/// Text regions of the image as (x0, y0, x1, y1) in its own pixels, in reading order.
fn detect(det: &mut Session, img: &image::RgbImage, side: f64) -> Result<Vec<[f64; 4]>> {
    let (w, h) = (img.width() as f64, img.height() as f64);
    let s = (side / w.max(h)).min(1.0);
    let nw = (round_even(w * s / 32.0) * 32.0).max(32.0) as usize;
    let nh = (round_even(h * s / 32.0) * 32.0).max(32.0) as usize;
    let src = fr::images::ImageRef::new(img.width(), img.height(), img.as_raw(), fr::PixelType::U8x3)?;
    let mut dst = fr::images::Image::new(nw as u32, nh as u32, fr::PixelType::U8x3);
    fr::Resizer::new().resize(&src, &mut dst, &fr::ResizeOptions::new().resize_alg(fr::ResizeAlg::Convolution(fr::FilterType::Bilinear)))?;
    let px = dst.buffer();
    // The model wants blue, green, red; the mean and deviation are applied in that order.
    let (mean, std) = ([0.485f32, 0.456, 0.406], [0.229f32, 0.224, 0.225]);
    let n = nw * nh;
    let mut data = vec![0f32; 3 * n];
    for k in 0..n {
        for c in 0..3 {
            data[c * n + k] = (px[k * 3 + 2 - c] as f32 / 255.0 - mean[c]) / std[c];
        }
    }
    let name = det.inputs()[0].name().to_string();
    let outputs = det.run(ort::inputs![name.as_str() => Tensor::from_array(([1usize, 3, nh, nw], data))?])?;
    let (_, prob) = outputs[0].try_extract_tensor::<f32>()?;
    let mask: Vec<bool> = prob.iter().map(|&p| p > 0.3).collect();
    let mut boxes = Vec::new();
    for (x0, y0, x1, y1, count) in components(&mask, nw, nh) {
        let (bw, bh) = ((x1 - x0) as f64, (y1 - y0) as f64);
        let mut sum = 0f64;
        for y in y0..y1 {
            sum += prob[y * nw + x0..y * nw + x1].iter().map(|&p| p as f64).sum::<f64>();
        }
        if count < 20 || sum / (bw * bh) < 0.5 {
            continue;
        }
        // The map is the shrunk text region; grow each box back by the same rule.
        let d = bw * bh * 1.5 / (2.0 * (bw + bh));
        let (fx, fy) = (w / nw as f64, h / nh as f64);
        boxes.push([((x0 as f64 - d) * fx).max(0.0), ((y0 as f64 - d) * fy).max(0.0), ((x1 as f64 + d) * fx).min(w), ((y1 as f64 + d) * fy).min(h)]);
    }
    boxes.sort_by(|a, b| (round_even(a[1] / 20.0), a[0]).partial_cmp(&(round_even(b[1] / 20.0), b[0])).unwrap());
    Ok(boxes)
}

/// The text of one region.
fn read(rec: &mut Session, img: &image::RgbImage, b: &[f64; 4], chars: &[char], widths: usize, fixed: usize) -> Result<String> {
    let (x0, y0, x1, y1) = (b[0] as u32, b[1] as u32, b[2] as u32, b[3] as u32);
    let (cw, ch) = (x1 - x0, y1 - y0);
    if cw == 0 || ch == 0 {
        return Ok(String::new());
    }
    // Grey as Pillow's "L": (19595 R + 38470 G + 7471 B + 32768) >> 16.
    let mut grey = Vec::with_capacity((cw * ch) as usize);
    for y in y0..y1 {
        for x in x0..x1 {
            let p = img.get_pixel(x, y);
            grey.push(((19595 * p[0] as u32 + 38470 * p[1] as u32 + 7471 * p[2] as u32 + 0x8000) >> 16) as u8);
        }
    }
    let mut nw = round_even(cw as f64 * 64.0 / ch as f64).max(16.0) as usize;
    if fixed > 0 {
        nw = nw.min(fixed);
    }
    let src = fr::images::ImageRef::new(cw, ch, &grey, fr::PixelType::U8)?;
    let mut dst = fr::images::Image::new(nw as u32, 64, fr::PixelType::U8);
    // Catmull-Rom is the cubic that Pillow calls BICUBIC.
    fr::Resizer::new().resize(&src, &mut dst, &fr::ResizeOptions::new().resize_alg(fr::ResizeAlg::Convolution(fr::FilterType::CatmullRom)))?;
    let px = dst.buffer();
    let full = if fixed > 0 { fixed } else if widths > 1 { nw.div_ceil(widths) * widths } else { nw };
    let mut data = vec![0f32; 64 * full];
    for y in 0..64 {
        for x in 0..full {
            data[y * full + x] = (px[y * nw + x.min(nw - 1)] as f32 / 255.0 - 0.5) / 0.5;
        }
    }
    let outputs = rec.run(ort::inputs!["input" => Tensor::from_array(([1usize, 1, 64, full], data))?])?;
    let (shape, p) = outputs[0].try_extract_tensor::<f32>()?;
    let (steps, classes) = (shape[1] as usize, shape[2] as usize);
    // A step that belongs to the padding on the right is left out.
    let steps = if full > nw { (steps * nw).div_ceil(full) } else { steps };
    let (mut text, mut last) = (String::new(), 0usize);
    for t in 0..steps {
        let row = &p[t * classes..(t + 1) * classes];
        let best = row.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        if best != 0 && best != last {
            text.push(chars[best - 1]);
        }
        last = best;
    }
    Ok(text)
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 6 {
        bail!("usage: ocr <dll> <det.onnx> <rec.onnx> <chars.txt> <cpu|dml> <image> [image...] [--rec-ep cpu|dml] [--threads N] [--widths N] [--fixed N] [--side N]");
    }
    let (dll, det_path, rec_path, chars_path, provider) = (&a[0], &a[1], &a[2], &a[3], &a[4]);
    let (mut rec_ep, mut threads, mut widths, mut images) = (provider.clone(), 4usize, 1usize, Vec::new());
    let (mut fixed, mut side) = (0usize, 960.0f64);
    let mut i = 5;
    while i < a.len() {
        match a[i].as_str() {
            "--rec-ep" => { rec_ep = a[i + 1].clone(); i += 2; }
            "--threads" => { threads = a[i + 1].parse()?; i += 2; }
            "--widths" => { widths = a[i + 1].parse()?; i += 2; }
            "--fixed" => { fixed = a[i + 1].parse()?; i += 2; }
            "--side" => { side = a[i + 1].parse()?; i += 2; }
            x => { images.push(x.to_string()); i += 1; }
        }
    }
    // The table is read code point by code point: normalising it would split three letters.
    let chars: Vec<char> = std::fs::read_to_string(chars_path)?.chars().collect();
    if chars.len() != 169 {
        bail!("{} characters in {chars_path}, expected 169", chars.len());
    }
    let t = Instant::now();
    let env = ort::init_from(dll).map_err(|e| anyhow::anyhow!("load {dll}: {e}"))?.with_name("smriti-ocr").build()?;
    let mut det = open(&env, det_path, provider, threads, 0)?;
    let mut rec = open(&env, rec_path, &rec_ep, threads, fixed)?;
    println!("detector on {provider}, recogniser on {rec_ep}, load {} ms", t.elapsed().as_millis());
    for f in &images {
        let img = image::open(f)?.to_rgb8();
        let t = Instant::now();
        let boxes = detect(&mut det, &img, side)?;
        let td = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let lines = boxes.iter().map(|b| read(&mut rec, &img, b, &chars, widths, fixed)).collect::<Result<Vec<_>>>()?;
        let tr = t.elapsed().as_secs_f64() * 1e3;
        println!("{f}: {} regions, detect {td:.0} ms, read {tr:.0} ms", boxes.len());
        for (b, l) in boxes.iter().zip(&lines) {
            println!("    [{}, {}, {}, {}] {l}", b[0] as i64, b[1] as i64, b[2] as i64, b[3] as i64);
        }
    }
    Ok(())
}
