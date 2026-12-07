//! Phase 0 spike: decode a HEIC (or any) image through the Windows Imaging Component,
//! which uses the HEIF and HEVC extensions installed on the PC. No codec is shipped.
//! heic <image> <out.jpg> [iters]
use anyhow::{Context, Result};
use std::time::Instant;
use windows::Win32::Foundation::GENERIC_READ;
use windows::Win32::Graphics::Imaging::*;
use windows::Win32::System::Com::*;
use windows::core::HSTRING;

fn decode(f: &IWICImagingFactory, path: &str) -> Result<(u32, u32, Vec<u8>)> {
    unsafe {
        let dec = f.CreateDecoderFromFilename(&HSTRING::from(path), None, GENERIC_READ, WICDecodeMetadataCacheOnDemand).context("no decoder for this file (is the HEIF extension installed?)")?;
        let frame = dec.GetFrame(0)?;
        let conv = f.CreateFormatConverter()?;
        conv.Initialize(&frame, &GUID_WICPixelFormat24bppRGB, WICBitmapDitherTypeNone, None, 0.0, WICBitmapPaletteTypeCustom)?;
        let (mut w, mut h) = (0u32, 0u32);
        conv.GetSize(&mut w, &mut h)?;
        let mut buf = vec![0u8; (w * h * 3) as usize];
        conv.CopyPixels(std::ptr::null(), w * 3, &mut buf).context("pixel decode failed (is the HEVC extension installed?)")?;
        Ok((w, h, buf))
    }
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let iters: usize = a.get(2).map(|x| x.parse().unwrap()).unwrap_or(5);
    unsafe { CoInitializeEx(None, COINIT_MULTITHREADED).ok()? };
    let f: IWICImagingFactory = unsafe { CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)? };
    let t = Instant::now();
    let (w, h, px) = decode(&f, &a[0])?;
    println!("first decode {:.0} ms  {w} x {h}", t.elapsed().as_secs_f64() * 1e3);
    let mut times: Vec<f64> = (0..iters).map(|_| { let t = Instant::now(); decode(&f, &a[0]).unwrap(); t.elapsed().as_secs_f64() * 1e3 }).collect();
    times.sort_by(|x, y| x.partial_cmp(y).unwrap());
    println!("median decode {:.0} ms", times[times.len() / 2]);
    let img = image::RgbImage::from_raw(w, h, px).context("buffer size")?;
    image::imageops::thumbnail(&img, 640, 640 * h / w).save(&a[1])?;
    println!("wrote {}", a[1]);
    Ok(())
}
