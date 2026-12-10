//! Windows: Windows Imaging Component for HEIC, DXGI for the graphics cards.
use super::{CodecError, Pixels};
use anyhow::{Context, Result};
use smriti_core::GraphicsCard;
use std::path::{Path, PathBuf};
use windows::Win32::Foundation::GENERIC_READ;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1};
use windows::Win32::Graphics::Imaging::*;
use windows::Win32::System::Com::*;
use windows::core::HSTRING;

pub const HEIC_HINT: &str = "Install \"HEIF Image Extensions\" and \"HEVC Video Extensions\" from the Microsoft Store, then scan the folder again.";
pub const RUNTIME_LIBRARY: &str = "onnxruntime.dll";
pub const GPU_PROVIDER_NAME: &str = "DirectML";
pub const CASE_INSENSITIVE: bool = true;
/// WINCODEC_ERR_COMPONENTNOTFOUND: no codec is installed for this file type.
const COMPONENT_NOT_FOUND: windows::core::HRESULT = windows::core::HRESULT(0x88982F50u32 as i32);

pub fn data_dir() -> Result<PathBuf> {
    let base = std::env::var_os("LOCALAPPDATA").context("LOCALAPPDATA is not set")?;
    Ok(PathBuf::from(base).join(super::APP_ID))
}

thread_local! {
    /// One factory per thread: COM objects made on a thread stay on it.
    static FACTORY: Option<IWICImagingFactory> = unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER).ok()
    };
}

pub fn decode_with_system_codec(path: &Path) -> std::result::Result<Pixels, CodecError> {
    FACTORY.with(|f| {
        let f = f.as_ref().ok_or_else(|| CodecError::Failed("Windows Imaging Component is unavailable".into()))?;
        // WIC takes the long-path form for paths past 260 characters.
        let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        let text = abs.to_string_lossy();
        let name = if text.len() >= 248 && !text.starts_with(r"\\") { format!(r"\\?\{text}") } else { text.into_owned() };
        unsafe {
            let dec = f
                .CreateDecoderFromFilename(&HSTRING::from(name), None, GENERIC_READ, WICDecodeMetadataCacheOnDemand)
                .map_err(|e| if e.code() == COMPONENT_NOT_FOUND { CodecError::Missing(e.message()) } else { CodecError::Failed(e.message()) })?;
            let fail = |e: windows::core::Error| CodecError::Failed(e.message());
            let frame = dec.GetFrame(0).map_err(fail)?;
            let conv = f.CreateFormatConverter().map_err(fail)?;
            conv.Initialize(&frame, &GUID_WICPixelFormat24bppRGB, WICBitmapDitherTypeNone, None, 0.0, WICBitmapPaletteTypeCustom).map_err(fail)?;
            let (mut width, mut height) = (0u32, 0u32);
            conv.GetSize(&mut width, &mut height).map_err(fail)?;
            let mut rgb = vec![0u8; width as usize * height as usize * 3];
            // The HEIF container opens without the HEVC extension; the pixels do not.
            conv.CopyPixels(std::ptr::null(), width * 3, &mut rgb).map_err(|e| CodecError::Missing(e.message()))?;
            Ok(Pixels { width, height, rgb })
        }
    })
}

fn wide(text: &std::ffi::OsStr) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    text.encode_wide().chain(Some(0)).collect()
}

pub fn drive_kind(path: &Path) -> super::DriveKind {
    use super::DriveKind;
    use std::path::{Component, Prefix};
    use windows::Win32::Storage::FileSystem::GetDriveTypeW;
    let Some(Component::Prefix(prefix)) = path.components().next() else { return DriveKind::Unknown };
    let letter = match prefix.kind() {
        Prefix::UNC(..) | Prefix::VerbatimUNC(..) => return DriveKind::Network,
        Prefix::Disk(letter) | Prefix::VerbatimDisk(letter) => letter,
        _ => return DriveKind::Unknown,
    };
    let root = wide(std::ffi::OsStr::new(&format!("{}:\\", letter as char)));
    // 2: removable, 3: fixed, 4: remote.
    match unsafe { GetDriveTypeW(windows::core::PCWSTR(root.as_ptr())) } {
        2 => DriveKind::Removable,
        3 => DriveKind::Fixed,
        4 => DriveKind::Network,
        _ => DriveKind::Unknown,
    }
}

pub fn free_bytes(dir: &Path) -> Option<u64> {
    use windows::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let (name, mut free) = (wide(dir.as_os_str()), 0u64);
    unsafe { GetDiskFreeSpaceExW(windows::core::PCWSTR(name.as_ptr()), Some(&mut free), None, None) }.ok().map(|()| free)
}

pub fn memory_mb() -> u32 {
    use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX { dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    match unsafe { GlobalMemoryStatusEx(&mut status) } {
        Ok(()) => (status.ullTotalPhys / (1024 * 1024)) as u32,
        Err(_) => 0,
    }
}

pub fn graphics_cards() -> Vec<GraphicsCard> {
    let mut cards = Vec::new();
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else { return cards };
        let mut i = 0;
        while let Ok(adapter) = factory.EnumAdapters1(i) {
            i += 1;
            let Ok(d) = adapter.GetDesc1() else { continue };
            if d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                continue;
            }
            let end = d.Description.iter().position(|&c| c == 0).unwrap_or(d.Description.len());
            let name = String::from_utf16_lossy(&d.Description[..end]);
            if !cards.iter().any(|c: &GraphicsCard| c.name == name) {
                cards.push(GraphicsCard { name, dedicated_mb: (d.DedicatedVideoMemory / (1024 * 1024)) as u32 });
            }
        }
    }
    cards.sort_by_key(|c| std::cmp::Reverse(c.dedicated_mb));
    cards
}
