//! Fetching a model file: resumable, and checked against the manifest's SHA-256 before it
//! takes its place.
use crate::manifest::ModelFile;
use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Where the files come from. `SMRITI_MODELS_URL` replaces the host, for a mirror or a test.
fn address(file: &ModelFile) -> String {
    match std::env::var("SMRITI_MODELS_URL") {
        Ok(base) => format!("{}/{}/resolve/{}/{}", base.trim_end_matches('/'), file.repo, file.revision, file.path),
        Err(_) => file.url(),
    }
}

/// Whether the installed file's contents match the manifest's SHA-256.
pub fn intact(file: &ModelFile, models_dir: &Path) -> Result<bool> {
    let mut input = std::fs::File::open(models_dir.join(&file.local)).with_context(|| format!("open {}", file.local))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let n = input.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    let digest: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
    Ok(digest == file.sha256)
}

/// Download `file` into `models_dir`. A partly downloaded file is continued. `on_bytes` is
/// told how many bytes of this file are on disk; setting `cancel` stops the download and
/// keeps what has arrived.
pub fn download(file: &ModelFile, models_dir: &Path, cancel: &AtomicBool, on_bytes: &mut dyn FnMut(u64)) -> Result<()> {
    let target = models_dir.join(&file.local);
    let part = models_dir.join(format!("{}.part", file.local));
    std::fs::create_dir_all(target.parent().context("a model path has a folder")?)?;
    let mut have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    if have > file.size {
        std::fs::remove_file(&part)?;
        have = 0;
    }

    let mut hasher = Sha256::new();
    if have > 0 {
        let mut existing = std::fs::File::open(&part)?;
        let mut buffer = vec![0u8; 1 << 20];
        loop {
            let n = existing.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            hasher.update(&buffer[..n]);
        }
    }
    on_bytes(have);

    if have < file.size {
        let agent: ureq::Agent = ureq::Agent::config_builder().timeout_connect(Some(Duration::from_secs(30))).timeout_recv_response(Some(Duration::from_secs(60))).build().into();
        let url = address(file);
        let mut request = agent.get(&url);
        if have > 0 {
            request = request.header("Range", format!("bytes={have}-"));
        }
        let mut response = request.call().map_err(|e| anyhow::anyhow!("download {}: {e}", file.local))?;
        let mut out = if have > 0 && response.status().as_u16() == 206 {
            std::fs::OpenOptions::new().append(true).open(&part)?
        } else {
            // The server sent the whole file again: start over.
            have = 0;
            hasher = Sha256::new();
            std::fs::File::create(&part)?
        };
        let mut reader = response.body_mut().as_reader();
        let mut buffer = vec![0u8; 1 << 16];
        loop {
            if cancel.load(Ordering::Relaxed) {
                out.flush()?;
                bail!("the download was stopped");
            }
            let n = reader.read(&mut buffer).map_err(|e| anyhow::anyhow!("download {}: {e}", file.local))?;
            if n == 0 {
                break;
            }
            out.write_all(&buffer[..n])?;
            hasher.update(&buffer[..n]);
            have += n as u64;
            on_bytes(have);
        }
        out.flush()?;
    }

    if have != file.size {
        bail!("{} stopped at {have} of {} bytes; start the download again to continue", file.local, file.size);
    }
    let digest: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
    if digest != file.sha256 {
        std::fs::remove_file(&part)?;
        bail!("{} arrived damaged (its checksum does not match) and was deleted; start the download again", file.local);
    }
    std::fs::rename(&part, &target)?;
    Ok(())
}
