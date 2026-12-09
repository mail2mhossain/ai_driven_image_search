//! Commands for the model files and for the two searches.
use crate::commands::{Answer, text, with_index};
use crate::{AppState, Download};
use smriti_core::{DownloadProgress, FileKind, ImageQuery, ModelFileStatus, ModelsStatus, QueryPicture, RunState, SearchResponse};
use smriti_inference::Kind;
use smriti_inference::manifest::{Manifest, installed};
use smriti_search::Scope;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tauri::ipc::Channel;
use tauri::{AppHandle, Manager, State};

pub(crate) fn file_label(id: &str) -> &'static str {
    match id {
        "detector" => "Object detector (RF-DETR)",
        "inst" => "Same-object encoder (DINOv2)",
        "sem-image" => "Picture encoder (SigLIP 2)",
        "sem-text" => "Query encoder (SigLIP 2)",
        "sem-tokenizer" => "Query encoder's word list",
        "cap-vision" => "Describer (Florence-2): sees the picture",
        "cap-embed" => "Describer (Florence-2): word table",
        "cap-encoder" => "Describer (Florence-2): joins picture and question",
        "cap-decoder" => "Describer (Florence-2): writes the words",
        "cap-tokenizer" => "Describer's word list",
        "cap-text" => "Caption encoder (BGE-M3)",
        "cap-text-tokenizer" => "Caption encoder's word list",
        "text-det" => "Text finder (PP-OCRv5)",
        "text-rec" => "Text reader (EasyOCR Bengali)",
        _ => "Model file",
    }
}

/// Which model files are installed, what is still to download, and how each model runs.
#[tauri::command(async)]
pub fn models_status(state: State<AppState>) -> Answer<ModelsStatus> {
    let (profile, dir) = (state.profile(), state.models_dir());
    let needed = Manifest::bundled().needed(profile);
    let files: Vec<ModelFileStatus> = needed.iter().map(|f| ModelFileStatus { label: file_label(&f.id).to_owned(), bytes: f.size as f64, installed: installed(&dir, f) }).collect();
    let has = |ids: &[&str]| needed.iter().filter(|f| ids.contains(&f.id.as_str())).all(|f| installed(&dir, f));
    Ok(ModelsStatus {
        profile,
        proposed: state.proposed_profile(),
        missing_bytes: files.iter().filter(|f| !f.installed).map(|f| f.bytes).sum(),
        files,
        text_ready: has(&["sem-image", "sem-text", "sem-tokenizer"]),
        image_ready: has(&["sem-image", "inst", "detector"]),
        models: state.engine().map(|e| e.status()).unwrap_or_default(),
        download: state.download.lock().unwrap().as_ref().map(|d| d.progress.lock().unwrap().clone()),
    })
}

/// Fetch the model files of the profile in use that are not installed yet, the ones search
/// by text needs first. A stopped download continues where it was.
#[tauri::command(async)]
pub fn download_models(app: AppHandle, state: State<AppState>, on_progress: Channel<DownloadProgress>) -> Answer<()> {
    let mut slot = state.download.lock().unwrap();
    if slot.as_ref().is_some_and(|d| d.progress.lock().unwrap().state == RunState::Running) {
        return Err("The models are already being downloaded.".into());
    }
    let (profile, dir) = (state.profile(), state.models_dir());
    // Text search first: the picture encoder, the query encoder and its word list.
    let mut files: Vec<_> = Manifest::bundled().needed(profile).into_iter().cloned().collect();
    files.sort_by_key(|f| !f.id.starts_with("sem"));
    let total: u64 = files.iter().map(|f| f.size).sum();
    let run = Arc::new(Download { cancel: AtomicBool::new(false), progress: Mutex::new(DownloadProgress { state: RunState::Running, file: String::new(), done_bytes: 0.0, total_bytes: total as f64, message: None }) });
    *slot = Some(run.clone());
    drop(slot);

    std::thread::spawn(move || {
        let report = |state: RunState, file: &str, done: u64, message: Option<String>| {
            let p = DownloadProgress { state, file: file.to_owned(), done_bytes: done as f64, total_bytes: total as f64, message };
            *run.progress.lock().unwrap() = p.clone();
            let _ = on_progress.send(p);
        };
        let mut done: u64 = files.iter().filter(|f| installed(&dir, f)).map(|f| f.size).sum();
        for file in files.iter().filter(|f| !installed(&dir, f)) {
            let label = file_label(&file.id);
            let mut last = std::time::Instant::now();
            let result = smriti_inference::download::download(file, &dir, &run.cancel, &mut |have| {
                if last.elapsed().as_millis() >= 200 {
                    report(RunState::Running, label, done + have, None);
                    last = std::time::Instant::now();
                }
            });
            match result {
                Ok(()) => done += file.size,
                Err(e) => {
                    let cancelled = run.cancel.load(Ordering::Relaxed);
                    let have = std::fs::metadata(dir.join(format!("{}.part", file.local))).map(|m| m.len()).unwrap_or(0);
                    report(if cancelled { RunState::Cancelled } else { RunState::Failed }, label, done + have, (!cancelled).then(|| text(e)));
                    return;
                }
            }
        }
        // Models that could not load for want of a file get another chance.
        app.state::<AppState>().reset_engine();
        report(RunState::Done, "", done, None);
    });
    Ok(())
}

#[tauri::command]
pub fn cancel_download(state: State<AppState>) {
    if let Some(d) = state.download.lock().unwrap().as_ref() {
        d.cancel.store(true, Ordering::Relaxed);
    }
}

fn scopes(state: &AppState, folder_ids: &[String]) -> Answer<Vec<Scope>> {
    let store = state.store.lock().unwrap();
    folder_ids.iter().map(|id| Ok(Scope { folder_id: store.folder(id).map_err(text)?.id, index_dir: store.index_dir(id) })).collect()
}

/// Search by text in the given folders, in English or Bengali.
#[tauri::command(async)]
pub fn search_text(state: State<AppState>, query: String, folder_ids: Vec<String>, limit: u32) -> Answer<SearchResponse> {
    let engine = state.engine().map_err(text)?;
    if !engine.files_installed(&[Kind::SemText]) {
        return Err("The model files are not downloaded yet.".into());
    }
    state.searcher.text(&engine, &scopes(&state, &folder_ids)?, &query, limit.clamp(1, 500) as usize).map_err(text)
}

/// The file a query names: a picture anywhere on the PC, or an indexed one.
fn query_file(state: &AppState, query: &ImageQuery) -> Answer<PathBuf> {
    match (&query.path, &query.folder_id, query.asset_id) {
        (Some(path), _, _) => Ok(PathBuf::from(path)),
        (None, Some(folder_id), Some(asset_id)) => {
            let folder = state.store.lock().unwrap().folder(folder_id).map_err(text)?;
            let info = with_index(state, folder_id, |ix| ix.asset_info(asset_id as i64))?.ok_or("That picture is no longer in the folder.")?;
            Ok(Path::new(&folder.path).join(info.rel_path))
        }
        _ => Err("No query picture was given.".into()),
    }
}

/// Decode the query picture, upright. The last one is kept, so that searching again with
/// another slider position or region does not read the file again.
fn query_pixels(state: &AppState, query: &ImageQuery) -> Answer<(PathBuf, Arc<image::RgbImage>)> {
    let path = query_file(state, query)?;
    let key = path.to_string_lossy().into_owned();
    if let Some((k, img)) = state.query_picture.lock().unwrap().as_ref()
        && *k == key
    {
        return Ok((path, img.clone()));
    }
    let kind = FileKind::of(path.extension().and_then(|e| e.to_str()).unwrap_or(""));
    if !kind.is_image() {
        return Err("That file is not a JPEG, PNG, BMP, WebP or HEIC picture.".into());
    }
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let img = Arc::new(smriti_pipeline::decode::upright(&bytes, &path, kind).map_err(|e| match e {
        smriti_pipeline::decode::DecodeError::CodecMissing => format!("This PC cannot open HEIC pictures yet. {}", smriti_platform::heic_codec_hint()),
        smriti_pipeline::decode::DecodeError::Failed(m) => format!("The picture could not be opened: {m}"),
    })?);
    *state.query_picture.lock().unwrap() = Some((key, img.clone()));
    Ok((path, img))
}

/// Open a query picture: a small copy for the window to show, and the objects found in it.
#[tauri::command(async)]
pub fn open_query_picture(state: State<AppState>, query: ImageQuery) -> Answer<QueryPicture> {
    let (path, img) = query_pixels(&state, &query)?;
    let cache = state.data_dir.join("cache");
    // One preview at a time; a new name each time, so the window does not show the old one.
    for old in std::fs::read_dir(&cache).into_iter().flatten().flatten().filter(|e| e.file_name().to_string_lossy().starts_with("query-")) {
        let _ = std::fs::remove_file(old.path());
    }
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
    let preview = cache.join(format!("query-{stamp}.jpg"));
    let scale = (768.0 / img.width().max(img.height()) as f64).min(1.0);
    let small = image::imageops::resize(&*img, ((img.width() as f64 * scale) as u32).max(1), ((img.height() as f64 * scale) as u32).max(1), image::imageops::FilterType::Triangle);
    small.save_with_format(&preview, image::ImageFormat::Jpeg).map_err(text)?;
    let engine = state.engine().map_err(text)?;
    let objects = if engine.files_installed(&[Kind::Detector]) { smriti_search::objects_in(&engine, &img).map_err(text)? } else { Vec::new() };
    Ok(QueryPicture { name: path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(), preview: preview.to_string_lossy().into_owned(), width: img.width(), height: img.height(), objects })
}

/// Search by image in the given folders.
#[tauri::command(async)]
pub fn search_image(state: State<AppState>, query: ImageQuery, folder_ids: Vec<String>, limit: u32) -> Answer<SearchResponse> {
    let engine = state.engine().map_err(text)?;
    if !engine.files_installed(&[Kind::SemImage]) {
        return Err("The model files are not downloaded yet.".into());
    }
    let (_, img) = query_pixels(&state, &query)?;
    let region = match query.region.as_deref() {
        Some([a, b, c, d]) => Some([*a, *b, *c, *d]),
        Some(_) => return Err("A region is four numbers.".into()),
        None => None,
    };
    state.searcher.image(&engine, &scopes(&state, &folder_ids)?, &img, region, query.scene_weight, limit.clamp(1, 500) as usize).map_err(text)
}
