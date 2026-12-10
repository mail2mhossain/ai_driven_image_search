//! Commands for the model files and for the two searches.
use crate::commands::{Answer, text, with_index};
use crate::{AppState, Download};
use smriti_core::{AppliedFilter, DownloadProgress, EventInfo, Facets, FileKind, Filters, ImageQuery, ModelFileStatus, ModelsStatus, QueryPicture, Reordered, RunState, SearchResponse};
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
        "tr-encoder" => "Query translator (opus-mt): reads Bengali",
        "tr-decoder" => "Query translator (opus-mt): writes English",
        "tr-tokenizer" => "Query translator's word list",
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
    crate::index_commands::not_moving(state)?;
    let store = state.store.lock().unwrap();
    folder_ids.iter().map(|id| Ok(Scope { folder_id: store.folder(id).map_err(text)?.id, index_dir: store.index_dir(id) })).collect()
}

/// Search by text in the given folders, in English or Bengali.
///
/// Dates, places, cameras and kinds named in the query become filters, read by fixed rules
/// or by the API chosen for reading the query. `filters` are the ones chosen in the filter
/// bar, which win; `keep` names the kinds of filter ("date", "place", "camera", "kind") the
/// user removed, whose words then stay in the query.
#[tauri::command(async)]
pub fn search_text(app: AppHandle, state: State<AppState>, query: String, folder_ids: Vec<String>, limit: u32, filters: Filters, keep: Vec<String>) -> Answer<SearchResponse> {
    let engine = state.engine().map_err(text)?;
    if !engine.files_installed(&[Kind::SemText]) {
        return Err("The model files are not downloaded yet.".into());
    }
    let scopes = scopes(&state, &folder_ids)?;
    let kept = |field: &str| keep.iter().any(|k| k == field);
    let skip = smriti_core::query::Skip { date: kept("date"), place: kept("place"), camera: kept("camera"), kind: kept("kind") };
    let local = state.searcher.read(&scopes, &query, skip).map_err(text)?;
    let (mut parsed, note) = crate::engine_commands::router(&app).understand(&query, local.clone());
    if parsed != local {
        // An API read the query. It does not know which filters were removed or which
        // places these folders have: a filter it should not have made is dropped, and if
        // that leaves its wording of the query short of words, the typed query is searched.
        let vocabulary = state.searcher.vocabulary(&scopes).map_err(text)?;
        let known = parsed.place.as_ref().is_some_and(|p| vocabulary.places.iter().any(|v| v.value.eq_ignore_ascii_case(p)));
        let dropped = (skip.date && (parsed.after.is_some() || parsed.before.is_some())) || (parsed.place.is_some() && (skip.place || !known)) || (skip.kind && parsed.kind.is_some());
        if skip.date {
            (parsed.after, parsed.before) = (None, None);
        }
        if skip.place || !known {
            parsed.place = None;
        }
        if skip.kind {
            parsed.kind = None;
        }
        if dropped {
            parsed.visual_query = local.visual_query.clone();
        }
    }
    // What an API made of the query beyond its filters. A Bengali query stays the query,
    // with the API's English beside it; an English one is searched in the API's wording.
    let bengali = local.visual_query.chars().any(|c| ('\u{0980}'..='\u{09FF}').contains(&c));
    let (words, mut asked) = if parsed == local {
        (parsed.visual_query.clone(), smriti_search::Asked::default())
    } else {
        let asked = smriti_search::Asked { english: bengali.then(|| parsed.visual_query.clone()), rewrites: parsed.rewrites.clone(), parts: parsed.sub_queries.clone(), ..Default::default() };
        (if bengali { local.visual_query.clone() } else { parsed.visual_query.clone() }, asked)
    };
    let (filters, mut chips) = smriti_core::query::combine(&parsed, &filters);
    name_event(&state, &scopes, &filters, &mut chips);
    // The API embedding spaces chosen in Settings, where they can answer.
    let mut notes: Vec<String> = note.into_iter().collect();
    notes.extend(crate::space_commands::ask_spaces(&app, &state, &scopes, &words, &mut asked));
    let mut response = state.searcher.text_asked(&engine, &scopes, &words, limit.clamp(1, 500) as usize, &smriti_search::Tuning::default(), &filters, &asked).map_err(text)?;
    response.filters = chips;
    response.note = (!notes.is_empty()).then(|| notes.join(" "));
    response.answered_by = crate::space_commands::labels(&response.answered_by);
    Ok(response)
}

/// Put the event's title on the chip of an event filter.
fn name_event(state: &AppState, scopes: &[Scope], filters: &Filters, chips: &mut [AppliedFilter]) {
    if let (Some(key), Some(chip)) = (&filters.event, chips.iter_mut().find(|c| c.field == "event")) {
        chip.label = match state.searcher.event(scopes, key) {
            Ok(Some(e)) => e.title,
            _ => "an event that is no longer there".to_owned(),
        };
    }
}

/// The events of the given folders, newest first.
#[tauri::command(async)]
pub fn events(state: State<AppState>, folder_ids: Vec<String>) -> Answer<Vec<EventInfo>> {
    state.searcher.events(&scopes(&state, &folder_ids)?).map_err(text)
}

/// Results a vision model may look at to reorder them.
const RERANKED: usize = 20;

/// Put the top results of a text search in the order a vision model gives them after
/// looking at their thumbnails. None when no engine is chosen for this in Settings, which
/// is the default. The results are shown before this is asked for, and move afterwards.
/// The thumbnails leave the PC, so every folder they come from must be confirmed for sending.
#[tauri::command(async)]
pub fn rerank(app: AppHandle, state: State<AppState>, query: String, folder_ids: Vec<String>, asset_ids: Vec<u32>) -> Answer<Option<Reordered>> {
    let choice = state.settings().engines.rerank;
    if choice.is_local() || asset_ids.len() < 2 || folder_ids.len() != asset_ids.len() {
        return Ok(None);
    }
    let started = std::time::Instant::now();
    let mut thumbs = Vec::new();
    for (folder_id, asset_id) in folder_ids.iter().zip(&asset_ids).take(RERANKED) {
        let info = with_index(&state, folder_id, |ix| ix.asset_info(*asset_id as i64))?.ok_or("That picture is no longer in the folder.")?;
        thumbs.push(image::open(&info.thumb).map_err(|e| format!("{}: {e}", info.thumb))?.to_rgb8());
    }
    let mut confirmed = true;
    for folder_id in folder_ids.iter().take(RERANKED) {
        confirmed &= state.store.lock().unwrap().cloud_opt_in(folder_id).map_err(text)?;
    }
    let (order, note) = crate::engine_commands::router(&app).rerank(&query, &thumbs, smriti_providers::Consent::Folder { confirmed });
    Ok(Some(Reordered { order: order.into_iter().map(|i| i as u32).collect(), model: choice.model, seconds: started.elapsed().as_secs_f64(), note }))
}

/// What the given folders' pictures can be filtered by.
#[tauri::command(async)]
pub fn facets(state: State<AppState>, folder_ids: Vec<String>) -> Answer<Facets> {
    state.searcher.facets(&scopes(&state, &folder_ids)?).map_err(text)
}

/// Where in a result the thing a phrase names is: boxes as x1, y1, x2, y2 in 0..1 of the
/// picture. Asked for one result at a time, when the user opens it; answers are kept for
/// the session. With the engine on this PC the phrase must be in English.
#[tauri::command(async)]
pub fn point_at(app: AppHandle, state: State<AppState>, folder_id: String, asset_id: u32, phrase: String) -> Answer<Vec<Vec<f32>>> {
    let phrase = phrase.trim().to_owned();
    if phrase.is_empty() {
        return Ok(Vec::new());
    }
    let key = (folder_id.clone(), asset_id, phrase.clone());
    if let Some(found) = state.pointed.lock().unwrap().get(&key) {
        return Ok(found.clone());
    }
    let info = with_index(&state, &folder_id, |ix| ix.asset_info(asset_id as i64))?.ok_or("That picture is no longer in the folder.")?;
    // The small copy is enough to point with, and opens at once whatever the file's format.
    let small = image::open(&info.thumb).map_err(|e| format!("The picture's small copy could not be opened: {e}"))?.to_rgb8();
    let settings = state.settings();
    let boxes: Vec<[f32; 4]> = if settings.engines.ground.is_local() {
        if !phrase.is_ascii() {
            return Err("Pointing on this PC needs the query in English.".into());
        }
        let engine = state.engine().map_err(text)?;
        if !engine.files_installed(&[Kind::Describer]) {
            return Err("The describing model is not downloaded yet.".into());
        }
        engine.ground(smriti_inference::Priority::Search, smriti_inference::prep::florence(&small), &phrase).map_err(text)?
    } else {
        let confirmed = state.store.lock().unwrap().cloud_opt_in(&folder_id).map_err(text)?;
        let grounder = crate::engine_commands::router(&app).grounder(smriti_providers::Consent::Folder { confirmed }).map_err(|e| e.message)?.ok_or("No engine is set for pointing.")?;
        grounder.ground(&small, &phrase).map_err(|e| e.message)?.boxes
    };
    let boxes: Vec<Vec<f32>> = boxes.into_iter().map(|b| b.to_vec()).collect();
    let mut cache = state.pointed.lock().unwrap();
    if cache.len() > 2000 {
        cache.clear();
    }
    cache.insert(key, boxes.clone());
    Ok(boxes)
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
pub fn search_image(state: State<AppState>, query: ImageQuery, folder_ids: Vec<String>, limit: u32, filters: Filters) -> Answer<SearchResponse> {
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
    let (filters, mut chips) = smriti_core::query::combine(&Default::default(), &filters);
    let scopes = scopes(&state, &folder_ids)?;
    name_event(&state, &scopes, &filters, &mut chips);
    let mut response = state.searcher.image_filtered(&engine, &scopes, &img, region, query.scene_weight, limit.clamp(1, 500) as usize, &filters).map_err(text)?;
    response.filters = chips;
    Ok(response)
}
