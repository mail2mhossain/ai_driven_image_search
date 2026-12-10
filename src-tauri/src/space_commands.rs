//! Embedding spaces from an API: what a folder has, building one in the background,
//! deleting one, and asking one for the vector of a query.
use crate::commands::{Answer, is_running, text, with_index};
use crate::{AppState, Run};
use smriti_core::{Progress, RunState, SpaceKind, SpaceStatus, Stage};
use smriti_pipeline::Control;
use smriti_pipeline::spaces::{SpaceEncoder, SpaceJob, build_space as build};
use smriti_providers::spaces::{self, SPACES, SpaceInfo};
use smriti_providers::{Consent, Policy, registry};
use smriti_search::{Asked, Scope};
use smriti_store::IndexDb;
use std::sync::{Arc, Mutex};
use tauri::ipc::Channel;
use tauri::{AppHandle, State};

fn api_name(engine: &str) -> String {
    registry::engine(engine).map_or(engine, |e| e.name).to_owned()
}

/// Every API embedding space this version can build, with how far each is built in the
/// folder, and any space the folder has that this version does not know.
#[tauri::command(async)]
pub fn spaces(state: State<AppState>, id: String) -> Answer<Vec<SpaceStatus>> {
    let keys = state.keys.clone();
    with_index(&state, &id, |ix| {
        let rows = ix.api_spaces()?;
        let mut all = Vec::new();
        for info in SPACES {
            let row = rows.iter().find(|r| r.name == info.id);
            let total = ix.space_total(info.kind)? as u32;
            let waiting = if row.is_some() { ix.space_waiting(info.id, info.kind)?.len() as u32 } else { total };
            let stale = row.filter(|r| r.model != info.model || r.dim != info.dim).map(|r| format!("This space was made with {} ({} numbers a vector). This version uses {} ({}) for it, so it is not searched. Delete it, then build it again.", r.model, r.dim, info.model, info.dim));
            all.push(SpaceStatus {
                id: info.id.to_owned(),
                label: info.label.to_owned(),
                api: api_name(info.engine),
                model: info.model.to_owned(),
                kind: Some(info.kind),
                dim: info.dim as u32,
                exists: row.is_some(),
                done: total.saturating_sub(waiting),
                total,
                stale,
                estimate_usd: spaces::estimate(info, waiting),
                key_saved: keys.exists(info.engine),
            });
        }
        // Made by a version that knew a model this one does not: it can only be deleted.
        for row in rows.iter().filter(|r| spaces::space(&r.name).is_none()) {
            all.push(SpaceStatus {
                id: row.name.clone(),
                label: row.name.clone(),
                api: String::new(),
                model: row.model.clone(),
                kind: SpaceKind::parse(&row.kind),
                dim: row.dim as u32,
                exists: true,
                done: row.count as u32,
                total: row.count as u32,
                stale: Some("This version of the app has no such space: its model was retired or replaced. It is not searched and can only be deleted.".into()),
                estimate_usd: 0.0,
                key_saved: false,
            });
        }
        Ok(all)
    })
}

/// Build an API embedding space in a folder, or go on building it, in the background.
/// Every thumbnail (or caption) without a vector is sent once. Progress arrives on the
/// channel; the last message has the state done, cancelled or failed.
/// `over_limit`: the user saw that this costs more than the spending limit and agreed.
#[tauri::command(async)]
pub fn build_space(app: AppHandle, state: State<AppState>, id: String, space: String, over_limit: bool, on_progress: Channel<Progress>) -> Answer<()> {
    crate::index_commands::not_moving(&state)?;
    if is_running(&state, &id) {
        return Err("This folder is being scanned or a space is being built in it. Wait for that to finish, or stop it.".into());
    }
    let info: &'static SpaceInfo = spaces::space(&space).ok_or("This version of the app has no such embedding space.")?;
    let (confirmed, index_dir, limit) = {
        let store = state.store.lock().unwrap();
        store.folder(&id).map_err(text)?;
        (store.cloud_opt_in(&id).map_err(text)?, store.index_dir(&id), store.settings().spending_limit_usd)
    };
    if !confirmed {
        return Err("Sending this folder's pictures to an API has not been confirmed.".into());
    }
    if !state.keys.exists(info.engine) {
        return Err(format!("No key is saved for {}. Save one in Settings, API keys.", api_name(info.engine)));
    }
    let waiting = with_index(&state, &id, |ix| if ix.space(info.id)?.is_some() { Ok(ix.space_waiting(info.id, info.kind)?.len()) } else { ix.space_total(info.kind) })? as u32;
    let estimate = spaces::estimate(info, waiting);
    if estimate > limit && !over_limit {
        return Err(format!("Building this space costs about ${estimate:.2}, more than the spending limit of ${limit:.2} set in Settings."));
    }
    let control = Arc::new(Control::default());
    let mut first = Progress::new(&id);
    first.state = RunState::Running;
    first.stage = Stage::Space;
    let progress = Arc::new(Mutex::new(first));
    state.runs.lock().unwrap().insert(id.clone(), Run { control: control.clone(), progress: progress.clone() });

    std::thread::spawn(move || {
        let mut report = |p: &Progress| {
            *progress.lock().unwrap() = p.clone();
            let _ = on_progress.send(p.clone());
        };
        let outcome = crate::engine_commands::router(&app).space(info.id, Consent::Folder { confirmed }, Policy::INDEXING).map_err(anyhow::Error::from).and_then(|api| {
            let encoder = match info.kind {
                SpaceKind::Pictures => SpaceEncoder::Pictures(&api),
                SpaceKind::Captions => SpaceEncoder::Captions(&api),
            };
            build(&id, &index_dir, &SpaceJob { name: info.id, model: info.model, encoder }, &control, &mut report)
        });
        match &outcome {
            Ok(_) => crate::log::write(format!("building the space {} in folder {id} ended", info.id)),
            Err(e) => crate::log::write(format!("building the space {} in folder {id} failed: {e:#}", info.id)),
        }
        if let Err(e) = outcome {
            let mut p = Progress::new(&id);
            p.stage = Stage::Space;
            p.state = RunState::Failed;
            p.message = Some(text(e));
            report(&p);
        }
    });
    Ok(())
}

/// Delete an API embedding space from a folder: its vectors and the file search reads.
/// The folder's own index is not touched. Nothing is deleted at the provider, which got
/// the pictures when the space was built.
#[tauri::command(async)]
pub fn delete_space(state: State<AppState>, id: String, space: String) -> Answer<()> {
    crate::index_commands::not_moving(&state)?;
    if is_running(&state, &id) {
        return Err("This folder is being scanned or a space is being built in it. Stop that first.".into());
    }
    let dir = {
        let store = state.store.lock().unwrap();
        store.folder(&id).map_err(text)?;
        store.index_dir(&id)
    };
    // Search lets go of the space's file, which cannot be deleted while it is mapped.
    state.searcher.forget(&id);
    let _lock = smriti_store::WriterLock::acquire(&dir).map_err(text)?;
    IndexDb::open(&dir).and_then(|mut ix| ix.delete_space(&space)).map_err(text)?;
    if let Ok(files) = std::fs::read_dir(dir.join("cache")) {
        let prefix = format!("{space}.");
        for file in files.flatten().filter(|f| f.file_name().to_str().is_some_and(|n| n.starts_with(&prefix) && n.ends_with(".vec"))) {
            let _ = std::fs::remove_file(file.path());
        }
    }
    Ok(())
}

/// The query as a vector of each API embedding space chosen in Settings, put into `asked`.
/// A space that cannot answer (not built in every folder, not complete, made with another
/// model, no key, no network, query text not to be sent) is left out, and the models on
/// this PC answer in its place: the returned notes say so.
pub fn ask_spaces(app: &AppHandle, state: &AppState, scopes: &[Scope], words: &str, asked: &mut Asked) -> Vec<String> {
    let settings = state.settings();
    let mut notes = Vec::new();
    if words.trim().is_empty() {
        return notes;
    }
    for (chosen, kind) in [(&settings.spaces.pictures, SpaceKind::Pictures), (&settings.spaces.captions, SpaceKind::Captions)] {
        let Some(id) = chosen else { continue };
        let local = if kind == SpaceKind::Pictures { "the picture model on this PC" } else { "the caption model on this PC" };
        let Some(info) = spaces::space(id).filter(|i| i.kind == kind) else {
            notes.push(format!("The embedding space \"{id}\" chosen in Settings is not one this version has, so {local} answered."));
            continue;
        };
        if !settings.send_query_text {
            notes.push(format!("Query text is not sent to an API (Settings), so {local} answered in place of {}.", info.label));
            continue;
        }
        match state.searcher.space_problem(scopes, info.id, info.model, info.dim, kind) {
            Ok(None) => {}
            Ok(Some(problem)) => {
                notes.push(format!("{} {problem}, so {local} answered.", info.label));
                continue;
            }
            Err(e) => {
                notes.push(format!("{} could not be checked ({}), so {local} answered.", info.label, text(e)));
                continue;
            }
        }
        // One short try: a search does not wait for a slow API.
        let vector = crate::engine_commands::router(app).space(info.id, Consent::Sample, Policy::SEARCH).and_then(|api| match kind {
            SpaceKind::Pictures => smriti_core::roles::JointEncoder::embed_text(&api, &[words]).map(|mut v| v.pop().unwrap_or_default()),
            SpaceKind::Captions => smriti_core::roles::TextEncoder::embed_query(&api, words),
        });
        match vector {
            Ok(v) if kind == SpaceKind::Pictures => asked.pictures = Some((info.id.to_owned(), v)),
            Ok(v) => asked.captions = Some((info.id.to_owned(), v)),
            Err(e) => notes.push(format!("{} So {local} answered in place of {}.", e.message, info.label)),
        }
    }
    notes
}

/// The names shown for the spaces that answered a search.
pub fn labels(ids: &[String]) -> Vec<String> {
    ids.iter().map(|id| spaces::space(id).map_or(id.clone(), |i| i.label.to_owned())).collect()
}
