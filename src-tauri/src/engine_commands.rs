//! Commands for Settings: the engine of each role, API keys, spending and the model files.
//! No command here returns a key, and none writes one anywhere but the credential store.
use crate::AppState;
use crate::commands::{Answer, text};
use smriti_core::roles::{Choice, Role};
use smriti_core::{ApiStatus, EngineOption, KeyTest, RoleOptions, RunState, SpendCheck, UsageRow};
use smriti_inference::manifest::{Manifest, installed};
use smriti_providers::{Router, registry};
use std::sync::Arc;
use tauri::{AppHandle, Manager, State};

/// The router for the settings as they are now. Paid requests are entered in the ledger.
pub fn router(app: &AppHandle) -> Router {
    let state = app.state::<AppState>();
    let settings = state.settings();
    let handle = app.clone();
    Router {
        engines: settings.engines,
        send_query_text: settings.send_query_text,
        keys: state.keys.clone(),
        transport: state.http.clone(),
        sink: Arc::new(move |engine, model, usage| {
            let _ = handle.state::<AppState>().store.lock().unwrap().record_usage(engine, model, usage);
        }),
    }
}

fn fixed(label: &str, detail: &str, model: &str) -> RoleOptions {
    let option = EngineOption { choice: Choice::local(model), label: format!("On this PC: {model}"), local: true, ready: true, note: String::new() };
    RoleOptions { role: None, label: label.into(), detail: detail.into(), options: vec![option] }
}

/// What Settings → Engines shows: every role, and for the ones with a choice, every engine
/// and model that can serve it.
#[tauri::command(async)]
pub fn engine_options(state: State<AppState>) -> Vec<RoleOptions> {
    let price = |usd: f64| if usd < 0.01 { format!("${usd:.4}") } else { format!("${usd:.2}") };
    let chosen = |role: Role, label: &str, detail: &str| {
        let mut options = Vec::new();
        for engine in registry::engines() {
            for m in engine.models.iter().filter(|m| m.roles.contains(&role)) {
                let (ready, note) = if engine.api {
                    let per = if matches!(role, Role::Describe | Role::Ground) { "1,000 pictures" } else { "1,000 searches" };
                    let cost = format!("About {} per {per}. {}", price(registry::estimate(m, role, 1000)), m.note);
                    let has_key = state.keys.exists(engine.id);
                    (has_key, if has_key { cost } else { format!("No key saved. {cost}") })
                } else {
                    (m.available, m.note.to_owned())
                };
                let label = if engine.api { format!("{}: {}", engine.name, m.label) } else { format!("On this PC: {}", m.label) };
                options.push(EngineOption { choice: Choice { engine: engine.id.into(), model: m.id.into() }, label, local: !engine.api, ready, note });
            }
        }
        RoleOptions { role: Some(role), label: label.into(), detail: detail.into(), options }
    };
    vec![
        fixed("Finding objects", "Always on this PC.", "RF-DETR"),
        fixed("Same object or place", "Always on this PC: no API offers this.", "DINOv2"),
        fixed("Matching words to pictures", "Always on this PC, so search never needs the internet.", "SigLIP 2"),
        chosen(Role::Describe, "Describing pictures", "Captions and the text inside pictures. An API is sent a small copy of each picture, once."),
        chosen(Role::Ground, "Pointing at a phrase", "The box around what a phrase names. Claude's and GPT's boxes are approximate."),
        chosen(Role::Understand, "Reading the query", "Dates, places and rewrites from what was typed. An API is sent the query text only."),
        chosen(Role::Rerank, "Checking the top results", "A second look at the first results. An API is sent their small copies with every search."),
    ]
}

#[tauri::command(async)]
pub fn api_status(state: State<AppState>) -> Vec<ApiStatus> {
    registry::engines()
        .into_iter()
        .filter(|e| e.api)
        .map(|e| ApiStatus { engine: e.id.into(), name: e.name.into(), has_key: state.keys.exists(e.id), retention: e.retention.into(), test_model: registry::test_model(e.id).map(|m| m.label.to_owned()).unwrap_or_default() })
        .collect()
}

/// Put a key in the operating system's credential store. It is not written anywhere else.
#[tauri::command(async)]
pub fn save_api_key(state: State<AppState>, engine: String, key: String) -> Answer<()> {
    state.keys.save(&engine, &key).map_err(text)
}

#[tauri::command(async)]
pub fn delete_api_key(state: State<AppState>, engine: String) -> Answer<()> {
    state.keys.delete(&engine).map_err(text)
}

/// Send the sample picture that ships with the app to the API and return its description.
#[tauri::command(async)]
pub fn test_api_key(app: AppHandle, engine: String) -> Answer<KeyTest> {
    router(&app).test(&engine).map_err(text)
}

#[tauri::command(async)]
pub fn usage_report(state: State<AppState>, days: u32) -> Answer<Vec<UsageRow>> {
    state.store.lock().unwrap().usage(days.clamp(1, 366)).map_err(text)
}

/// What `items` requests of a role would cost with the engine chosen for it, and whether
/// that is over the spending limit. Zero for an engine on this PC.
#[tauri::command(async)]
pub fn estimate_run(state: State<AppState>, role: Role, items: u32) -> SpendCheck {
    let settings = state.settings();
    let estimate = registry::model(settings.engines.of(role)).map_or(0.0, |m| registry::estimate(m, role, items));
    SpendCheck { items, estimate_usd: estimate, limit_usd: settings.spending_limit_usd, ask_first: estimate > settings.spending_limit_usd }
}

pub(crate) fn busy(state: &AppState) -> Answer<()> {
    if state.runs.lock().unwrap().values().any(|r| matches!(r.progress.lock().unwrap().state, RunState::Running | RunState::Paused)) {
        return Err("A folder is being scanned. Wait for it to finish, or cancel it.".into());
    }
    if state.download.lock().unwrap().as_ref().is_some_and(|d| d.progress.lock().unwrap().state == RunState::Running) {
        return Err("The models are being downloaded. Stop the download first.".into());
    }
    Ok(())
}

/// Read every installed model file of the profile in use and compare its checksum. A damaged
/// file is deleted, so the download offers it again. Returns the files that were damaged.
#[tauri::command(async)]
pub fn verify_models(state: State<AppState>) -> Answer<Vec<String>> {
    busy(&state)?;
    let dir = state.models_dir();
    let mut damaged = Vec::new();
    for file in Manifest::bundled().needed(state.profile()).into_iter().filter(|f| installed(&dir, f)) {
        if !smriti_inference::download::intact(file, &dir).map_err(text)? {
            state.reset_engine();
            std::fs::remove_file(dir.join(&file.local)).map_err(|e| format!("{} is damaged and could not be deleted: {e}", file.local))?;
            damaged.push(crate::search_commands::file_label(&file.id).to_owned());
        }
    }
    Ok(damaged)
}

/// Delete the model files of the profile in use. Indexes are kept; search works again once
/// the files are downloaded again.
#[tauri::command(async)]
pub fn delete_models(state: State<AppState>) -> Answer<()> {
    busy(&state)?;
    state.reset_engine();
    let dir = state.models_dir();
    for file in Manifest::bundled().needed(state.profile()) {
        for path in [dir.join(&file.local), dir.join(format!("{}.part", file.local))] {
            if path.is_file() {
                std::fs::remove_file(&path).map_err(|e| format!("{} could not be deleted ({e}). If a model is in use, close the app, open it again and delete before searching.", file.local))?;
            }
        }
    }
    Ok(())
}
