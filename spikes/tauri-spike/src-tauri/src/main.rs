//! Phase 0 spike: a Tauri 2 window calls a Rust command and shows local images
//! through the asset protocol. The page reports what loaded; Rust prints it and exits.

#[tauri::command]
fn sample_images() -> Vec<String> {
    let dir = std::path::Path::new("D:/MHossain/ai_driven_image_search/spikes/data");
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .map(|r| r.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "jpg")).map(|p| p.to_string_lossy().replace(char::from(92u8), "/")).collect())
        .unwrap_or_default();
    v.sort();
    // One path outside the allowed scope: it must be refused.
    v.push("C:/Windows/Web/Wallpaper/Windows/img0.jpg".into());
    v
}

#[tauri::command]
fn report(app: tauri::AppHandle, lines: Vec<String>) {
    for l in lines {
        println!("REPORT {l}");
    }
    app.exit(0);
}

fn main() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![sample_images, report])
        .run(tauri::generate_context!())
        .expect("tauri failed to start");
}
