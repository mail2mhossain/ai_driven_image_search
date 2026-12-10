fn main() {
    // The icon is built into the program. Without this line a new icon file alone does not
    // rebuild it, and the window keeps showing the old one.
    println!("cargo:rerun-if-changed=icons/icon.ico");
    tauri_build::build()
}
