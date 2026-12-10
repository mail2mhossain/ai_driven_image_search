//! The model manifest (`models.toml` at the repository root, read at build time) and the
//! folder the model files live in.
use anyhow::{Context, Result};
use serde::Deserialize;
use smriti_core::Profile;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Deserialize)]
pub struct ModelFile {
    /// What the app uses the file as: "detector", "inst", "sem-image", "sem-text",
    /// "sem-tokenizer", the "cap-" files of the describer and the caption encoder, "text-det"
    /// and "text-rec". Empty for files that no code loads yet.
    #[serde(default)]
    pub id: String,
    pub role: String,
    /// "standard", "light", "both", or "candidate".
    pub profile: String,
    pub repo: String,
    pub revision: String,
    pub path: String,
    /// Path under the models folder.
    pub local: String,
    pub size: u64,
    pub sha256: String,
    /// "gpu" or "cpu": where Phase 0 found the file both correct and fastest.
    #[serde(default)]
    pub runs_on: String,
    /// Used when it is in the models folder; not downloaded and not required.
    #[serde(default)]
    pub optional: bool,
}

impl ModelFile {
    pub fn url(&self) -> String {
        format!("https://huggingface.co/{}/resolve/{}/{}", self.repo, self.revision, self.path)
    }

    pub fn prefers_gpu(&self) -> bool {
        self.runs_on == "gpu"
    }
}

#[derive(Deserialize)]
struct Document {
    file: Vec<ModelFile>,
}

pub struct Manifest {
    files: Vec<ModelFile>,
}

impl Manifest {
    pub fn bundled() -> &'static Manifest {
        static MANIFEST: std::sync::OnceLock<Manifest> = std::sync::OnceLock::new();
        MANIFEST.get_or_init(|| {
            let doc: Document = toml::from_str(include_str!("../../../models.toml")).expect("models.toml is valid");
            Manifest { files: doc.file }
        })
    }

    fn of(&self, profile: Profile) -> impl Iterator<Item = &ModelFile> {
        self.files.iter().filter(move |f| !f.id.is_empty() && (f.profile == "both" || f.profile == profile.name()))
    }

    /// The files a profile needs, in download order.
    pub fn needed(&self, profile: Profile) -> Vec<&ModelFile> {
        self.of(profile).filter(|f| !f.optional).collect()
    }

    /// A file by its id, optional ones included.
    pub fn file(&self, id: &str, profile: Profile) -> Result<&ModelFile> {
        self.of(profile).find(|f| f.id == id).with_context(|| format!("the manifest has no {id} file for the {} profile", profile.name()))
    }
}

/// `SMRITI_MODELS_DIR`, or `models` in the app's data folder.
pub fn models_dir(data_dir: &Path) -> PathBuf {
    std::env::var_os("SMRITI_MODELS_DIR").map(PathBuf::from).unwrap_or_else(|| data_dir.join("models"))
}

/// A file counts as installed when it is there with the manifest's size. Its checksum was
/// compared when it was downloaded.
pub fn installed(models_dir: &Path, file: &ModelFile) -> bool {
    std::fs::metadata(models_dir.join(&file.local)).is_ok_and(|m| m.is_file() && m.len() == file.size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_profiles_have_every_file_the_app_loads() {
        for profile in [Profile::Standard, Profile::Light] {
            let m = Manifest::bundled();
            for id in ["detector", "inst", "sem-image", "sem-text", "sem-tokenizer", "cap-vision", "cap-embed", "cap-encoder", "cap-decoder", "cap-tokenizer", "cap-text", "cap-text-tokenizer", "text-det", "text-rec", "tr-encoder", "tr-decoder", "tr-tokenizer"] {
                let f = m.file(id, profile).unwrap();
                assert_eq!(f.sha256.len(), 64);
                assert!(f.url().starts_with("https://huggingface.co/"));
            }
            assert_eq!(m.needed(profile).len(), 17);
            // The cut decoder is known, and not asked for.
            assert!(m.file("cap-dec-cache", profile).unwrap().optional);
        }
        let order: Vec<&str> = Manifest::bundled().needed(Profile::Standard).iter().map(|f| f.id.as_str()).take(4).collect();
        assert_eq!(order, ["detector", "inst", "sem-image", "sem-text"]);
    }
}
