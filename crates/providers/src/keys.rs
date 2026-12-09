//! API keys. They live in the operating system's credential store and nowhere else: not in
//! the settings file, not in a log, and no function here hands one to the window.
use smriti_core::roles::{EngineError, ErrorKind, EngineResult};
use std::collections::HashMap;
use std::sync::Mutex;

pub trait KeyStore: Send + Sync {
    fn save(&self, engine: &str, key: &str) -> EngineResult<()>;
    fn delete(&self, engine: &str) -> EngineResult<()>;
    fn exists(&self, engine: &str) -> bool;
    /// For the client that sends the request. Never pass the result to the window.
    fn read(&self, engine: &str) -> EngineResult<String>;
}

fn no_key(engine: &str) -> EngineError {
    let name = crate::registry::engine(engine).map_or(engine, |e| e.name);
    EngineError::new(ErrorKind::NoKey, format!("No {name} key is saved. Add one in Settings, under API keys."))
}

fn api_only(engine: &str) -> EngineResult<()> {
    match crate::registry::engine(engine) {
        Some(e) if e.api => Ok(()),
        _ => Err(EngineError::new(ErrorKind::NotAvailable, format!("{engine} is not an API this app knows."))),
    }
}

/// Windows Credential Manager, or the Keychain on macOS.
pub struct CredentialStore {
    service: String,
}

impl CredentialStore {
    pub fn new() -> CredentialStore {
        CredentialStore { service: "Smriti".into() }
    }

    /// A store under another name, so a test never touches a real key.
    pub fn named(service: &str) -> CredentialStore {
        CredentialStore { service: service.into() }
    }

    fn entry(&self, engine: &str) -> EngineResult<keyring::Entry> {
        api_only(engine)?;
        keyring::Entry::new(&self.service, &format!("{engine}-api-key")).map_err(|e| EngineError::new(ErrorKind::NotAvailable, format!("The credential store cannot be used: {e}")))
    }
}

impl Default for CredentialStore {
    fn default() -> CredentialStore {
        CredentialStore::new()
    }
}

impl KeyStore for CredentialStore {
    fn save(&self, engine: &str, key: &str) -> EngineResult<()> {
        let key = key.trim();
        if key.is_empty() {
            return Err(EngineError::new(ErrorKind::Rejected, "The key is empty."));
        }
        self.entry(engine)?.set_password(key).map_err(|e| EngineError::new(ErrorKind::NotAvailable, format!("The key could not be saved: {e}")))
    }

    fn delete(&self, engine: &str) -> EngineResult<()> {
        match self.entry(engine)?.delete_credential() {
            Ok(()) | Err(keyring::Error::NoEntry) => Ok(()),
            Err(e) => Err(EngineError::new(ErrorKind::NotAvailable, format!("The key could not be deleted: {e}"))),
        }
    }

    fn exists(&self, engine: &str) -> bool {
        self.entry(engine).is_ok_and(|e| e.get_password().is_ok())
    }

    fn read(&self, engine: &str) -> EngineResult<String> {
        self.entry(engine)?.get_password().map_err(|_| no_key(engine))
    }
}

/// Keys held in memory, for tests.
#[derive(Default)]
pub struct MemoryKeys(Mutex<HashMap<String, String>>);

impl KeyStore for MemoryKeys {
    fn save(&self, engine: &str, key: &str) -> EngineResult<()> {
        api_only(engine)?;
        self.0.lock().unwrap().insert(engine.to_owned(), key.trim().to_owned());
        Ok(())
    }

    fn delete(&self, engine: &str) -> EngineResult<()> {
        self.0.lock().unwrap().remove(engine);
        Ok(())
    }

    fn exists(&self, engine: &str) -> bool {
        self.0.lock().unwrap().contains_key(engine)
    }

    fn read(&self, engine: &str) -> EngineResult<String> {
        self.0.lock().unwrap().get(engine).cloned().ok_or_else(|| no_key(engine))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes one made-up entry under a test name to the real credential store and removes it.
    #[test]
    fn credential_store_round_trip() {
        let store = CredentialStore::named("Smriti-selftest");
        store.delete("gemini").unwrap();
        assert!(!store.exists("gemini"));
        assert_eq!(store.read("gemini").unwrap_err().kind, ErrorKind::NoKey);
        store.save("gemini", "  not-a-real-key  ").unwrap();
        assert!(store.exists("gemini"));
        assert_eq!(store.read("gemini").unwrap(), "not-a-real-key");
        assert!(!store.exists("openai"));
        store.delete("gemini").unwrap();
        assert!(!store.exists("gemini"));
        store.delete("gemini").unwrap();
        assert_eq!(store.save("local", "x").unwrap_err().kind, ErrorKind::NotAvailable);
        assert_eq!(store.save("openai", "  ").unwrap_err().kind, ErrorKind::Rejected);
    }
}
