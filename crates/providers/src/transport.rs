//! Sending a request to an API: timeouts, a bounded number of retries with backoff, and a
//! limit on how many requests one API has in flight.
use serde_json::Value;
use smriti_core::roles::{EngineError, EngineResult, ErrorKind};
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// A request as a client builds it. No `Debug`: the headers hold the key.
pub struct Request {
    pub url: String,
    pub headers: Vec<(&'static str, String)>,
    pub body: Value,
}

pub struct Reply {
    pub status: u16,
    /// Seconds, from the `retry-after` header.
    pub retry_after: Option<f64>,
    pub body: String,
}

/// The network, or a stand-in that plays recorded replies.
pub trait Transport: Send + Sync {
    fn post(&self, request: &Request, timeout: Duration) -> EngineResult<Reply>;
}

/// How patient a call is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Policy {
    pub timeout: Duration,
    /// Tries in all, the first included.
    pub attempts: u32,
}

impl Policy {
    /// An indexing step: wait long and try again; a failure pauses the job.
    pub const INDEXING: Policy = Policy { timeout: Duration::from_secs(120), attempts: 4 };
    /// A search: one short try, then the local result.
    pub const SEARCH: Policy = Policy { timeout: Duration::from_secs(8), attempts: 1 };
    /// The Test button.
    pub const TEST: Policy = Policy { timeout: Duration::from_secs(60), attempts: 1 };
}

/// Requests one API may have in flight from this app.
pub const CONCURRENCY: usize = 4;

#[derive(Default)]
pub struct Limiter {
    in_flight: Mutex<HashMap<String, usize>>,
    freed: Condvar,
}

pub struct Permit<'a> {
    limiter: &'a Limiter,
    engine: String,
}

impl Limiter {
    /// One limiter for the whole app, whoever builds the client.
    pub fn shared() -> Arc<Limiter> {
        static SHARED: std::sync::OnceLock<Arc<Limiter>> = std::sync::OnceLock::new();
        SHARED.get_or_init(Default::default).clone()
    }

    pub fn acquire(&self, engine: &str) -> Permit<'_> {
        let mut map = self.in_flight.lock().unwrap();
        while map.get(engine).copied().unwrap_or(0) >= CONCURRENCY {
            map = self.freed.wait(map).unwrap();
        }
        *map.entry(engine.to_owned()).or_insert(0) += 1;
        Permit { limiter: self, engine: engine.to_owned() }
    }
}

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        if let Some(n) = self.limiter.in_flight.lock().unwrap().get_mut(&self.engine) {
            *n -= 1;
        }
        self.limiter.freed.notify_all();
    }
}

/// Wait before try `attempt` (1 = the first retry): what the provider asked for, or 0.5 s
/// doubling to 8 s, with up to a quarter added so parallel requests do not return together.
pub fn backoff(attempt: u32, retry_after: Option<f64>) -> Duration {
    let base = retry_after.unwrap_or_else(|| 0.5 * f64::from(1u32 << attempt.saturating_sub(1).min(4))).clamp(0.0, 60.0);
    let jitter = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.subsec_nanos() % 1000).unwrap_or(0) as f64 / 4000.0;
    Duration::from_secs_f64(base * (1.0 + jitter))
}

/// What a status that is not 2xx means. All three APIs put a sentence at `error.message`.
pub fn failure(api: &str, reply: &Reply) -> EngineError {
    let body: Value = serde_json::from_str(&reply.body).unwrap_or(Value::Null);
    let said = body["error"]["message"].as_str().unwrap_or("").trim();
    let code = format!("{} {} {}", body["error"]["code"].as_str().unwrap_or(""), body["error"]["type"].as_str().unwrap_or(""), said).to_lowercase();
    let out_of_credit = ["quota", "exhausted", "spend_limit", "usage_limit", "billing", "credit"].iter().any(|w| code.contains(w));
    let (kind, lead) = match reply.status {
        401 => (ErrorKind::BadKey, format!("{api} did not accept the key.")),
        403 => (ErrorKind::Refused, format!("{api} refused the request for this key.")),
        402 => (ErrorKind::Billing, format!("{api} says the account has no credit.")),
        429 if out_of_credit => (ErrorKind::Billing, format!("{api} says a quota or spending limit of the account is reached.")),
        429 => (ErrorKind::RateLimited, format!("{api} is receiving requests too fast.")),
        408 | 500..=599 => (ErrorKind::Overloaded, format!("{api} is overloaded or failing (HTTP {}).", reply.status)),
        s => (ErrorKind::Rejected, format!("{api} rejected the request (HTTP {s}).")),
    };
    let message = if said.is_empty() { lead } else { format!("{lead} It said: {}", said.chars().take(300).collect::<String>()) };
    EngineError { kind, message, retry_after: reply.retry_after }
}

/// Send, with the policy's retries, and return the JSON of a 2xx reply.
pub fn call(transport: &dyn Transport, limiter: &Limiter, engine: &str, api: &str, request: &Request, policy: Policy) -> EngineResult<Value> {
    let _permit = limiter.acquire(engine);
    let mut attempt = 1;
    loop {
        let result = transport.post(request, policy.timeout).and_then(|reply| {
            if (200..300).contains(&reply.status) {
                serde_json::from_str(&reply.body).map_err(|_| EngineError::new(ErrorKind::BadReply, format!("{api} answered with something that is not JSON.")))
            } else {
                Err(failure(api, &reply))
            }
        });
        match result {
            Err(e) if e.kind.retryable() && attempt < policy.attempts => {
                std::thread::sleep(backoff(attempt, e.retry_after));
                attempt += 1;
            }
            other => return other,
        }
    }
}

/// The real network.
#[derive(Default)]
pub struct Http {
    agents: Mutex<HashMap<u64, ureq::Agent>>,
}

impl Transport for Http {
    fn post(&self, request: &Request, timeout: Duration) -> EngineResult<Reply> {
        let agent = self
            .agents
            .lock()
            .unwrap()
            .entry(timeout.as_secs())
            // A status such as 429 is an answer to read, not a transport error.
            .or_insert_with(|| ureq::Agent::config_builder().timeout_global(Some(timeout)).http_status_as_error(false).build().into())
            .clone();
        let host = request.url.split('/').nth(2).unwrap_or("the API").to_owned();
        let unreachable = |e: &dyn std::fmt::Display| EngineError::new(ErrorKind::Unreachable, format!("{host} could not be reached ({e}). Check the internet connection."));
        let mut call = agent.post(&request.url).header("content-type", "application/json");
        for (name, value) in &request.headers {
            call = call.header(*name, value);
        }
        let mut response = call.send(request.body.to_string()).map_err(|e| unreachable(&e))?;
        let status = response.status().as_u16();
        let retry_after = response.headers().get("retry-after").and_then(|v| v.to_str().ok()).and_then(|v| v.trim().parse().ok());
        let body = response.body_mut().read_to_string().map_err(|e| unreachable(&e))?;
        Ok(Reply { status, retry_after, body })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Plays a fixed list of replies and counts the calls.
    struct Script(Mutex<Vec<EngineResult<Reply>>>, AtomicUsize);

    impl Transport for Script {
        fn post(&self, _: &Request, _: Duration) -> EngineResult<Reply> {
            self.1.fetch_add(1, Ordering::Relaxed);
            self.0.lock().unwrap().remove(0)
        }
    }

    fn reply(status: u16, body: Value) -> EngineResult<Reply> {
        Ok(Reply { status, retry_after: Some(0.0), body: body.to_string() })
    }

    fn request() -> Request {
        Request { url: "https://example.invalid/v1".into(), headers: vec![], body: json!({}) }
    }

    #[test]
    fn retries_what_can_recover_and_nothing_else() {
        let fast = Policy { timeout: Duration::from_secs(1), attempts: 3 };
        let limiter = Limiter::default();
        let script = Script(Mutex::new(vec![reply(529, json!({"error": {"message": "Overloaded"}})), reply(429, json!({})), reply(200, json!({"ok": true}))]), AtomicUsize::new(0));
        assert_eq!(call(&script, &limiter, "x", "X", &request(), fast).unwrap()["ok"], true);
        assert_eq!(script.1.load(Ordering::Relaxed), 3);

        // A bad key is not tried twice.
        let script = Script(Mutex::new(vec![reply(401, json!({"error": {"message": "invalid x-api-key"}})), reply(200, json!({}))]), AtomicUsize::new(0));
        let e = call(&script, &limiter, "x", "X", &request(), fast).unwrap_err();
        assert_eq!((e.kind, script.1.load(Ordering::Relaxed)), (ErrorKind::BadKey, 1));
        assert!(e.message.contains("invalid x-api-key"));

        // The tries are bounded.
        let script = Script(Mutex::new((0..5).map(|_| reply(503, json!({}))).collect()), AtomicUsize::new(0));
        assert_eq!(call(&script, &limiter, "x", "X", &request(), fast).unwrap_err().kind, ErrorKind::Overloaded);
        assert_eq!(script.1.load(Ordering::Relaxed), 3);

        // At search time there is one try.
        let script = Script(Mutex::new(vec![reply(503, json!({})), reply(200, json!({}))]), AtomicUsize::new(0));
        assert!(call(&script, &limiter, "x", "X", &request(), Policy { timeout: Duration::from_secs(1), attempts: 1 }).is_err());
        assert_eq!(script.1.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn statuses() {
        let kind = |status, body: Value| failure("X", &Reply { status, retry_after: None, body: body.to_string() }).kind;
        assert_eq!(kind(403, json!({})), ErrorKind::Refused);
        assert_eq!(kind(402, json!({})), ErrorKind::Billing);
        assert_eq!(kind(429, json!({"error": {"code": "credit_balance_exhausted", "message": "…"}})), ErrorKind::Billing);
        assert_eq!(kind(429, json!({"error": {"code": "quota_exceeded"}})), ErrorKind::Billing);
        assert_eq!(kind(429, json!({"error": {"type": "rate_limit_error"}})), ErrorKind::RateLimited);
        assert_eq!(kind(400, json!({"error": {"message": "bad"}})), ErrorKind::Rejected);
        assert_eq!(kind(504, json!("not an object")), ErrorKind::Overloaded);
    }

    #[test]
    fn backoff_grows_and_obeys_the_provider() {
        assert!(backoff(1, None) < backoff(3, None));
        assert!(backoff(9, None) <= Duration::from_secs(10));
        assert!(backoff(1, Some(3.0)) >= Duration::from_secs(3));
    }

    #[test]
    fn limiter_holds_the_fifth_request() {
        let limiter = Arc::new(Limiter::default());
        let held: Vec<_> = (0..CONCURRENCY).map(|_| limiter.acquire("a")).collect();
        let _other = limiter.acquire("b");
        let (l, done) = (limiter.clone(), Arc::new(AtomicUsize::new(0)));
        let d = done.clone();
        let waiter = std::thread::spawn(move || {
            let _p = l.acquire("a");
            d.store(1, Ordering::SeqCst);
        });
        std::thread::sleep(Duration::from_millis(80));
        assert_eq!(done.load(Ordering::SeqCst), 0);
        drop(held);
        waiter.join().unwrap();
        assert_eq!(done.load(Ordering::SeqCst), 1);
    }

    /// With no network the real transport reports the host as unreachable, and says no more.
    #[test]
    fn no_network_is_unreachable() {
        let closed = Request { url: "http://127.0.0.1:9/v1/messages".into(), headers: vec![("x-api-key", "secret-value".into())], body: json!({}) };
        let e = Http::default().post(&closed, Duration::from_secs(3)).err().unwrap();
        assert_eq!(e.kind, ErrorKind::Unreachable);
        assert!(e.message.contains("127.0.0.1:9") && !e.message.contains("secret-value"));
    }
}
