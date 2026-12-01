//! A load generator for the search endpoint, used to compare serving implementations.
//!
//! `clients` threads, each with its own keep-alive connection, send `requests` in total and
//! record how long each took, from sending it to having read the whole body. Written in Rust so
//! that the generator is not the slowest part of the measurement: the same client drives the
//! Python server and the Rust server.

use std::fs;
use std::sync::Barrier;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::store::Fail;

pub struct Options {
    pub base_url: String,
    pub queries: std::path::PathBuf,
    pub variant: String,
    pub clients: usize,
    pub requests: usize,
    pub warmups: usize,
    pub limit: usize,
    pub timeout: Duration,
}

/// Everything outside the unreserved set is escaped, so any query text is a valid URL.
fn encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len() * 3);
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

pub fn run(options: &Options) -> Result<Value, Fail> {
    let queries: Vec<String> = serde_json::from_slice(&fs::read(&options.queries)?)?;
    if queries.is_empty() || options.clients == 0 || options.requests % options.clients != 0 {
        return Err(Fail::new("load needs at least one query, and requests must divide evenly between clients"));
    }
    let urls: Vec<String> = queries.iter().map(|query| format!("{}/api/search?q={}&variant={}&limit={}", options.base_url, encode(query), encode(&options.variant), options.limit)).collect();
    let per_client = options.requests / options.clients;
    let start = Barrier::new(options.clients + 1);

    let (outcomes, duration) = thread::scope(|scope| {
        let handles: Vec<_> = (0..options.clients)
            .map(|slot| {
                let (urls, start) = (&urls, &start);
                scope.spawn(move || {
                    let agent = ureq::AgentBuilder::new().timeout(options.timeout).build();
                    for step in 0..options.warmups {
                        let _ = agent.get(&urls[(slot + step) % urls.len()]).call().map(|response| response.into_string());
                    }
                    start.wait();
                    let (mut latencies, mut server_side, mut errors) = (Vec::with_capacity(per_client), Vec::with_capacity(per_client), 0u64);
                    for step in 0..per_client {
                        let sent = Instant::now();
                        let body = agent.get(&urls[(slot + step) % urls.len()]).call().ok().and_then(|response| response.into_string().ok());
                        let elapsed = sent.elapsed().as_secs_f64() * 1000.0;
                        // The clock is stopped: what the server says it spent ranking is read afterwards.
                        match body.and_then(|text| serde_json::from_str::<Value>(&text).ok()).and_then(|parsed| parsed["retrieval_ms"].as_f64()) {
                            Some(retrieval) => {
                                latencies.push(elapsed);
                                server_side.push(retrieval);
                            }
                            None => errors += 1,
                        }
                    }
                    (latencies, server_side, errors)
                })
            })
            .collect();
        start.wait();
        let started = Instant::now();
        let outcomes: Vec<_> = handles.into_iter().map(|handle| handle.join().expect("load client panicked")).collect();
        (outcomes, started.elapsed().as_secs_f64())
    });

    let round = |values: Vec<f64>| values.into_iter().map(|value| (value * 10_000.0).round() / 10_000.0).collect::<Vec<_>>();
    Ok(json!({
        "variant": options.variant,
        "clients": options.clients,
        "requests": options.requests,
        // Sent before the clock starts, one batch per connection. The server spent CPU on them:
        // whoever divides server CPU by requests must count them.
        "warmup_requests": options.clients * options.warmups,
        "errors": outcomes.iter().map(|(_, _, errors)| errors).sum::<u64>(),
        "duration_s": duration,
        "latencies_ms": round(outcomes.iter().flat_map(|(latencies, _, _)| latencies.iter().copied()).collect()),
        "server_retrieval_ms": round(outcomes.iter().flat_map(|(_, server_side, _)| server_side.iter().copied()).collect()),
    }))
}

#[cfg(test)]
mod tests {
    #[test]
    fn any_query_text_becomes_a_valid_url() {
        assert_eq!(super::encode("O'Brien \"quoted\" café & co"), "O%27Brien%20%22quoted%22%20caf%C3%A9%20%26%20co");
    }
}
