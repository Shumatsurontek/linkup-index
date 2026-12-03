//! Stage 2: article URL -> raw HTML, kept in a local gitignored cache.
//!
//! Polite by construction: robots.txt is honoured (`robots.rs`), each host is fetched by one
//! connection with a pause between requests, and a publisher's refusal (401/403/451) is recorded
//! and never retried or worked around.

use std::collections::BTreeMap;
use std::error::Error as _;
use std::fs;
use std::io::{self, Read, Write};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use flate2::Compression;
use flate2::write::GzEncoder;
use serde_json::{Value, json};

use crate::robots::{self, Verdict};
use crate::store::{self, Fail, Paths, text};

pub const USER_AGENT: &str = "newsearch/0.3 (research crawler; honours robots.txt)";
pub const ATTEMPTS: u32 = 2; // one retry, only for timeouts and 5xx
const MAX_PAGE_BYTES: usize = 3_000_000;
pub const MAX_HOSTS_IN_PARALLEL: usize = 16;
const HOST_GIVE_UP_AFTER: u32 = 3; // consecutive timeouts before the rest of a host is skipped this run
const MAX_REDIRECTS: u32 = 5;

pub struct Options {
    /// One connection per host, this pause between its requests.
    pub delay: Duration,
    /// To connect.
    pub timeout: Duration,
    /// Per request, from the first byte sent to the last byte read, redirects included: a host
    /// that drips its answer, headers or body, cannot hold a worker.
    pub total_timeout: Duration,
}

impl Default for Options {
    fn default() -> Self {
        Options { delay: Duration::from_millis(300), timeout: Duration::from_secs(15), total_timeout: Duration::from_secs(25) }
    }
}

/// `scheme://host[:port]` of a URL, and the path + query that robots rules apply to.
pub fn split_url(url: &str) -> Option<(&str, &str)> {
    let after_scheme = url.find("://")? + 3;
    let path_start = url[after_scheme..].find('/').map(|i| after_scheme + i).unwrap_or(url.len());
    Some((&url[..path_start], if path_start == url.len() { "/" } else { &url[path_start..] }))
}

// --- fetching --------------------------------------------------------------------------------

pub fn is_timeout(error: &ureq::Transport) -> bool {
    let mut source = error.source();
    while let Some(inner) = source {
        if let Some(io_error) = inner.downcast_ref::<io::Error>() {
            if matches!(io_error.kind(), io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock) {
                return true;
            }
        }
        source = inner.source();
    }
    let message = error.to_string().to_ascii_lowercase();
    message.contains("timed out") || message.contains("timeout")
}

fn record(status: &str, http_status: Option<u16>, bytes: usize) -> Value {
    json!({ "status": status, "http_status": http_status, "bytes": bytes })
}

/// Returns (record, html). The record always says what happened; html is None unless ok.
/// The body is read in chunks so the size cap and the total deadline hold while downloading.
fn fetch_one(agent: &ureq::Agent, url: &str, options: &Options) -> (Value, Option<Vec<u8>>) {
    let mut last = record("error", None, 0);
    for _ in 0..ATTEMPTS {
        let deadline = Instant::now() + options.total_timeout;
        let response = match agent.get(url).call() {
            Ok(response) => response,
            Err(ureq::Error::Status(code, _)) => match code {
                401 | 403 | 451 => return (record("refused", Some(code), 0), None), // the publisher said no: final
                404 | 410 => return (record("missing", Some(code), 0), None),
                500.. => {
                    last = record("error", Some(code), 0);
                    continue;
                }
                _ => return (record("error", Some(code), 0), None),
            },
            Err(ureq::Error::Transport(transport)) => {
                if is_timeout(&transport) {
                    last = record("timeout", None, 0);
                    continue;
                }
                let mut failed = record("error", None, 0);
                failed["detail"] = json!(format!("{:?}", transport.kind()));
                return (failed, None);
            }
        };
        let code = response.status();
        if code != 200 {
            return (record("error", Some(code), 0), None);
        }
        if !response.content_type().contains("html") {
            return (record("not_html", Some(code), 0), None);
        }
        match read_capped(response.into_reader(), MAX_PAGE_BYTES, deadline) {
            (body, ReadEnd::Complete) => return (record("ok", Some(code), body.len()), Some(body)),
            (body, ReadEnd::TooLarge) => return (record("too_large", Some(code), body.len()), None),
            (_, ReadEnd::TimedOut) => last = record("timeout", None, 0),
        }
    }
    (last, None)
}

#[derive(Debug, PartialEq)]
pub enum ReadEnd {
    Complete,
    /// More than the cap was sent: what was read is the first `cap` bytes.
    TooLarge,
    TimedOut,
}

/// Reads a response body in chunks so that a size cap and a total deadline hold while it
/// downloads: a host that drips bytes, or sends without end, cannot hold a worker.
pub fn read_capped(mut reader: impl Read, cap: usize, deadline: Instant) -> (Vec<u8>, ReadEnd) {
    let mut body = Vec::new();
    let mut chunk = [0u8; 16 * 1024];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => return (body, ReadEnd::Complete),
            Ok(read) => {
                body.extend_from_slice(&chunk[..read]);
                if body.len() > cap {
                    body.truncate(cap);
                    return (body, ReadEnd::TooLarge);
                }
                if Instant::now() > deadline {
                    return (body, ReadEnd::TimedOut);
                }
            }
            Err(_) => return (body, ReadEnd::TimedOut), // a read that stalls past the phase timeout
        }
    }
}

/// One agent per host and per run: one connection, the crawler's name, every request bounded.
/// The deadline is on the whole request. A timeout per read is not enough: a host that sends
/// one byte of its headers every few seconds never trips it, and held a worker for minutes.
pub fn agent(options: &Options) -> ureq::Agent {
    ureq::AgentBuilder::new()
        .user_agent(USER_AGENT)
        .timeout_connect(options.timeout)
        .timeout(options.total_timeout)
        .redirects(MAX_REDIRECTS)
        .build()
}

/// The articles of each `scheme://host[:port]`, the unit robots.txt and politeness apply to.
pub fn by_origin(articles: &[Value]) -> BTreeMap<String, Vec<&Value>> {
    let mut hosts: BTreeMap<String, Vec<&Value>> = BTreeMap::new();
    for article in articles {
        let origin = split_url(text(article, "url")).map(|(origin, _)| origin).unwrap_or("");
        hosts.entry(origin.to_string()).or_default().push(article);
    }
    hosts
}

fn gzip(data: &[u8]) -> io::Result<Vec<u8>> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(data)?;
    encoder.finish()
}

/// What one host answered: a record per article asked about, how many page requests were
/// sent, and the host's robots.txt line.
struct HostRun {
    records: BTreeMap<String, Value>,
    requests: usize,
    robots: Value,
}

/// `todo` are the articles still to fetch; `all` are every article of this host in the snapshot,
/// so that the host's robots.txt line covers the corpus and not only this run.
fn crawl_host(origin: &str, todo: &[&Value], all: &[&Value], paths: &Paths, options: &Options) -> Result<HostRun, Fail> {
    let agent = agent(options);
    let (outcome, robots_status) = robots::fetch(&agent, origin, options);
    let delay = outcome.delay(options.delay);
    let mut records = BTreeMap::new();
    let mut timeouts_in_a_row = 0;
    let mut requests = 0;
    for article in todo {
        let (id, url) = (text(article, "id"), text(article, "url"));
        let path = split_url(url).map(|(_, path)| path).unwrap_or("/");
        // `robots` means "not requested because of robots.txt": a rule, or a file that could not
        // be read. Which one is in `reason` here and in the host's line of robots.jsonl.
        if let Verdict::Disallowed(reason) | Verdict::NotRequested(reason) = outcome.verdict(path) {
            let mut blocked = record("robots", None, 0);
            blocked["reason"] = json!(reason);
            records.insert(id.to_string(), blocked);
            continue;
        }
        if timeouts_in_a_row >= HOST_GIVE_UP_AFTER {
            // The host is not answering this crawler: stop asking. Recorded as a timeout,
            // which is not final, so a later run tries again.
            let mut skipped = record("timeout", None, 0);
            skipped["detail"] = json!("host skipped after repeated timeouts");
            records.insert(id.to_string(), skipped);
            continue;
        }
        // The pause follows every request to the host, robots.txt included.
        thread::sleep(delay);
        requests += 1;
        let (fetched, html) = fetch_one(&agent, url, options);
        timeouts_in_a_row = if text(&fetched, "status") == "timeout" { timeouts_in_a_row + 1 } else { 0 };
        if let Some(html) = html {
            store::write_atomic(&paths.page(id), &gzip(&html)?)?;
        }
        records.insert(id.to_string(), fetched);
    }
    Ok(HostRun { records, requests, robots: robots::host_record(origin, &outcome, robots_status, all) })
}

fn save_log(paths: &Paths, log: &BTreeMap<String, Value>) -> Result<(), Fail> {
    let value = Value::Object(log.iter().map(|(id, row)| (id.clone(), row.clone())).collect());
    Ok(store::write_atomic(&paths.fetch_log(), store::canonical(&value).as_bytes())?)
}

/// Fetches every article not already answered. Resumable: a page in the cache, or a final
/// answer (refused, missing), is not requested again. Timeouts and errors are retried on the
/// next run, and so is an article robots.txt kept us from: the file is read again each run,
/// because it changes and because it may only have been unreadable.
pub fn run(paths: &Paths, options: &Options) -> Result<Value, Fail> {
    let started = Instant::now();
    let (_, articles) = store::load_articles(paths)?;
    fs::create_dir_all(paths.pages())?;
    let mut log: BTreeMap<String, Value> = match fs::read(paths.fetch_log()) {
        Ok(data) => serde_json::from_slice::<BTreeMap<String, Value>>(&data)?,
        Err(_) => BTreeMap::new(),
    };

    const FINAL: [&str; 4] = ["refused", "missing", "too_large", "not_html"];
    let all = by_origin(&articles);
    let mut todo: BTreeMap<String, Vec<&Value>> = BTreeMap::new();
    for article in &articles {
        let id = text(article, "id");
        if paths.page(id).exists() {
            // A page in the cache is an answer, even if an interrupted run never logged it.
            let entry = log.entry(id.to_string()).or_insert_with(|| record("ok", Some(200), 0));
            entry["status"] = json!("ok");
        } else if !FINAL.contains(&log.get(id).map(|row| text(row, "status")).unwrap_or("")) {
            let origin = split_url(text(article, "url")).map(|(origin, _)| origin).unwrap_or("");
            todo.entry(origin.to_string()).or_default().push(article);
        }
    }

    let considered: usize = todo.values().map(Vec::len).sum();
    let shared = Mutex::new((log, BTreeMap::<String, Value>::new(), 0usize));
    let hosts: Vec<(&String, &Vec<&Value>)> = todo.iter().collect();
    for batch in hosts.chunks(MAX_HOSTS_IN_PARALLEL) {
        thread::scope(|scope| -> Result<(), Fail> {
            let workers: Vec<_> = batch
                .iter()
                .map(|(origin, batch_articles)| {
                    let (shared, all) = (&shared, &all);
                    scope.spawn(move || -> Result<(), Fail> {
                        let host = crawl_host(origin, batch_articles, &all[origin.as_str()], paths, options)?;
                        // Written after each host, so an interrupted crawl keeps every answer it got.
                        let mut state = shared.lock().expect("crawl log lock");
                        state.0.extend(host.records);
                        state.1.insert(origin.to_string(), host.robots);
                        state.2 += host.requests;
                        save_log(paths, &state.0)
                    })
                })
                .collect();
            workers.into_iter().try_for_each(|worker| worker.join().expect("crawl worker panicked"))
        })?;
    }
    let (log, robots_lines, requested) = shared.into_inner().expect("crawl log lock");
    save_log(paths, &log)?;
    robots::save_hosts(paths, robots_lines, &all.keys().collect::<Vec<_>>())?;

    let mut statuses: BTreeMap<String, u64> = BTreeMap::new();
    let mut by_source: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
    let mut bytes_ok = 0u64;
    for article in &articles {
        let row = &log[text(article, "id")];
        let status = text(row, "status").to_string();
        if status == "ok" {
            bytes_ok += row["bytes"].as_u64().unwrap_or(0);
        }
        *by_source.entry(text(article, "source").to_string()).or_default().entry(status.clone()).or_default() += 1;
        *statuses.entry(status).or_default() += 1;
    }
    Ok(json!({
        "articles": articles.len(),
        // considered: not yet answered when the run started. requested: a page request was
        // sent. The difference is what robots.txt or a host that stopped answering held back.
        "considered_this_run": considered,
        "requested_this_run": requested,
        "statuses": statuses,
        "by_source": by_source,
        "bytes_ok": bytes_ok,
        "wall_s": started.elapsed().as_secs_f64(),
        "politeness": {
            "user_agent": USER_AGENT, "per_host_delay_s": options.delay.as_secs_f64(), "connections_per_host": 1, "attempts": ATTEMPTS,
            "timeout_s": options.timeout.as_secs_f64(), "total_timeout_s": options.total_timeout.as_secs_f64(), "give_up_after_timeouts": HOST_GIVE_UP_AFTER,
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls_split_into_origin_and_path() {
        assert_eq!(split_url("https://a.example/news/1?x=2"), Some(("https://a.example", "/news/1?x=2")));
        assert_eq!(split_url("http://127.0.0.1:8080"), Some(("http://127.0.0.1:8080", "/")));
        assert_eq!(split_url("not a url"), None);
    }
}
