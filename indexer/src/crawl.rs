//! Stage 2: article URL -> raw HTML, kept in a local gitignored cache.
//!
//! Polite by construction: robots.txt is honoured, each host is fetched by one connection with
//! a pause between requests, and a publisher's refusal (401/403/451) is recorded and never
//! retried or worked around.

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

use crate::store::{self, Fail, Paths, text};

pub const USER_AGENT: &str = "newsearch/0.3 (research crawler; honours robots.txt)";
const PRODUCT_TOKEN: &str = "newsearch";
const ATTEMPTS: u32 = 2; // one retry, only for timeouts and 5xx
const MAX_PAGE_BYTES: usize = 3_000_000;
const MAX_HOSTS_IN_PARALLEL: usize = 16;
const HOST_GIVE_UP_AFTER: u32 = 3; // consecutive timeouts before the rest of a host is skipped this run
const MAX_REDIRECTS: u32 = 5;

pub struct Options {
    /// One connection per host, this pause between its requests.
    pub delay: Duration,
    /// Per network phase (connect, each read).
    pub timeout: Duration,
    /// Per request, start to last byte: a host that drips bytes cannot hold a worker.
    pub total_timeout: Duration,
}

impl Default for Options {
    fn default() -> Self {
        Options { delay: Duration::from_millis(300), timeout: Duration::from_secs(15), total_timeout: Duration::from_secs(25) }
    }
}

/// `scheme://host[:port]` of a URL, and the path + query that robots rules apply to.
fn split_url(url: &str) -> Option<(&str, &str)> {
    let after_scheme = url.find("://")? + 3;
    let path_start = url[after_scheme..].find('/').map(|i| after_scheme + i).unwrap_or(url.len());
    Some((&url[..path_start], if path_start == url.len() { "/" } else { &url[path_start..] }))
}

// --- robots.txt, after RFC 9309 --------------------------------------------------------------

/// The rules that apply to this crawler: (allow, pattern). None = no restriction.
struct Robots(Vec<(bool, String)>);

impl Robots {
    fn allow_all() -> Self {
        Robots(Vec::new())
    }
    fn disallow_all() -> Self {
        Robots(vec![(false, "/".to_string())])
    }

    /// The group naming this crawler wins over the `*` group; consecutive User-agent lines share a group.
    fn parse(body: &str) -> Self {
        let mut groups: Vec<(Vec<String>, Vec<(bool, String)>)> = Vec::new();
        let mut in_agents = false;
        for line in body.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            let Some((key, value)) = line.split_once(':') else { continue };
            let (key, value) = (key.trim().to_ascii_lowercase(), value.trim());
            match key.as_str() {
                "user-agent" => {
                    if !in_agents {
                        groups.push((Vec::new(), Vec::new()));
                    }
                    groups.last_mut().expect("just pushed").0.push(value.to_ascii_lowercase());
                    in_agents = true;
                }
                "allow" | "disallow" => {
                    in_agents = false;
                    if let Some(group) = groups.last_mut() {
                        if !value.is_empty() {
                            group.1.push((key == "allow", value.to_string()));
                        }
                    }
                }
                _ => in_agents = false,
            }
        }
        let named = groups.iter().find(|(agents, _)| agents.iter().any(|agent| agent != "*" && PRODUCT_TOKEN.starts_with(agent.as_str())));
        let chosen = named.or_else(|| groups.iter().find(|(agents, _)| agents.iter().any(|agent| agent == "*")));
        Robots(chosen.map(|(_, rules)| rules.clone()).unwrap_or_default())
    }

    /// The longest matching pattern decides; on a tie, allow.
    fn allows(&self, path: &str) -> bool {
        let mut best: Option<(usize, bool)> = None;
        for (allow, pattern) in &self.0 {
            if matches(pattern.as_bytes(), path.as_bytes()) {
                let rank = (pattern.len(), *allow);
                if best.is_none_or(|current| rank > current) {
                    best = Some(rank);
                }
            }
        }
        best.is_none_or(|(_, allow)| allow)
    }
}

/// Prefix match with `*` (any run of characters) and a trailing `$` (end of path).
fn matches(pattern: &[u8], path: &[u8]) -> bool {
    match pattern.split_first() {
        None => true,
        Some((b'$', rest)) if rest.is_empty() => path.is_empty(),
        Some((b'*', rest)) => (0..=path.len()).any(|skip| matches(rest, &path[skip..])),
        Some((first, rest)) => path.first() == Some(first) && matches(rest, &path[1..]),
    }
}

// --- fetching --------------------------------------------------------------------------------

fn is_timeout(error: &ureq::Transport) -> bool {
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
        let mut reader = response.into_reader();
        let mut body = Vec::new();
        let mut chunk = [0u8; 16 * 1024];
        let outcome = loop {
            match reader.read(&mut chunk) {
                Ok(0) => break "ok",
                Ok(read) => {
                    body.extend_from_slice(&chunk[..read]);
                    if body.len() > MAX_PAGE_BYTES {
                        break "too_large";
                    }
                    if Instant::now() > deadline {
                        break "timeout";
                    }
                }
                Err(_) => break "timeout", // a read that stalls past the phase timeout
            }
        };
        match outcome {
            "ok" => return (record("ok", Some(code), body.len()), Some(body)),
            "too_large" => return (record("too_large", Some(code), body.len()), None),
            _ => last = record("timeout", None, 0),
        }
    }
    (last, None)
}

fn robots_for(agent: &ureq::Agent, origin: &str) -> Robots {
    // No robots.txt (4xx) means no restriction; an unreachable one means we do not crawl.
    match agent.get(&format!("{origin}/robots.txt")).call() {
        Ok(response) => response.into_string().map(|body| Robots::parse(&body)).unwrap_or_else(|_| Robots::disallow_all()),
        Err(ureq::Error::Status(code, _)) if code < 500 => Robots::allow_all(),
        Err(_) => Robots::disallow_all(),
    }
}

fn gzip(data: &[u8]) -> io::Result<Vec<u8>> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(data)?;
    encoder.finish()
}

fn crawl_host(origin: &str, articles: &[&Value], paths: &Paths, options: &Options) -> Result<BTreeMap<String, Value>, Fail> {
    let agent = ureq::AgentBuilder::new()
        .user_agent(USER_AGENT)
        .timeout_connect(options.timeout)
        .timeout_read(options.timeout)
        .timeout_write(options.timeout)
        .redirects(MAX_REDIRECTS)
        .build();
    let robots = robots_for(&agent, origin);
    let mut records = BTreeMap::new();
    let mut timeouts_in_a_row = 0;
    for (position, article) in articles.iter().enumerate() {
        let (id, url) = (text(article, "id"), text(article, "url"));
        let path = split_url(url).map(|(_, path)| path).unwrap_or("/");
        if !robots.allows(path) {
            records.insert(id.to_string(), record("robots", None, 0));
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
        if position > 0 {
            thread::sleep(options.delay);
        }
        let (fetched, html) = fetch_one(&agent, url, options);
        timeouts_in_a_row = if text(&fetched, "status") == "timeout" { timeouts_in_a_row + 1 } else { 0 };
        if let Some(html) = html {
            store::write_atomic(&paths.page(id), &gzip(&html)?)?;
        }
        records.insert(id.to_string(), fetched);
    }
    Ok(records)
}

fn save_log(paths: &Paths, log: &BTreeMap<String, Value>) -> Result<(), Fail> {
    let value = Value::Object(log.iter().map(|(id, row)| (id.clone(), row.clone())).collect());
    Ok(store::write_atomic(&paths.fetch_log(), store::canonical(&value).as_bytes())?)
}

/// Fetches every article not already answered. Resumable: a page in the cache, or a final
/// answer (refused, missing, robots), is not requested again. Timeouts and errors are retried
/// on the next run.
pub fn run(paths: &Paths, options: &Options) -> Result<Value, Fail> {
    let started = Instant::now();
    let (_, articles) = store::load_articles(paths)?;
    fs::create_dir_all(paths.pages())?;
    let mut log: BTreeMap<String, Value> = match fs::read(paths.fetch_log()) {
        Ok(data) => serde_json::from_slice::<BTreeMap<String, Value>>(&data)?,
        Err(_) => BTreeMap::new(),
    };

    const FINAL: [&str; 5] = ["refused", "missing", "robots", "too_large", "not_html"];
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

    let requested: usize = todo.values().map(Vec::len).sum();
    let shared = Mutex::new(log);
    let hosts: Vec<(&String, &Vec<&Value>)> = todo.iter().collect();
    for batch in hosts.chunks(MAX_HOSTS_IN_PARALLEL) {
        thread::scope(|scope| -> Result<(), Fail> {
            let workers: Vec<_> = batch
                .iter()
                .map(|(origin, batch_articles)| {
                    let shared = &shared;
                    scope.spawn(move || -> Result<(), Fail> {
                        let records = crawl_host(origin, batch_articles, paths, options)?;
                        // Written after each host, so an interrupted crawl keeps every answer it got.
                        let mut log = shared.lock().expect("crawl log lock");
                        log.extend(records);
                        save_log(paths, &log)
                    })
                })
                .collect();
            workers.into_iter().try_for_each(|worker| worker.join().expect("crawl worker panicked"))
        })?;
    }
    let log = shared.into_inner().expect("crawl log lock");
    save_log(paths, &log)?;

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
    fn robots_longest_match_decides_and_our_group_wins() {
        let robots = Robots::parse("User-agent: *\nDisallow: /private\nAllow: /private/press\nDisallow: /*.pdf$\n\nUser-agent: othercrawler\nDisallow: /\n");
        assert!(robots.allows("/news/a") && !robots.allows("/private/x") && robots.allows("/private/press/1"));
        assert!(!robots.allows("/files/report.pdf") && robots.allows("/files/report.pdf?page=2"));
        let named = Robots::parse("User-agent: *\nAllow: /\n\nUser-agent: Newsearch\nDisallow: /live\n");
        assert!(!named.allows("/live/blog") && named.allows("/news"));
        assert!(Robots::parse("").allows("/anything") && Robots::parse("User-agent: *\nDisallow:\n").allows("/x"));
    }

    #[test]
    fn urls_split_into_origin_and_path() {
        assert_eq!(split_url("https://a.example/news/1?x=2"), Some(("https://a.example", "/news/1?x=2")));
        assert_eq!(split_url("http://127.0.0.1:8080"), Some(("http://127.0.0.1:8080", "/")));
        assert_eq!(split_url("not a url"), None);
    }
}
