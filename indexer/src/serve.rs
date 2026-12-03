//! Stage 6 over HTTP, in Rust: `GET /api/search` with the same contract as the Python API.
//!
//! This is the serving implementation of the ranking defined by `src/newsearch/engine/retrieval.py`.
//! It owns no rule of its own: the arms, their weights, every bound and the request-focusing
//! patterns arrive in a config file written by Python from `config.py` and `retrieval.py`, and a
//! test compares its answers with Python's on every benchmark query. What is here is only the
//! mechanics: parse the request, run one SQL statement, shape the cards.
//!
//! One thread per worker, one read-only SQLite connection per (worker, arm). No shared state
//! on the request path, so workers scale without a lock.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use fancy_regex::Regex;
use rusqlite::{Connection, OpenFlags, params_from_iter, types::Value as Sql};
use serde_json::{Value, json};
use tiny_http::{Header, Method, Response, Server};

use crate::store::{Fail, text};

struct Arm {
    label: String,
    role: String,
    columns: Vec<String>,
    weights: Vec<f64>,
    /// None when the arm's inputs are not on this machine; `reason` then says why.
    index_path: Option<String>,
    index_id: Option<String>,
    reason: Option<String>,
    sql: String,
}

struct Config {
    arms: BTreeMap<String, Arm>,
    control: String,
    max_query_chars: usize,
    max_query_tokens: usize,
    max_limit: i64,
    max_offset: i64,
    default_limit: i64,
    request_min_words: usize,
    live_prefix_min_chars: usize,
    card_terms: usize,
    levels: Vec<i64>,
    clause: Regex,
    exclusion_clause: Regex,
    exclusion_tail: Regex,
    request_words: HashSet<String>,
    log_queries: bool,
}

fn strings(value: &Value) -> Vec<String> {
    value.as_array().map(|items| items.iter().filter_map(Value::as_str).map(str::to_string).collect()).unwrap_or_default()
}

fn load_config(path: &Path) -> Result<Config, Fail> {
    let raw: Value = serde_json::from_slice(&fs::read(path)?)?;
    let regex = |key: &str| Regex::new(text(&raw["focus"], key)).map_err(|error| Fail::new(format!("focus pattern {key}: {error}")));
    let number = |key: &str| raw["bounds"][key].as_i64().ok_or_else(|| Fail::new(format!("config is missing bounds.{key}")));
    let mut arms = BTreeMap::new();
    for (id, arm) in raw["variants"].as_object().ok_or_else(|| Fail::new("config is missing variants"))? {
        let columns = strings(&arm["columns"]);
        // bm25() returns a negative number and the best match is the most negative, hence ASC.
        // `id` breaks ties so the order is total and identical for every arm.
        let keywords = match columns.iter().position(|column| column == "keywords") {
            Some(position) => format!("highlight(articles, {position}, char(2), char(3))"),
            None => "keywords".to_string(),
        };
        let sql = format!(
            "SELECT id, source, published_at, url, bm25(articles, {}) AS score, highlight(articles, 0, char(2), char(3)), highlight(articles, 1, char(2), char(3)), {keywords} \
             FROM articles WHERE articles MATCH ? ORDER BY score ASC, id ASC LIMIT ? OFFSET ?",
            vec!["?"; columns.len()].join(", ")
        );
        arms.insert(id.clone(), Arm {
            label: text(arm, "label").to_string(),
            role: text(arm, "role").to_string(),
            weights: arm["weights"].as_array().map(|w| w.iter().filter_map(Value::as_f64).collect()).unwrap_or_default(),
            index_path: arm["index_path"].as_str().map(str::to_string),
            index_id: arm["index_id"].as_str().map(str::to_string),
            reason: arm["reason"].as_str().map(str::to_string),
            columns,
            sql,
        });
    }
    Ok(Config {
        arms,
        control: text(&raw, "control").to_string(),
        max_query_chars: number("max_query_chars")? as usize,
        max_query_tokens: number("max_query_tokens")? as usize,
        max_limit: number("max_limit")?,
        max_offset: number("max_offset")?,
        default_limit: number("default_limit")?,
        request_min_words: number("request_min_words")? as usize,
        live_prefix_min_chars: number("live_prefix_min_chars")? as usize,
        card_terms: number("card_terms")? as usize,
        levels: raw["bounds"]["levels"].as_array().map(|l| l.iter().filter_map(Value::as_i64).collect()).unwrap_or_default(),
        clause: regex("clause")?,
        exclusion_clause: regex("exclusion_clause")?,
        exclusion_tail: regex("exclusion_tail")?,
        request_words: strings(&raw["focus"]["request_words"]).into_iter().collect(),
        log_queries: raw["log_queries"].as_bool().unwrap_or(false),
    })
}

// --- query construction: mirrors retrieval.words / tokenize / focus / query_terms ------------

/// Lower-cased words, in order, repeats kept: runs of letters and digits.
fn words(query: &str) -> Vec<String> {
    query.split(|c: char| !c.is_alphanumeric()).filter(|word| !word.is_empty()).map(str::to_lowercase).collect()
}

/// Distinct lower-cased words in first-seen order.
fn tokenize(query: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    words(query).into_iter().filter(|word| seen.insert(word.clone())).collect()
}

/// What a written request is about: its text without the clauses that say what to exclude.
fn focus(config: &Config, query: &str) -> String {
    let mut clauses: Vec<&str> = Vec::new();
    let mut start = 0;
    for separator in config.clause.find_iter(query).flatten() {
        clauses.push(&query[start..separator.start()]);
        start = separator.end();
    }
    clauses.push(&query[start..]);
    clauses
        .into_iter()
        .filter(|clause| !config.exclusion_clause.is_match(clause).unwrap_or(false))
        .map(|clause| config.exclusion_tail.replace_all(clause, "").into_owned())
        .collect::<Vec<_>>()
        .join(" ")
}

/// The terms to rank on, and whether the query was treated as a written request.
fn query_terms(config: &Config, query: &str) -> (Vec<String>, bool) {
    let typed = tokenize(query);
    if words(query).len() < config.request_min_words {
        return (typed, false);
    }
    let focused: Vec<String> = tokenize(&focus(config, query)).into_iter().filter(|term| !config.request_words.contains(term)).collect();
    // Focusing must never turn a request into an empty search.
    if focused.is_empty() { (typed, false) } else { (focused, true) }
}

/// The word still being typed: the last word of a query that ends inside it (`retrieval.live_prefix`).
fn live_prefix(config: &Config, query: &str) -> Option<String> {
    let typed = words(query);
    let last = typed.last()?;
    let unfinished = typed.len() < config.request_min_words && last.chars().count() >= config.live_prefix_min_chars && query.to_lowercase().ends_with(last.as_str());
    unfinished.then(|| last.clone())
}

// --- index files -----------------------------------------------------------------------------

/// A read-only connection with the whole file mapped into memory.
///
/// Why mapped: a connection's own page cache (2 MB by default) is smaller than the prose index,
/// so every matched row re-read its overflow pages with pread(), and with several workers on one
/// file that was 81% of the busy time (profiled). A mapping is shared by every worker through the
/// OS page cache and costs no system call per page.
/// Why it is safe: an index file is never modified after it is renamed into place (a test builds
/// one concurrently to check it); a replaced or deleted file keeps its pages until it is closed.
fn open_index(path: &str) -> Result<Connection, String> {
    let size = fs::metadata(path).map_err(|error| format!("cannot read the index {path}: {error}"))?.len() as i64;
    let connection = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY).map_err(|error| format!("cannot open the index {path}: {error}"))?;
    let mapped: i64 = connection.pragma_update_and_check(None, "mmap_size", size, |row| row.get(0)).map_err(|error| format!("cannot map the index {path}: {error}"))?;
    // SQLite caps the mapping at a compile-time limit and silently reads the rest with pread().
    if mapped < size {
        return Err(format!("the index {path} is {size} bytes and this SQLite build maps at most {mapped}: serving it would silently fall back to the slow path"));
    }
    Ok(connection)
}

// --- shaping results -------------------------------------------------------------------------

/// Splits highlight() output into plain text and [start, end) offsets in code points.
fn offsets(marked: &str) -> (String, Vec<[usize; 2]>) {
    let mut plain = String::with_capacity(marked.len());
    let mut spans = Vec::new();
    let mut position = 0;
    for (index, chunk) in marked.split(['\u{2}', '\u{3}']).enumerate() {
        let length = chunk.chars().count();
        if index % 2 == 1 {
            spans.push([position, position + length]);
        }
        plain.push_str(chunk);
        position += length;
    }
    (plain, spans)
}

fn estimate_tokens(disclosed: &str) -> usize {
    disclosed.chars().count().div_ceil(4)
}

struct Search<'a> {
    q: &'a str,
    variant: &'a str,
    limit: i64,
    offset: i64,
    level: i64,
    live: i64,
}

/// Ok(body) or Err((status, detail)). Checks run in the order the Python API runs them.
fn search(config: &Config, connections: &mut BTreeMap<String, Connection>, request: &Search, event: &mut Value) -> Result<Value, (u16, String)> {
    let Some(arm) = config.arms.get(request.variant) else {
        event["variant"] = Value::Null; // an unknown variant is free text from the client: not echoed into the log
        // Same wording as the Python API, list included: arms are a BTreeMap, so already sorted.
        let known = config.arms.keys().map(|id| format!("'{id}'")).collect::<Vec<_>>().join(", ");
        return Err((422, format!("unknown variant '{}'; known: [{known}]", request.variant)));
    };
    let Some(index_path) = &arm.index_path else {
        return Err((503, format!("{} is unavailable: {}", request.variant, arm.reason.as_deref().unwrap_or("its inputs are missing"))));
    };
    if !config.levels.contains(&request.level) {
        return Err((422, format!("level must be one of {:?}; passages and full text are per-article requests", config.levels)));
    }
    if !(0..=1).contains(&request.live) {
        return Err((422, "live must be 0 or 1".to_string()));
    }
    if request.q.chars().count() > config.max_query_chars {
        return Err((422, format!("query longer than {} characters", config.max_query_chars)));
    }
    if !(1..=config.max_limit).contains(&request.limit) {
        return Err((422, format!("limit must be between 1 and {}", config.max_limit)));
    }
    if !(0..=config.max_offset).contains(&request.offset) {
        return Err((422, format!("offset must be between 0 and {}", config.max_offset)));
    }

    let started = Instant::now();
    if tokenize(request.q).len() > config.max_query_tokens {
        return Err((422, format!("query has more than {} distinct words", config.max_query_tokens)));
    }
    let (terms, focused) = query_terms(config, request.q);
    let prefix = if request.live == 1 { live_prefix(config, request.q) } else { None };

    let mut results: Vec<Value> = Vec::new();
    let mut disclosed_total = 0;
    if !terms.is_empty() {
        // punctuation-only input has no searchable word: empty result, not an error
        if !connections.contains_key(request.variant) {
            connections.insert(request.variant.to_string(), open_index(index_path).map_err(|reason| (500, reason))?);
        }
        let connection = &connections[request.variant];
        // OR of quoted terms: user text never reaches MATCH as syntax. Search as you type
        // matches the unfinished word as a beginning of word, instead of as a word; the `*` is
        // written here, after the quote.
        let whole = terms.iter().filter(|term| Some(*term) != prefix.as_ref()).map(|term| format!("\"{term}\""));
        let expression = whole.chain(prefix.iter().map(|word| format!("\"{word}\"*"))).collect::<Vec<_>>().join(" OR ");
        let mut parameters: Vec<Sql> = arm.weights.iter().map(|weight| Sql::Real(*weight)).collect();
        parameters.extend([Sql::Text(expression), Sql::Integer(request.limit), Sql::Integer(request.offset)]);
        let failed = |error: rusqlite::Error| (500, format!("search failed: {error}"));
        let mut statement = connection.prepare_cached(&arm.sql).map_err(failed)?;
        let mut rows = statement.query(params_from_iter(parameters)).map_err(failed)?;
        while let Some(row) = rows.next().map_err(failed)? {
            let (id, source, published_at, url): (String, String, Option<String>, String) = (row.get(0).map_err(failed)?, row.get(1).map_err(failed)?, row.get(2).map_err(failed)?, row.get(3).map_err(failed)?);
            let score: f64 = row.get(4).map_err(failed)?;
            let (title, title_matches) = offsets(&row.get::<_, String>(5).map_err(failed)?);
            let (summary, summary_matches) = offsets(&row.get::<_, String>(6).map_err(failed)?);
            let marked: String = row.get(7).map_err(failed)?;
            // What the LLM wrote, matched terms first; a card stays a card.
            let mut keywords: Vec<(String, bool)> = marked.split('\n').filter(|line| !line.is_empty()).map(|line| (line.replace(['\u{2}', '\u{3}'], ""), line.contains('\u{2}'))).collect();
            keywords.sort_by_key(|(_, matched)| !matched);
            keywords.truncate(config.card_terms);

            let mut disclosed = vec![title.as_str(), source.as_str(), published_at.as_deref().unwrap_or("")];
            disclosed.extend(keywords.iter().map(|(term, _)| term.as_str()));
            let mut disclosed = disclosed.join(" ");
            let mut card = json!({
                "id": id, "rank": request.offset + results.len() as i64 + 1, "title": title, "source": source, "published_at": published_at, "url": url,
                "score": score, "title_matches": title_matches,
                "keywords": keywords.iter().map(|(term, matched)| json!({ "text": term, "matched": matched })).collect::<Vec<_>>(),
                "level": request.level,
            });
            if request.level >= 1 {
                disclosed.push(' ');
                disclosed.push_str(&summary);
                card["summary"] = json!(summary);
                card["summary_matches"] = json!(summary_matches);
            }
            let tokens = estimate_tokens(&disclosed);
            disclosed_total += tokens;
            card["tokens_estimate"] = json!(tokens);
            results.push(card);
        }
    }
    let retrieval_ms = (started.elapsed().as_secs_f64() * 1e6).round() / 1e3;
    event["index_id"] = json!(arm.index_id);
    event["duration_ms"] = json!(retrieval_ms);
    event["n_results"] = json!(results.len());
    Ok(json!({
        "query": request.q,
        "variant": { "id": request.variant, "label": arm.label, "role": arm.role, "columns": arm.columns, "weights": arm.weights },
        "index_id": arm.index_id,
        "retrieval_ms": retrieval_ms,
        // A long query is read as a written request: these are the terms it was reduced to.
        "focused": focused,
        "terms": terms,
        "limit": request.limit,
        "offset": request.offset,
        "level": request.level,
        "live": request.live == 1,
        "prefix": prefix,
        "tokens_estimate": disclosed_total,
        "results": results,
    }))
}

// --- HTTP -------------------------------------------------------------------------------------

fn hex(byte: u8) -> Option<u8> {
    (byte as char).to_digit(16).map(|digit| digit as u8)
}

fn percent_decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut position = 0;
    while position < bytes.len() {
        let escaped = if bytes[position] == b'%' && position + 2 < bytes.len() { hex(bytes[position + 1]).zip(hex(bytes[position + 2])) } else { None };
        match (bytes[position], escaped) {
            (_, Some((high, low))) => {
                out.push(high * 16 + low);
                position += 2;
            }
            (b'+', _) => out.push(b' '),
            (other, _) => out.push(other),
        }
        position += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parameters(query: &str) -> BTreeMap<String, String> {
    query.split('&').filter(|pair| !pair.is_empty()).map(|pair| {
        let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
        (percent_decode(key), percent_decode(value))
    }).collect()
}

fn request_id() -> String {
    format!("{:016x}{:016x}", fastrand::u64(..), fastrand::u64(..))
}

/// UTC seconds since the epoch as `2026-12-01T12:27:35Z`, the format of the Python server's log.
fn iso(epoch: u64) -> String {
    let (days, rest) = (epoch / 86_400, epoch % 86_400);
    // Days to a civil date (Howard Hinnant's algorithm), valid for any date after 1970.
    let shifted = days + 719_468;
    let (era, day_of_era) = (shifted / 146_097, shifted % 146_097);
    let year_of_era = (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let (day, month) = (day_of_year - (153 * shifted_month + 2) / 5 + 1, if shifted_month < 10 { shifted_month + 3 } else { shifted_month - 9 });
    let year = year_of_era + era * 400 + u64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z", rest / 3_600, rest % 3_600 / 60, rest % 60)
}

fn timestamp() -> String {
    iso(SystemTime::now().duration_since(UNIX_EPOCH).map(|elapsed| elapsed.as_secs()).unwrap_or(0))
}

fn respond(request: tiny_http::Request, status: u16, body: &Value, id: Option<&str>) {
    let mut response = Response::from_string(body.to_string()).with_status_code(status).with_header(Header::from_bytes("Content-Type", "application/json").expect("static header"));
    if let Some(id) = id {
        response = response.with_header(Header::from_bytes("X-Request-ID", id).expect("hex header"));
    }
    let _ = request.respond(response); // the client may have gone away: nothing to do about it
}

fn handle(config: &Config, corpus_version: &str, connections: &mut BTreeMap<String, Connection>, request: tiny_http::Request) {
    let target = request.url().to_string();
    let (path, query) = target.split_once('?').unwrap_or((&target, ""));
    if *request.method() != Method::Get {
        return respond(request, 405, &json!({ "detail": "method not allowed" }), None);
    }
    match path {
        "/api/health" => respond(request, 200, &json!({
            "status": "ok", "engine": "rust", "sqlite": rusqlite::version(), "corpus_version": corpus_version, "control": config.control,
            "variants": config.arms.iter().map(|(id, arm)| (id.clone(), json!({ "available": arm.index_path.is_some(), "index_id": arm.index_id, "reason": arm.reason }))).collect::<BTreeMap<_, _>>(),
        }), None),
        "/api/search" => {
            let given = parameters(query);
            let id = request_id();
            let integer = |key: &str, default: i64| given.get(key).map_or(Ok(default), |value| value.parse::<i64>().map_err(|_| (422u16, format!("{key} must be an integer"))));
            let Some(q) = given.get("q") else { return respond(request, 422, &json!({ "detail": "q is required", "request_id": id }), Some(&id)) };
            let variant = given.get("variant").map_or(config.control.as_str(), String::as_str);
            let mut event = json!({ "ts": timestamp(), "event": "search", "request_id": id, "variant": variant, "query_chars": q.chars().count() });
            if config.log_queries {
                event["query"] = json!(q); // raw query text is user data: logged only when explicitly enabled
            }
            let outcome = integer("limit", config.default_limit).and_then(|limit| Ok((limit, integer("offset", 0)?, integer("level", 1)?, integer("live", 0)?))).and_then(|(limit, offset, level, live)| {
                event["level"] = json!(level);
                event["live"] = json!(live);
                search(config, connections, &Search { q, variant, limit, offset, level, live }, &mut event)
            });
            match outcome {
                Ok(mut body) => {
                    body["request_id"] = json!(id);
                    body["corpus_version"] = json!(corpus_version);
                    event["corpus_version"] = json!(corpus_version);
                    event["error"] = Value::Null;
                    eprintln!("{event}");
                    respond(request, 200, &body, Some(&id));
                }
                Err((status, detail)) => {
                    event["error"] = json!(detail);
                    eprintln!("{event}");
                    respond(request, status, &json!({ "detail": detail, "request_id": id }), Some(&id));
                }
            }
        }
        _ => respond(request, 404, &json!({ "detail": "not found: this server answers /api/search and /api/health" }), None),
    }
}

pub struct Options {
    pub config: std::path::PathBuf,
    pub host: String,
    pub port: u16,
    pub workers: usize,
}

/// Serves until killed. Prints one line on stderr when it is ready to accept requests.
pub fn run(options: &Options) -> Result<Value, Fail> {
    // SQLite counts every allocation under one process-wide mutex unless told not to. With one
    // ranking thread per core that mutex was where the workers queued (profiled: 8 clients ran at
    // the CPU cost of 1 client x 4.7). Nothing here reads those statistics, so they are switched
    // off. Must happen before SQLite initialises, that is before the first connection.
    // SAFETY: sqlite3_config is called once, from the only thread, before any other SQLite call.
    let configured = unsafe { rusqlite::ffi::sqlite3_config(rusqlite::ffi::SQLITE_CONFIG_MEMSTATUS, 0) };
    assert_eq!(configured, rusqlite::ffi::SQLITE_OK, "SQLite was already initialised: memory statistics could not be disabled");
    let config = Arc::new(load_config(&options.config)?);
    // Every index is opened once before listening: a missing or unmappable file stops the server
    // here, with its reason, instead of failing the first request of each worker.
    for arm in config.arms.values() {
        if let Some(path) = &arm.index_path {
            open_index(path).map_err(Fail::new)?;
        }
    }
    let raw: Value = serde_json::from_slice(&fs::read(&options.config)?)?;
    let corpus_version = Arc::new(text(&raw, "corpus_version").to_string());
    let server = Arc::new(Server::http((options.host.as_str(), options.port)).map_err(|error| Fail::new(format!("cannot listen on {}:{}: {error}", options.host, options.port)))?);
    eprintln!("{}", json!({ "event": "ready", "engine": "rust", "host": options.host, "port": options.port, "workers": options.workers }));
    let workers: Vec<_> = (0..options.workers.max(1))
        .map(|_| {
            let (server, config, corpus_version) = (Arc::clone(&server), Arc::clone(&config), Arc::clone(&corpus_version));
            thread::spawn(move || {
                let mut connections = BTreeMap::new();
                while let Ok(request) = server.recv() {
                    handle(&config, &corpus_version, &mut connections, request);
                }
            })
        })
        .collect();
    for worker in workers {
        let _ = worker.join();
    }
    Ok(json!({ "stopped": true }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_strings_decode_like_a_browser_sends_them() {
        let given = parameters("q=O%27Brien+%22quoted%22+caf%C3%A9&limit=3&flag");
        assert_eq!(given["q"], "O'Brien \"quoted\" café");
        assert_eq!((given["limit"].as_str(), given["flag"].as_str()), ("3", ""));
        assert_eq!(percent_decode("100%"), "100%");
        assert_eq!(percent_decode("a%2"), "a%2");
    }

    #[test]
    fn highlight_markers_become_code_point_offsets() {
        let (plain, spans) = offsets("🔴 \u{2}Spain\u{3} \u{2}votes\u{3}");
        assert_eq!((plain.as_str(), spans), ("🔴 Spain votes", vec![[2, 7], [8, 13]]));
        assert_eq!(estimate_tokens("abcde"), 2);
        assert_eq!(tokenize("Sánchez's sánchez TARIFFS"), ["sánchez", "s", "tariffs"]);
    }

    #[test]
    fn log_timestamps_are_utc_iso() {
        assert_eq!(iso(0), "1970-01-01T00:00:00Z");
        assert_eq!(iso(1_796_128_055), "2026-12-01T12:27:35Z");
        assert_eq!(iso(1_709_251_199), "2024-02-29T23:59:59Z");
    }
}
