//! A corpus from an archive: news pages somebody else already crawled, politely, once.
//!
//! Common Crawl's news crawl (CC-NEWS) publishes, every day, the pages it fetched from news
//! sites' feeds and sitemaps, as WARC files of about 1 GB. Reading them asks nothing of a
//! publisher. This stage streams some of those files and keeps, of each page that is an
//! article, what the other stages need: an article line, its extracted text, a crawl line.
//! The raw page is not kept: a line of meta.jsonl says which record of which file it was.
//!
//! What bounds the corpus (every refusal is counted, by reason, in the report):
//!   - a page must be an article, in UTF-8, with a title and at least MIN_BODY_WORDS of text;
//!   - one copy of a story: a text within SIMHASH_MAX_DISTANCE bits of one already kept is a
//!     copy (a wire story run by many papers) and only counted on the one that was kept;
//!   - at most `max_per_host` articles from one site, so that no publisher is the corpus;
//!   - `target` articles, `max_warcs` files.
//!
//! Files are read a few at a time and admitted in the order of their names, so the same files
//! give the same corpus. Progress is saved after each batch: a run can be stopped and resumed.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{self, BufRead, BufReader, Read};
use std::thread;
use std::time::{Duration, Instant};

use flate2::read::{GzDecoder, MultiGzDecoder};
use scraper::{Html, Selector};
use serde_json::{Value, json};

use crate::store::{self, Fail, Paths, text};
use crate::{embed, prune};

pub const DEFAULT_BASE_URL: &str = "https://data.commoncrawl.org";
const COLLECTION: &str = "crawl-data/CC-NEWS";
const USER_AGENT: &str = "newsearch/0.3 (research; reads the CC-NEWS archive)";
const FEED: &str = "cc-news"; // what an article's `feeds` says of where it came from

pub const DEFAULT_MAX_PER_HOST: usize = 200;
const MIN_BODY_WORDS: usize = 150;
/// How many characters of a script written without spaces count as one word, for that minimum.
const UNSPACED_CHARS_PER_WORD: usize = 2;
const SIMHASH_MAX_DISTANCE: u32 = 3;
const SHINGLE_WORDS: usize = 3;
const MAX_PAGE_BYTES: usize = 3_000_000; // as in crawl.rs: a larger page is not an article
const MAX_RECORD_BYTES: usize = 8 * 1024 * 1024; // a WARC record larger than this is skipped unread
const MAX_HEADER_LINE: u64 = 64 * 1024;
/// What one file may decode to. Measured: about four times its gigabyte. Past this, the file is
/// not what it claims to be and the run says so.
const MAX_DECODED_BYTES: u64 = 16 * 1024 * 1024 * 1024;
const ATTEMPTS: u32 = 2; // one retry of a file whose download failed
const READ_TIMEOUT: Duration = Duration::from_secs(60); // a download that stalls this long has failed
const FILE_DEADLINE: Duration = Duration::from_secs(45 * 60);
pub const MAX_WORKERS: usize = 8;
pub const MAX_WARCS_PER_RUN: usize = 64;
const MAX_SOURCE_CHARS: usize = 80;

pub struct Options {
    /// `2026/11`: the months of the archive to read from.
    pub months: Vec<String>,
    pub max_warcs: usize,
    pub target: usize,
    pub max_per_host: usize,
    pub workers: usize,
    pub base_url: String,
    /// Query parameters that name a referrer, not an article. Defined in `ingest.py`, which
    /// passes them: an article has one id whichever stage first saw its URL.
    pub tracking_prefixes: Vec<String>,
    pub tracking_params: Vec<String>,
}

// --- URLs and dates: the same canonical forms as ingest.py ---------------------------------------

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = |b: u8| (b as char).to_digit(16).map(|d| d as u8);
        match bytes[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < bytes.len() && hex(bytes[i + 1]).is_some() && hex(bytes[i + 2]).is_some() => {
                out.push(hex(bytes[i + 1]).expect("checked") * 16 + hex(bytes[i + 2]).expect("checked"));
                i += 2;
            }
            other => out.push(other),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn quote_plus(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'.' | b'-' | b'~' => out.push(byte as char),
            b' ' => out.push('+'),
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}

/// `ingest.canonical_url`: scheme and host in lower case, no fragment, no trailing slash, no
/// query parameter that names a referrer. Returns (canonical URL, host).
pub fn canonical_url(url: &str, options: &Options) -> Option<(String, String)> {
    let url = url.trim();
    let (scheme, rest) = url.split_once("://")?;
    let scheme = scheme.to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return None;
    }
    let rest = rest.split('#').next().unwrap_or("");
    let (location, query) = rest.split_once('?').unwrap_or((rest, ""));
    let (host, path) = match location.find('/') {
        Some(at) => (&location[..at], &location[at..]),
        None => (location, ""),
    };
    if host.is_empty() {
        return None;
    }
    let host = host.to_lowercase();
    let path = path.trim_end_matches('/');
    let kept: Vec<String> = query
        .split('&')
        .filter(|pair| !pair.is_empty())
        .map(|pair| pair.split_once('=').unwrap_or((pair, "")))
        .map(|(key, value)| (percent_decode(key), percent_decode(value)))
        .filter(|(key, _)| {
            let key = key.to_lowercase();
            !options.tracking_prefixes.iter().any(|prefix| key.starts_with(prefix.as_str())) && !options.tracking_params.contains(&key)
        })
        .map(|(key, value)| format!("{}={}", quote_plus(&key), quote_plus(&value)))
        .collect();
    let query = if kept.is_empty() { String::new() } else { format!("?{}", kept.join("&")) };
    Some((format!("{scheme}://{host}{}{query}", if path.is_empty() { "/" } else { path }), host))
}

fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let year_of_era = year.rem_euclid(400);
    let day_of_year = (153 * (month + if month > 2 { -3 } else { 9 }) + 2) / 5 + day - 1;
    era * 146_097 + year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year - 719_468
}

fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let days = days + 719_468;
    let era = days.div_euclid(146_097);
    let day_of_era = days.rem_euclid(146_097);
    let year_of_era = (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted = (5 * day_of_year + 2) / 153;
    let month = if shifted < 10 { shifted + 3 } else { shifted - 9 };
    (year_of_era + era * 400 + i64::from(month <= 2), month, day_of_year - (153 * shifted + 2) / 5 + 1)
}

/// An ISO 8601 date as a page writes it (`2026-11-16T13:30:00+01:00`, `2026-11-16`) in the
/// snapshot's form: UTC, to the second, `Z`. None if it is not one, or not a plausible date.
pub fn utc(date: &str) -> Option<String> {
    let bytes = date.trim().as_bytes();
    let number = |from: usize, len: usize| -> Option<i64> {
        let digits = bytes.get(from..from + len)?;
        digits.iter().all(u8::is_ascii_digit).then(|| digits.iter().fold(0i64, |sum, digit| sum * 10 + i64::from(digit - b'0')))
    };
    let (year, month, day) = (number(0, 4)?, number(5, 2)?, number(8, 2)?);
    if bytes.get(4) != Some(&b'-') || bytes.get(7) != Some(&b'-') || !(1990..=2100).contains(&year) || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let (mut hour, mut minute, mut second, mut at) = (0, 0, 0, 10);
    if matches!(bytes.get(10), Some(b'T' | b't' | b' ')) && bytes.len() >= 16 {
        hour = number(11, 2)?;
        minute = number(14, 2)?;
        at = 16;
        if bytes.get(16) == Some(&b':') {
            second = number(17, 2)?;
            at = 19;
        }
        if bytes.get(at) == Some(&b'.') {
            at += 1;
            while bytes.get(at).is_some_and(u8::is_ascii_digit) {
                at += 1;
            }
        }
    }
    let offset_minutes = match bytes.get(at) {
        Some(sign @ (b'+' | b'-')) => {
            let hours = number(at + 1, 2)?;
            let minutes = if bytes.get(at + 3) == Some(&b':') { number(at + 4, 2)? } else { number(at + 3, 2).unwrap_or(0) };
            (hours * 60 + minutes) * if *sign == b'+' { 1 } else { -1 }
        }
        _ => 0, // `Z`, or no zone: read as UTC
    };
    if hour > 23 || minute > 59 || second > 60 {
        return None;
    }
    let seconds = days_from_civil(year, month, day) * 86_400 + hour * 3600 + minute * 60 + second.min(59) - offset_minutes * 60;
    let (y, m, d) = civil_from_days(seconds.div_euclid(86_400));
    let rest = seconds.rem_euclid(86_400);
    Some(format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rest / 3600, rest % 3600 / 60, rest % 60))
}

// --- one story, one copy ------------------------------------------------------------------------

/// A 64-bit fingerprint of a text: two texts that share most of their runs of words differ in
/// few bits (Charikar's SimHash, over runs of SHINGLE_WORDS words).
pub fn simhash(body: &str) -> u64 {
    let words: Vec<String> = body.split(|c: char| !c.is_alphanumeric()).filter(|word| !word.is_empty()).map(str::to_lowercase).collect();
    let mut weights = [0i32; 64];
    let mut add = |piece: &str| {
        let hash = embed::fnv1a(piece);
        for (bit, weight) in weights.iter_mut().enumerate() {
            *weight += if hash >> bit & 1 == 1 { 1 } else { -1 };
        }
    };
    if words.len() < SHINGLE_WORDS {
        words.iter().for_each(|word| add(word));
    } else {
        words.windows(SHINGLE_WORDS).for_each(|run| add(&run.join(" ")));
    }
    weights.iter().enumerate().fold(0u64, |hash, (bit, weight)| if *weight > 0 { hash | 1 << bit } else { hash })
}

/// The fingerprints kept so far, findable without comparing with each: two fingerprints within
/// 3 bits agree on at least one of their four 16-bit quarters, so only those are compared.
#[derive(Default)]
struct Seen {
    hashes: Vec<u64>,
    quarters: [HashMap<u16, Vec<usize>>; 4],
}

impl Seen {
    fn near(&self, hash: u64) -> Option<usize> {
        (0..4).flat_map(|quarter| self.quarters[quarter].get(&((hash >> (16 * quarter)) as u16)).into_iter().flatten()).copied().find(|kept| (self.hashes[*kept] ^ hash).count_ones() <= SIMHASH_MAX_DISTANCE)
    }
    fn add(&mut self, hash: u64) -> usize {
        let position = self.hashes.len();
        self.hashes.push(hash);
        for quarter in 0..4 {
            self.quarters[quarter].entry((hash >> (16 * quarter)) as u16).or_default().push(position);
        }
        position
    }
}

// --- a page ------------------------------------------------------------------------------------

struct Candidate {
    article: Value,
    crawl: Value,
    meta: Value,
    body_file: Vec<u8>,
    host: String,
    simhash: u64,
}

/// A character of a script written without spaces between words.
fn unspaced(c: char) -> bool {
    matches!(c as u32, 0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0x0E00..=0x0EFF | 0x1000..=0x109F | 0x1780..=0x17FF)
}

fn squeeze(value: &str) -> String {
    value.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// What a page says of itself in its head: `property`, `name` or `itemprop` -> `content`, first wins.
fn declared(document: &Html) -> HashMap<String, String> {
    let selector = Selector::parse("meta[content]").expect("a constant selector");
    let mut found = HashMap::new();
    for meta in document.select(&selector) {
        let element = meta.value();
        for key in ["property", "name", "itemprop"] {
            if let Some(name) = element.attr(key) {
                let content = squeeze(element.attr("content").unwrap_or(""));
                if !content.is_empty() {
                    found.entry(name.to_ascii_lowercase()).or_insert(content);
                }
            }
        }
    }
    found
}

/// `en-GB`, `en_US`, `FR` -> `en`, `en`, `fr`. `und` when the page does not say.
fn language(tag: &str) -> String {
    let primary: String = tag.trim().chars().take_while(char::is_ascii_alphabetic).collect::<String>().to_ascii_lowercase();
    if (2..=3).contains(&primary.len()) { primary } else { "und".to_string() }
}

/// The value of `"datePublished": "..."` in a page's structured data, if any.
fn json_ld_date(html: &str) -> Option<&str> {
    let after = &html[html.find("\"datePublished\"")? + 15..];
    let after = after.trim_start().strip_prefix(':')?.trim_start().strip_prefix('"')?;
    after.split('"').next()
}

/// A page of the archive as an article, or the reason it is not one.
fn candidate(target_uri: &str, record_id: &str, warc_date: &str, file: &str, http: &[u8], options: &Options) -> Result<Candidate, &'static str> {
    let split = http.windows(4).position(|window| window == b"\r\n\r\n").ok_or("not_http")?;
    let head = String::from_utf8_lossy(&http[..split]).to_ascii_lowercase();
    let body = &http[split + 4..];
    if head.lines().next().and_then(|status| status.split_whitespace().nth(1)) != Some("200") {
        return Err("not_200");
    }
    let content_type = head.lines().find_map(|line| line.strip_prefix("content-type:")).unwrap_or("").trim().to_string();
    if !content_type.contains("html") {
        return Err("not_html");
    }
    if body.len() > MAX_PAGE_BYTES {
        return Err("too_large");
    }
    // One decoding, known to be right, or none: a page read in the wrong charset is noise that looks like text.
    if content_type.contains("charset=") && !content_type.contains("utf-8") && !content_type.contains("utf8") {
        return Err("not_utf8");
    }
    let html = std::str::from_utf8(body).map_err(|_| "not_utf8")?;
    let (url, host) = canonical_url(target_uri, options).ok_or("bad_url")?;

    let document = Html::parse_document(html);
    let said = declared(&document);
    let first = |keys: &[&str]| keys.iter().find_map(|key| said.get(*key)).cloned();
    let published = first(&["article:published_time", "datepublished", "date", "dc.date", "parsely-pub-date"]).as_deref().and_then(utc).or_else(|| json_ld_date(html).and_then(utc));
    if said.get("og:type").map(String::as_str) != Some("article") && published.is_none() {
        return Err("not_article"); // a front page, a section, a tag page
    }
    let title = first(&["og:title", "twitter:title"])
        .or_else(|| document.select(&Selector::parse("title").expect("a constant selector")).next().map(|title| squeeze(&title.text().collect::<String>())))
        .filter(|title| !title.is_empty())
        .ok_or("no_title")?;
    let extraction = prune::extract(html);
    let blocks: Vec<Value> = extraction.blocks.iter().map(|block| json!({ "heading": block.heading, "text": block.text })).collect();
    let prose = store::prose(&blocks);
    let words = prose.split_whitespace().count();
    // Chinese, Japanese, Thai and a few others write without spaces: counted in words alone, a
    // long article in one of them is "three words" and would be left out for its script.
    if words + prose.chars().filter(|c| unspaced(*c)).count() / UNSPACED_CHARS_PER_WORD < MIN_BODY_WORDS {
        return Err("too_short");
    }
    let id = store::sha256_hex(url.as_bytes())[..16].to_string();
    let lang = document.root_element().value().attr("lang").map(language).filter(|tag| tag != "und").or_else(|| said.get("og:locale").map(|tag| language(tag))).unwrap_or_else(|| "und".to_string());
    let source = first(&["og:site_name", "application-name"]).filter(|name| name.chars().count() <= MAX_SOURCE_CHARS).unwrap_or_else(|| host.trim_start_matches("www.").to_string());
    let (published_at, date_from) = match published {
        Some(date) => (date, "page"),
        None => (utc(warc_date).ok_or("bad_record")?, "crawl"), // the archive fetches pages as they are published
    };
    let body_file = store::canonical(&json!({ "id": id, "blocks": blocks })).into_bytes();
    let hash = simhash(&prose);
    Ok(Candidate {
        article: json!({ "id": id, "url": url, "source": source, "feeds": [FEED], "title": title, "summary": first(&["og:description", "description", "twitter:description"]).unwrap_or_default(), "published_at": published_at }),
        crawl: json!({ "id": id, "status": "ok", "http_status": 200, "bytes": body.len(), "layer": extraction.layer, "words": words, "truncated": extraction.truncated, "body_sha": store::body_sha(&body_file) }),
        meta: json!({ "id": id, "language": lang, "host": host, "date_from": date_from, "simhash": format!("{hash:016x}"), "copies": 0, "warc": file, "record": record_id, "fetched_at": warc_date }),
        body_file,
        host,
        simhash: hash,
    })
}

// --- a file of the archive ----------------------------------------------------------------------

fn bounded_line(reader: &mut impl BufRead) -> io::Result<Vec<u8>> {
    let mut line = Vec::new();
    reader.by_ref().take(MAX_HEADER_LINE).read_until(b'\n', &mut line)?;
    if line.len() as u64 == MAX_HEADER_LINE && !line.ends_with(b"\n") {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "a header line longer than a header line can be"));
    }
    Ok(line)
}

/// The next WARC record: its headers (names in lower case) and its block. The block is empty
/// when it was too large to be worth reading; `None` at the end of the file.
fn next_record(reader: &mut impl BufRead) -> io::Result<Option<(HashMap<String, String>, Vec<u8>)>> {
    let mut line = bounded_line(reader)?;
    while !line.is_empty() && line.iter().all(u8::is_ascii_whitespace) {
        line = bounded_line(reader)?;
    }
    if line.is_empty() {
        return Ok(None);
    }
    if !line.starts_with(b"WARC/") {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a WARC record"));
    }
    let mut headers = HashMap::new();
    loop {
        let line = bounded_line(reader)?;
        let line = String::from_utf8_lossy(&line);
        let Some((name, value)) = line.trim_end().split_once(':') else { break };
        headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
    }
    let length: usize = headers.get("content-length").and_then(|value| value.parse().ok()).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "a record without a length"))?;
    if length > MAX_RECORD_BYTES {
        io::copy(&mut reader.by_ref().take(length as u64), &mut io::sink())?;
        return Ok(Some((headers, Vec::new())));
    }
    let mut block = vec![0; length];
    reader.read_exact(&mut block)?;
    Ok(Some((headers, block)))
}

struct FileRead {
    candidates: Vec<Candidate>,
    refused: BTreeMap<&'static str, u64>,
    responses: u64,
    decoded_bytes: u64,
}

fn read_file(agent: &ureq::Agent, file: &str, options: &Options) -> Result<FileRead, String> {
    let deadline = Instant::now() + FILE_DEADLINE;
    let response = agent.get(&format!("{}/{file}", options.base_url)).call().map_err(|error| format!("download: {error}"))?;
    let mut reader = BufReader::with_capacity(1 << 20, MultiGzDecoder::new(response.into_reader()));
    let mut read = FileRead { candidates: Vec::new(), refused: BTreeMap::new(), responses: 0, decoded_bytes: 0 };
    while let Some((headers, block)) = next_record(&mut reader).map_err(|error| format!("after {} responses: {error}", read.responses))? {
        read.decoded_bytes += block.len() as u64;
        if read.decoded_bytes > MAX_DECODED_BYTES || Instant::now() > deadline {
            return Err(format!("stopped after {} responses: the file is larger or slower than any file of the archive", read.responses));
        }
        if headers.get("warc-type").map(String::as_str) != Some("response") {
            continue;
        }
        read.responses += 1;
        let header = |name: &str| headers.get(name).map(String::as_str).unwrap_or("");
        let found = if block.is_empty() { Err("too_large") } else { candidate(header("warc-target-uri"), header("warc-record-id"), header("warc-date"), file, &block, options) };
        match found {
            Ok(candidate) => read.candidates.push(candidate),
            Err(reason) => *read.refused.entry(reason).or_default() += 1,
        }
    }
    Ok(read)
}

fn read_file_with_retry(file: &str, options: &Options) -> Result<FileRead, String> {
    let agent = ureq::AgentBuilder::new().user_agent(USER_AGENT).timeout_connect(READ_TIMEOUT).timeout_read(READ_TIMEOUT).build();
    let mut last = String::new();
    for _ in 0..ATTEMPTS {
        match read_file(&agent, file, options) {
            Ok(read) => return Ok(read),
            Err(error) => last = error,
        }
    }
    Err(last)
}

/// The files of a month, as the archive lists them.
fn list_month(month: &str, options: &Options) -> Result<Vec<String>, Fail> {
    let url = format!("{}/{COLLECTION}/{month}/warc.paths.gz", options.base_url);
    let agent = ureq::AgentBuilder::new().user_agent(USER_AGENT).timeout(READ_TIMEOUT).build();
    let response = agent.get(&url).call().map_err(|error| Fail::new(format!("cannot list {url}: {error}")))?;
    let mut listing = String::new();
    GzDecoder::new(response.into_reader().take(16 * 1024 * 1024)).read_to_string(&mut listing).map_err(|error| Fail::new(format!("cannot read {url}: {error}")))?;
    Ok(listing.lines().map(str::trim).filter(|line| line.ends_with(".warc.gz")).map(str::to_string).collect())
}

/// `count` items taken at regular steps: across the days and hours of the months asked for,
/// not the first days of the first one.
fn spread(items: &[String], count: usize) -> Vec<String> {
    if items.len() <= count {
        return items.to_vec();
    }
    (0..count).map(|position| items[position * items.len() / count].clone()).collect()
}

// --- the stage ---------------------------------------------------------------------------------

fn count(map: &mut BTreeMap<String, u64>, key: &str, by: u64) {
    *map.entry(key.to_string()).or_default() += by;
}

pub fn run(paths: &Paths, options: &Options) -> Result<Value, Fail> {
    let started = Instant::now();
    if options.months.is_empty() || !(1..=MAX_WARCS_PER_RUN).contains(&options.max_warcs) || !(1..=MAX_WORKERS).contains(&options.workers) || options.target == 0 || options.max_per_host == 0 {
        return Err(Fail::new(format!("harvest needs --months, 1 to {MAX_WARCS_PER_RUN} files (--max-warcs), 1 to {MAX_WORKERS} workers, a --target and a --max-per-host above zero")));
    }

    // What an earlier run left: the corpus so far, and which files it came from.
    let mut articles: BTreeMap<String, Value> = store::read_by_id(&paths.articles())?;
    let mut crawl: BTreeMap<String, Value> = store::read_by_id(&paths.crawl())?;
    let mut meta: BTreeMap<String, Value> = store::read_by_id(&paths.article_meta())?;
    let mut state: Value = match fs::read(paths.harvest_state()) {
        Ok(data) => serde_json::from_slice(&data)?,
        Err(_) => json!({ "files": {}, "refused": {}, "responses": 0, "decoded_bytes": 0 }),
    };
    if !articles.is_empty() && articles.len() != meta.len() {
        return Err(Fail::new("this corpus was not made by `harvest` (its articles have no meta.jsonl line): harvest into a root of its own"));
    }
    let mut seen = Seen::default();
    let mut kept_ids: Vec<String> = Vec::new(); // position in `seen` -> article id
    let mut per_host: HashMap<String, usize> = HashMap::new();
    for (id, row) in &meta {
        seen.add(u64::from_str_radix(text(row, "simhash"), 16).map_err(|_| Fail::new(format!("meta.jsonl: bad fingerprint for {id}")))?);
        kept_ids.push(id.clone());
        *per_host.entry(text(row, "host").to_string()).or_default() += 1;
    }

    let mut listed: Vec<String> = Vec::new();
    for month in &options.months {
        listed.extend(list_month(month, options)?);
    }
    listed.sort();
    listed.dedup();
    let done = |file: &String| state["files"].get(file).is_some_and(|entry| entry["error"].is_null());
    let remaining: Vec<String> = listed.iter().filter(|file| !done(file)).cloned().collect();
    let picked = spread(&remaining, options.max_warcs);

    let mut refused: BTreeMap<String, u64> = state["refused"].as_object().map(|map| map.iter().map(|(reason, n)| (reason.clone(), n.as_u64().unwrap_or(0))).collect()).unwrap_or_default();
    let (mut responses, mut decoded_bytes) = (state["responses"].as_u64().unwrap_or(0), state["decoded_bytes"].as_u64().unwrap_or(0));
    let (mut files_read, mut files_failed, mut admitted_this_run) = (0u64, Vec::new(), 0u64);
    fs::create_dir_all(paths.bodies())?;

    for batch in picked.chunks(options.workers) {
        if articles.len() >= options.target {
            break;
        }
        // Downloading and extracting are done side by side; admitting is done in the order of the file names.
        let reads: Vec<Result<FileRead, String>> = thread::scope(|scope| {
            let workers: Vec<_> = batch.iter().map(|file| scope.spawn(move || read_file_with_retry(file, options))).collect();
            workers.into_iter().map(|worker| worker.join().expect("harvest worker panicked")).collect()
        });
        for (file, read) in batch.iter().zip(reads) {
            let read = match read {
                Ok(read) => read,
                Err(error) => {
                    // Nothing of a file that failed is kept: half a file would make the corpus depend on where the network broke.
                    state["files"][file] = json!({ "error": error });
                    files_failed.push(file.clone());
                    continue;
                }
            };
            files_read += 1;
            responses += read.responses;
            decoded_bytes += read.decoded_bytes;
            for (reason, n) in &read.refused {
                count(&mut refused, reason, *n);
            }
            let mut admitted = 0u64;
            for candidate in read.candidates {
                let id = text(&candidate.article, "id").to_string();
                let reason = if articles.len() >= options.target {
                    Some("over_target")
                } else if articles.contains_key(&id) {
                    Some("same_url")
                } else if let Some(original) = seen.near(candidate.simhash) {
                    let copies = meta[&kept_ids[original]]["copies"].as_u64().unwrap_or(0) + 1;
                    meta.get_mut(&kept_ids[original]).expect("a kept article has a meta line")["copies"] = json!(copies);
                    Some("copy_of_a_kept_story")
                } else if per_host.get(&candidate.host).copied().unwrap_or(0) >= options.max_per_host {
                    Some("host_full")
                } else {
                    None
                };
                if let Some(reason) = reason {
                    count(&mut refused, reason, 1);
                    continue;
                }
                store::write_atomic(&paths.body(&id), &candidate.body_file)?;
                seen.add(candidate.simhash);
                kept_ids.push(id.clone());
                *per_host.entry(candidate.host).or_default() += 1;
                articles.insert(id.clone(), candidate.article);
                crawl.insert(id.clone(), candidate.crawl);
                meta.insert(id, candidate.meta);
                admitted += 1;
            }
            admitted_this_run += admitted;
            state["files"][file] = json!({ "error": null, "responses": read.responses, "admitted": admitted });
        }
        // After each batch, everything on disk agrees: a run stopped here resumes from here.
        store::write_atomic(&paths.articles(), &store::jsonl(&articles.values().cloned().collect::<Vec<_>>()))?;
        store::write_atomic(&paths.crawl(), &store::jsonl(&crawl.values().cloned().collect::<Vec<_>>()))?;
        store::write_atomic(&paths.article_meta(), &store::jsonl(&meta.values().cloned().collect::<Vec<_>>()))?;
        state["refused"] = json!(refused);
        state["responses"] = json!(responses);
        state["decoded_bytes"] = json!(decoded_bytes);
        store::write_atomic(&paths.harvest_state(), (serde_json::to_string_pretty(&state)? + "\n").as_bytes())?;
    }

    let mut languages: BTreeMap<String, u64> = BTreeMap::new();
    for row in meta.values() {
        count(&mut languages, text(row, "language"), 1);
    }
    let largest_host = per_host.values().copied().max().unwrap_or(0);
    let snapshot_id = if articles.is_empty() { None } else { Some(store::content_id(&fs::read(paths.articles())?)) };
    Ok(json!({
        "snapshot_id": snapshot_id, "articles": articles.len(), "admitted_this_run": admitted_this_run, "target": options.target, "target_reached": articles.len() >= options.target,
        "files": { "listed": listed.len(), "read_this_run": files_read, "failed_this_run": files_failed, "read_in_all": state["files"].as_object().map_or(0, |files| files.values().filter(|entry| entry["error"].is_null()).count()) },
        "responses": responses, "decoded_bytes": decoded_bytes,
        // Every page that did not become an article, by reason, since the first run on this corpus.
        "refused": refused,
        "coverage": {
            "hosts": per_host.len(), "languages": languages.len(), "by_language": languages,
            "largest_host_share": if articles.is_empty() { 0.0 } else { largest_host as f64 / articles.len() as f64 },
            "copies_folded": meta.values().map(|row| row["copies"].as_u64().unwrap_or(0)).sum::<u64>(),
        },
        "bounds": { "min_body_words": MIN_BODY_WORDS, "max_per_host": options.max_per_host, "simhash_max_distance": SIMHASH_MAX_DISTANCE, "max_warcs": options.max_warcs, "max_page_bytes": MAX_PAGE_BYTES },
        "months": options.months, "base_url": options.base_url, "wall_s": started.elapsed().as_secs_f64(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options() -> Options {
        Options { months: vec!["2026/11".into()], max_warcs: 1, target: 10, max_per_host: 5, workers: 1, base_url: String::new(),
                  tracking_prefixes: vec!["utm_".into(), "at_".into()], tracking_params: vec!["ref".into(), "fbclid".into()] }
    }

    #[test]
    fn urls_are_canonical_the_way_the_feed_reader_makes_them() {
        let canonical = |url: &str| canonical_url(url, &options()).map(|(url, _)| url);
        assert_eq!(canonical("HTTPS://News.Example/World/Story/?utm_source=rss&id=7&REF=home#top").as_deref(), Some("https://news.example/World/Story?id=7"));
        assert_eq!(canonical("https://a.example").as_deref(), Some("https://a.example/"));
        assert_eq!(canonical("https://a.example/?q=caf%C3%A9+au+lait&b&=x").as_deref(), Some("https://a.example/?q=caf%C3%A9+au+lait&b=&=x"));
        assert_eq!(canonical("https://a.example/x?at_medium=RSS").as_deref(), Some("https://a.example/x"));
        assert!(canonical("ftp://a.example/x").is_none() && canonical("not a url").is_none() && canonical("https:///x").is_none());
    }

    #[test]
    fn dates_become_utc_seconds_and_nonsense_is_refused() {
        assert_eq!(utc("2026-11-16T13:30:00+01:00").as_deref(), Some("2026-11-16T12:30:00Z"));
        assert_eq!(utc("2026-11-16T00:30:15.250-0500").as_deref(), Some("2026-11-16T05:30:15Z"));
        assert_eq!(utc("2026-03-01T00:10Z").as_deref(), Some("2026-03-01T00:10:00Z"));
        assert_eq!(utc("2024-02-29 23:59:59+02:00").as_deref(), Some("2024-02-29T21:59:59Z"));
        assert_eq!(utc("2026-01-01T00:30:00+05:30").as_deref(), Some("2025-12-31T19:00:00Z"));
        assert_eq!(utc("2026-11-16").as_deref(), Some("2026-11-16T00:00:00Z"));
        assert!(utc("16 November 2026").is_none() && utc("2026-13-01").is_none() && utc("0001-01-01T00:00:00Z").is_none() && utc("").is_none());
    }

    #[test]
    fn a_copy_of_a_story_is_found_among_many_and_another_story_is_not() {
        let story: String = (0..300).map(|i| format!("word{} ", i * 7 % 211)).collect();
        let copy = format!("By our correspondent. {story} Read more on our site.");
        let other: String = (0..300).map(|i| format!("term{} ", i * 11 % 197)).collect();
        assert!((simhash(&story) ^ simhash(&copy)).count_ones() <= SIMHASH_MAX_DISTANCE && (simhash(&story) ^ simhash(&other)).count_ones() > SIMHASH_MAX_DISTANCE);
        let mut seen = Seen::default();
        for i in 0..2000u64 {
            seen.add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        }
        let kept = seen.add(simhash(&story));
        assert_eq!(seen.near(simhash(&copy)), Some(kept));
        assert_eq!(seen.near(simhash(&story) ^ 0b111), Some(kept)); // three bits away, in one quarter
        assert_eq!(seen.near(simhash(&story) ^ 0x0001_0001_0001_0001), None); // four bits away, one in each quarter: another text
        assert_eq!(language("en-GB"), "en");
        assert!(language("FR_fr") == "fr" && language("x") == "und" && language("") == "und");
    }

    #[test]
    fn records_are_read_one_after_another_and_a_broken_file_is_an_error() {
        let record = |kind: &str, block: &str| format!("WARC/1.0\r\nWARC-Type: {kind}\r\nContent-Length: {}\r\n\r\n{block}\r\n\r\n", block.len());
        let data = format!("{}{}", record("warcinfo", "about"), record("response", "HTTP/1.1 200 OK\r\n\r\nhello"));
        let mut reader = BufReader::new(data.as_bytes());
        let (first, block) = next_record(&mut reader).unwrap().unwrap();
        assert!(first["warc-type"] == "warcinfo" && block == b"about");
        let (second, block) = next_record(&mut reader).unwrap().unwrap();
        assert!(second["warc-type"] == "response" && block.ends_with(b"hello") && next_record(&mut reader).unwrap().is_none());
        assert!(next_record(&mut BufReader::new(&b"<html>not an archive</html>"[..])).is_err());
        assert!(next_record(&mut BufReader::new(&b"WARC/1.0\r\nContent-Length: 50\r\n\r\nshort"[..])).is_err());
        assert_eq!(spread(&(0..10).map(|i| i.to_string()).collect::<Vec<_>>(), 3), vec!["0", "3", "6"]);
    }
}
