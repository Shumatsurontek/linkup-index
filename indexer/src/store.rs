//! Files shared by every stage: where they live, how they are hashed and how they are written.
//!
//! The layout is the one in `src/newsearch/config.py` (`Paths`). A stage reads the committed
//! snapshot and the previous stages' outputs, and writes its own; nothing else is shared.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};

/// Shared by every arm. Must equal `config.TOKENIZER`; the Python reader asserts it on open.
pub const TOKENIZER: &str = "porter unicode61 remove_diacritics 2";

/// What went wrong, and how the caller should treat it.
#[derive(Debug)]
pub struct Fail {
    /// 1 = failure, 3 = an arm's inputs are not on this machine (Python: `ArmUnavailable`).
    pub code: i32,
    pub message: String,
}

impl Fail {
    pub fn new(message: impl Into<String>) -> Self {
        Fail { code: 1, message: message.into() }
    }
    pub fn unavailable(message: impl Into<String>) -> Self {
        Fail { code: 3, message: message.into() }
    }
}

impl From<io::Error> for Fail {
    fn from(error: io::Error) -> Self {
        Fail::new(format!("io: {error}"))
    }
}
impl From<serde_json::Error> for Fail {
    fn from(error: serde_json::Error) -> Self {
        Fail::new(format!("json: {error}"))
    }
}
impl From<rusqlite::Error> for Fail {
    fn from(error: rusqlite::Error) -> Self {
        Fail::new(format!("sqlite: {error}"))
    }
}

pub struct Paths {
    pub root: PathBuf,
}

impl Paths {
    // Committed: the frozen corpus and what the indexing stages derived from it.
    pub fn articles(&self) -> PathBuf {
        self.root.join("data/snapshot/articles.jsonl")
    }
    pub fn crawl(&self) -> PathBuf {
        self.root.join("data/snapshot/crawl.jsonl")
    }
    pub fn keywords(&self) -> PathBuf {
        self.root.join("data/snapshot/keywords.jsonl")
    }
    /// One line per article of a corpus harvested from an archive: language, provenance, fingerprint.
    pub fn article_meta(&self) -> PathBuf {
        self.root.join("data/snapshot/meta.jsonl")
    }
    /// Which files of the archive were read, and every refusal counted since the first run.
    pub fn harvest_state(&self) -> PathBuf {
        self.root.join("data/snapshot/harvest.json")
    }
    /// One line per host: what its robots.txt answered and which articles it holds back.
    pub fn robots(&self) -> PathBuf {
        self.root.join("data/snapshot/robots.jsonl")
    }
    // Local caches, gitignored: publishers' full text is never redistributed.
    pub fn pages(&self) -> PathBuf {
        self.root.join("data/pages")
    }
    pub fn bodies(&self) -> PathBuf {
        self.root.join("data/bodies")
    }
    pub fn index(&self) -> PathBuf {
        self.root.join("data/index")
    }
    pub fn page(&self, id: &str) -> PathBuf {
        self.pages().join(format!("{id}.html.gz"))
    }
    pub fn body(&self, id: &str) -> PathBuf {
        self.bodies().join(format!("{id}.json"))
    }
    pub fn fetch_log(&self) -> PathBuf {
        self.pages().join("_fetch.json")
    }
    // The topic map: one line per article (cluster, position), and how the clusters were made. Committed.
    pub fn map_points(&self) -> PathBuf {
        self.root.join("data/snapshot/map.jsonl")
    }
    pub fn map_meta(&self) -> PathBuf {
        self.root.join("data/snapshot/map.json")
    }
    // Vectors and what is derived from them on this machine: a local cache, gitignored.
    pub fn embeddings(&self) -> PathBuf {
        self.root.join("data/embeddings")
    }
    /// One line per article: its vector for one source (`embed::slug`).
    pub fn vectors(&self, slug: &str) -> PathBuf {
        self.embeddings().join(format!("{slug}.vec"))
    }
    pub fn neighbours(&self, slug: &str) -> PathBuf {
        self.embeddings().join(format!("{slug}.neighbours.jsonl"))
    }
    pub fn embedding_inputs(&self) -> PathBuf {
        self.embeddings().join("inputs.jsonl")
    }
    pub fn lexical_model(&self) -> PathBuf {
        self.embeddings().join("lexical.model.json")
    }
    /// What `map --assign` needs to place a new article without moving the others.
    pub fn map_state(&self) -> PathBuf {
        self.embeddings().join("map-state.json")
    }
}

pub fn sha256_hex(data: &[u8]) -> String {
    let mut hex = String::with_capacity(64);
    for byte in Sha256::digest(data) {
        write!(hex, "{byte:02x}").expect("writing to a String cannot fail");
    }
    hex
}

/// The id of a file's content: what `snapshot.content_id` computes in Python.
pub fn content_id(data: &[u8]) -> String {
    sha256_hex(data)[..12].to_string()
}

/// Readers see the old file or the new one, never a partial write.
pub fn write_atomic(path: &Path, data: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    fs::write(&tmp, data)?;
    fs::rename(&tmp, path)
}

/// Compact JSON with sorted keys: the same value always serializes to the same bytes,
/// whatever map implementation serde_json was built with.
pub fn canonical(value: &Value) -> String {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let fields: Vec<String> = keys.iter().map(|key| format!("{}:{}", Value::String((*key).clone()), canonical(&map[*key]))).collect();
            format!("{{{}}}", fields.join(","))
        }
        Value::Array(items) => format!("[{}]", items.iter().map(canonical).collect::<Vec<_>>().join(",")),
        other => other.to_string(),
    }
}

pub fn jsonl(rows: &[Value]) -> Vec<u8> {
    let mut out = String::new();
    for row in rows {
        out.push_str(&canonical(row));
        out.push('\n');
    }
    out.into_bytes()
}

pub fn read_jsonl(path: &Path) -> Result<Vec<Value>, Fail> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let text = fs::read_to_string(path)?;
    text.lines().filter(|line| !line.trim().is_empty()).map(|line| serde_json::from_str(line).map_err(Fail::from)).collect()
}

/// A JSONL file of rows carrying an `id` (crawl.jsonl, keywords.jsonl). Empty if absent.
pub fn read_by_id(path: &Path) -> Result<BTreeMap<String, Value>, Fail> {
    Ok(read_jsonl(path)?.into_iter().map(|row| (text(&row, "id").to_string(), row)).collect())
}

/// Returns (snapshot_id, articles sorted by id).
pub fn load_articles(paths: &Paths) -> Result<(String, Vec<Value>), Fail> {
    let data = fs::read(paths.articles()).map_err(|error| Fail::new(format!("cannot read {}: {error}", paths.articles().display())))?;
    let articles = String::from_utf8_lossy(&data).lines().map(|line| serde_json::from_str(line).map_err(Fail::from)).collect::<Result<Vec<Value>, Fail>>()?;
    Ok((content_id(&data), articles))
}

/// A string field of a JSON row; empty if missing or null.
pub fn text<'a>(row: &'a Value, key: &str) -> &'a str {
    row.get(key).and_then(Value::as_str).unwrap_or("")
}

/// The text of a pruned body, as indexed and as shown to the model: its paragraphs, one per line.
pub fn prose(blocks: &[Value]) -> String {
    blocks.iter().map(|block| text(block, "text")).collect::<Vec<_>>().join("\n")
}

/// The pruned blocks of one article, with the hash that pins them, if the body is in the cache.
pub fn load_body(paths: &Paths, id: &str) -> Result<Option<(Vec<Value>, String)>, Fail> {
    let path = paths.body(id);
    if !path.exists() {
        return Ok(None);
    }
    let data = fs::read(&path)?;
    let body: Value = serde_json::from_slice(&data)?;
    let blocks = body.get("blocks").and_then(Value::as_array).cloned().unwrap_or_default();
    Ok(Some((blocks, body_sha(&data))))
}

/// A body is pinned by the hash of its file, so no reader has to re-serialize it to check it.
pub fn body_sha(file: &[u8]) -> String {
    sha256_hex(file)[..16].to_string()
}
