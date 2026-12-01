//! Stage 5: one SQLite FTS5 index per set of indexed columns.
//!
//! Arms are physically separate indexes, not weights on one table: in FTS5 a row that matches
//! only in a zero-weight column is still returned, and the document length used by bm25() spans
//! every indexed column. Sharing a table would leak the prose into the control arm.
//!
//! Index files are immutable and content-addressed: `news-<index_id>.sqlite`, where index_id
//! hashes the snapshot, the columns, the tokenizer and the exact inputs of those columns. A
//! build writes a temp file and renames it, so an interrupted build leaves existing indexes intact.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rusqlite::{Connection, params_from_iter};
use serde_json::{Value, json};

use crate::store::{self, Fail, Paths, TOKENIZER, text};

/// What a result card can show, whatever the arm indexes. `keywords` is stored in every index
/// (indexed in the keywords arm, UNINDEXED elsewhere) so a card can display them; an UNINDEXED
/// column has no tokens and cannot change a score.
const STORED: [&str; 4] = ["id", "source", "published_at", "url"];
const INDEXABLE: [&str; 4] = ["title", "summary", "body", "keywords"];
const KEYWORD_SEPARATOR: &str = "\n";
/// Tokenizers an experiment may build with. The default is `store::TOKENIZER`, which every
/// served index uses; the value is pasted into the schema, so only these strings are accepted.
const TOKENIZERS: [&str; 3] = [TOKENIZER, "unicode61 remove_diacritics 2", "trigram remove_diacritics 1"];

struct Rows {
    snapshot_id: String,
    index_id: String,
    rows: Vec<Value>,
}

fn validate(columns: &[String]) -> Result<(), Fail> {
    let known = columns.iter().all(|column| INDEXABLE.contains(&column.as_str()));
    if !known || columns.len() < 2 || columns[0] != "title" || columns[1] != "summary" {
        return Err(Fail::new(format!("columns must start with title,summary and be among {INDEXABLE:?}; got {columns:?}")));
    }
    Ok(())
}

/// Reads what the columns need. Fails with `unavailable` if a needed input is missing.
fn load_rows(paths: &Paths, columns: &[String], tokenizer: &str) -> Result<Rows, Fail> {
    validate(columns)?;
    let (snapshot_id, articles) = store::load_articles(paths)?;
    let mut identity: Vec<String> = vec![snapshot_id.clone(), tokenizer.to_string()];
    identity.extend(columns.iter().cloned());
    let has = |name: &str| columns.iter().any(|column| column == name);

    let keywords = store::read_by_id(&paths.keywords())?;
    if has("keywords") {
        if keywords.is_empty() {
            return Err(Fail::unavailable("no keywords: run `newsearch enrich` (needs Ollama)"));
        }
        identity.push(format!("keywords:{}", store::content_id(&fs::read(paths.keywords())?)));
    } else if !keywords.is_empty() {
        // Not ranked on, but stored for display: the file's content still depends on them.
        identity.push(format!("shown-keywords:{}", store::content_id(&fs::read(paths.keywords())?)));
    }

    let mut bodies = std::collections::BTreeMap::new();
    if has("body") {
        let crawled = store::read_by_id(&paths.crawl())?;
        if crawled.is_empty() {
            return Err(Fail::unavailable("no crawl record: run `newsearch crawl`"));
        }
        for (id, row) in &crawled {
            let Some(expected) = row["body_sha"].as_str() else { continue };
            match store::load_body(paths, id)? {
                Some((blocks, sha)) if sha == expected => {
                    bodies.insert(id.clone(), store::prose(&blocks));
                }
                _ => return Err(Fail::unavailable("the article prose is not in the local cache (it is never committed): run `newsearch crawl`")),
            }
        }
        identity.push(format!("crawl:{}", store::content_id(&fs::read(paths.crawl())?)));
    }

    let rows = articles
        .iter()
        .map(|article| {
            let id = text(article, "id");
            // Everything the model wrote for the article goes in the one `keywords` column, one term per line.
            let written: Vec<&str> = keywords.get(id).map(|row| ["keywords", "aliases", "questions"].iter().filter_map(|list| row[*list].as_array()).flatten().filter_map(Value::as_str).collect()).unwrap_or_default();
            json!({
                "title": text(article, "title"), "summary": text(article, "summary"),
                "id": id, "source": text(article, "source"), "published_at": article["published_at"], "url": text(article, "url"),
                "keywords": written.join(KEYWORD_SEPARATOR),
                "body": bodies.get(id).cloned().unwrap_or_default(),
            })
        })
        .collect();
    let index_id = store::sha256_hex(identity.join("\n").as_bytes())[..12].to_string();
    Ok(Rows { snapshot_id, index_id, rows })
}

fn schema(columns: &[String], tokenizer: &str) -> String {
    // Indexed columns come first, in the arm's order: bm25() weights are positional.
    let mut declared: Vec<String> = columns.to_vec();
    if !columns.iter().any(|column| column == "keywords") {
        declared.push("keywords UNINDEXED".to_string());
    }
    declared.extend(STORED.iter().map(|column| format!("{column} UNINDEXED")));
    format!(
        "CREATE VIRTUAL TABLE articles USING fts5({}, tokenize = '{tokenizer}');
         CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);",
        declared.join(", ")
    )
}

fn index_path(directory: &Path, index_id: &str) -> PathBuf {
    directory.join(format!("news-{index_id}.sqlite"))
}

/// Timed from reading the local inputs to the renamed, queryable file. No network.
fn build_into(loaded: &Rows, columns: &[String], tokenizer: &str, directory: &Path) -> Result<PathBuf, Fail> {
    fs::create_dir_all(directory)?;
    let target = index_path(directory, &loaded.index_id);
    // The temp name is unique to this build. With a shared name, two processes building the same
    // index (a server and an MCP session starting on a fresh clone) renamed each other's
    // half-written file into place: readers saw a malformed database. A published file must
    // never be written again, which is also what lets a server map it into memory.
    let mut tmp = target.as_os_str().to_owned();
    tmp.push(format!(".{}-{:016x}.tmp", std::process::id(), fastrand::u64(..)));
    let tmp = Unpublished(PathBuf::from(tmp));

    let mut stored: Vec<&str> = columns.iter().map(String::as_str).collect();
    if !stored.contains(&"keywords") {
        stored.push("keywords");
    }
    stored.extend(STORED);

    let mut conn = Connection::open(&tmp.0)?;
    conn.execute_batch(&schema(columns, tokenizer))?;
    let transaction = conn.transaction()?;
    {
        // Rows arrive sorted by article id; inserting in that order keeps builds comparable.
        let mut insert = transaction.prepare(&format!("INSERT INTO articles ({}) VALUES ({})", stored.join(", "), vec!["?"; stored.len()].join(", ")))?;
        for row in &loaded.rows {
            insert.execute(params_from_iter(stored.iter().map(|column| row[*column].as_str())))?;
        }
        let mut meta = transaction.prepare("INSERT INTO meta (key, value) VALUES (?, ?)")?;
        for (key, value) in [
            ("snapshot_id", loaded.snapshot_id.clone()),
            ("index_id", loaded.index_id.clone()),
            ("article_count", loaded.rows.len().to_string()),
            ("tokenizer", tokenizer.to_string()),
            ("columns", columns.join(",")),
        ] {
            meta.execute([key, value.as_str()])?;
        }
        transaction.execute("INSERT INTO articles (articles) VALUES ('optimize')", [])?;
    }
    transaction.commit()?;
    conn.close().map_err(|(_, error)| Fail::from(error))?;
    // Atomic, and harmless when another build won the race: both files have the same content.
    fs::rename(&tmp.0, &target)?;
    Ok(target)
}

/// A build's temp file, removed when the build ends: after a failure nothing is left behind,
/// after the rename there is nothing left to remove.
struct Unpublished(PathBuf);

impl Drop for Unpublished {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

pub struct Options {
    pub columns: Vec<String>,
    /// Build into this directory instead of data/index (used to time builds in a scratch directory).
    pub out: Option<PathBuf>,
    /// Do nothing when the index file already exists: `ensure` in Python.
    pub if_missing: bool,
    /// One of TOKENIZERS. Anything but the default is for experiments: servers refuse to open it.
    pub tokenizer: String,
}

pub fn run(paths: &Paths, options: &Options) -> Result<Value, Fail> {
    let started = Instant::now();
    if !TOKENIZERS.contains(&options.tokenizer.as_str()) {
        return Err(Fail::new(format!("tokenizer must be one of {TOKENIZERS:?}; got {:?}", options.tokenizer)));
    }
    let loaded = load_rows(paths, &options.columns, &options.tokenizer)?;
    let directory = options.out.clone().unwrap_or_else(|| paths.index());
    let existing = index_path(&directory, &loaded.index_id);
    let built = !(options.if_missing && existing.exists());
    let target = if built { build_into(&loaded, &options.columns, &options.tokenizer, &directory)? } else { existing };
    let indexed_words: usize = loaded.rows.iter().map(|row| options.columns.iter().map(|column| text(row, column).split_whitespace().count()).sum::<usize>()).sum();
    Ok(json!({
        "index_id": loaded.index_id,
        "snapshot_id": loaded.snapshot_id,
        "path": target.display().to_string(),
        "built": built,
        "article_count": loaded.rows.len(),
        "build_seconds": started.elapsed().as_secs_f64(),
        "size_bytes": fs::metadata(&target)?.len(),
        "indexed_words": indexed_words,
    }))
}
