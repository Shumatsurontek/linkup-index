//! One vector per article, from its title and feed summary: what the topic map is built on.
//!
//! The text is the same for every source, and it is what a feed gives at once: no crawl is
//! needed, so a corpus can be mapped as soon as it is ingested.
//!
//!     lexical         no model. Words and their 4-letter pieces, hashed into a fixed number
//!                     of dimensions and weighted by rarity. The control of `map-bench`.
//!     ollama:bge-m3   a multilingual text embedding model, served by Ollama.
//!     external:NAME   vectors another program wrote in this stage's format, from the inputs
//!                     this stage exports (`--inputs`). Read here, never produced here.
//!
//! Vectors are a local cache (data/embeddings/, gitignored), keyed by the exact text and the
//! exact source. Only what is derived from them is committed (data/snapshot/map.jsonl).
//!
//! One file per source, written whole and renamed: a line per article (what was embedded, or
//! why it could not be), then the vectors as 32-bit floats. As JSON, 100,000 vectors are most of
//! a gigabyte to parse; as floats they are read as they lie.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::enrich;
use crate::store::{self, Fail, Paths, text};

/// The sources this stage can produce. Like `index.rs` `TOKENIZERS`: a closed list, so that a
/// typo is refused instead of becoming a new cache nobody compares.
pub const SOURCES: [&str; 2] = ["lexical", "ollama:bge-m3"];
const OLLAMA_MODELS: [(&str, &str); 1] = [("ollama:bge-m3", "bge-m3:latest")];
pub const EXTERNAL_PREFIX: &str = "external:";

// --- lexical: every parameter that shapes a vector is named, and is part of the model's digest
const LEXICAL_VERSION: &str = "lex-v1";
const LEXICAL_DIMS: usize = 1024;
/// A word also counts through its 4-letter pieces, so that "elections" and "electoral", or a
/// French plural, land near each other without a stemmer per language.
const LEXICAL_NGRAM: usize = 4;

// --- Ollama: every budget is sent on each call; a default changing upstream must not move a vector
const EMBED_BATCH: usize = 32;
const NUM_CTX: u64 = 2048;
const KEEP_ALIVE: &str = "5m";
const ATTEMPTS: u32 = 2; // one retry on a failed batch, then its articles are recorded as failed

/// A title and a feed summary. A feed that puts a whole article in its description is recorded
/// as a failed article, not cut: half a text would be embedded as if it were the text.
const MAX_TEXT_CHARS: usize = 4000;

pub struct Options {
    pub source: String,
    pub ollama_url: String,
    pub timeout: Duration,
    /// lexical: recompute word rarity from the current corpus instead of reusing the fitted one.
    pub refit: bool,
    /// Write the texts, with the hash that pins each, for a program that embeds them elsewhere.
    pub inputs: bool,
    /// Embed these texts (JSONL of `id`, `text`) instead of the articles: questions, to see
    /// which articles the source puts them next to. Kept apart from the articles' vectors.
    pub texts: Option<PathBuf>,
}

impl Options {
    pub fn new(source: String) -> Self {
        Options { source, ollama_url: "http://localhost:11434".to_string(), timeout: Duration::from_secs(120), refit: false, inputs: false, texts: None }
    }
}

/// `ollama:bge-m3` -> `ollama-bge-m3`: the source as a file name.
pub fn slug(source: &str) -> String {
    source.replace(':', "-")
}

/// What is embedded for an article, and the hash that pins it.
pub fn article_text(article: &Value) -> (String, String) {
    let body = format!("{}\n{}", text(article, "title"), text(article, "summary")).trim().to_string();
    let sha = store::sha256_hex(body.as_bytes())[..16].to_string();
    (body, sha)
}

fn normalised(vector: Vec<f64>) -> Option<Vec<f64>> {
    let norm = vector.iter().map(|x| x * x).sum::<f64>().sqrt();
    (norm > 0.0 && norm.is_finite()).then(|| vector.iter().map(|x| x / norm).collect())
}

// --- lexical ---------------------------------------------------------------------------------

/// FNV-1a, 64 bits: the same bucket for the same piece on every machine and every run.
pub fn fnv1a(piece: &str) -> u64 {
    piece.bytes().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3))
}

/// The pieces of a text: each word, and the 4-letter windows of the longer ones.
fn pieces(body: &str) -> Vec<String> {
    let mut out = Vec::new();
    for word in body.split(|c: char| !c.is_alphanumeric()).filter(|word| !word.is_empty()).map(str::to_lowercase) {
        let letters: Vec<char> = word.chars().collect();
        if letters.len() > LEXICAL_NGRAM {
            out.extend(letters.windows(LEXICAL_NGRAM).map(|window| format!("#{}", window.iter().collect::<String>())));
        }
        out.push(word);
    }
    out
}

/// (bucket, sign) of a piece: the sign halves the damage of two pieces sharing a bucket.
fn bucket(piece: &str) -> (usize, f64) {
    let hash = fnv1a(piece);
    ((hash % LEXICAL_DIMS as u64) as usize, if hash >> 63 == 0 { 1.0 } else { -1.0 })
}

/// How rare each bucket is in the corpus it was fitted on. This is the lexical "model": it is
/// kept, so that an article added later is embedded against the same rarities as the others.
fn lexical_fit(texts: &[String]) -> Value {
    let mut documents = vec![0u64; LEXICAL_DIMS];
    for body in texts {
        let seen: HashSet<usize> = pieces(body).iter().map(|piece| bucket(piece).0).collect();
        for index in seen {
            documents[index] += 1;
        }
    }
    let total = texts.len() as f64;
    let idf: Vec<f64> = documents.iter().map(|count| ((total + 1.0) / (*count as f64 + 1.0)).ln() + 1.0).collect();
    json!({ "version": LEXICAL_VERSION, "dims": LEXICAL_DIMS, "ngram": LEXICAL_NGRAM, "documents": texts.len(), "idf": idf })
}

fn lexical_vector(model: &Value, body: &str) -> Option<Vec<f64>> {
    let idf = model["idf"].as_array()?;
    let mut counts: BTreeMap<(usize, bool), f64> = BTreeMap::new();
    for piece in pieces(body) {
        let (index, sign) = bucket(&piece);
        *counts.entry((index, sign > 0.0)).or_default() += 1.0;
    }
    let mut vector = vec![0.0; LEXICAL_DIMS];
    for ((index, positive), count) in counts {
        // Sub-linear in the count: a word said five times is not five times the topic.
        vector[index] += (if positive { 1.0 } else { -1.0 }) * (1.0 + count.ln()) * idf[index].as_f64()?;
    }
    normalised(vector)
}

// --- Ollama -----------------------------------------------------------------------------------

/// One batch of texts -> one vector each, or why not.
fn ollama_batch(agent: &ureq::Agent, options: &Options, model: &str, texts: &[&str]) -> Result<(Vec<Vec<f64>>, u64), String> {
    // truncate=false: a text longer than the context is an error from Ollama, not a silently shorter text.
    let request = json!({ "model": model, "input": texts, "truncate": false, "keep_alive": KEEP_ALIVE, "options": { "num_ctx": NUM_CTX } }).to_string();
    let mut last_error = "no attempt".to_string();
    for _ in 0..ATTEMPTS {
        let attempt = || -> Result<(Vec<Vec<f64>>, u64), String> {
            let response = agent.post(&format!("{}/api/embed", options.ollama_url)).set("Content-Type", "application/json").send_string(&request).map_err(|error| match error {
                ureq::Error::Status(code, response) => format!("HTTP {code}: {}", response.into_string().unwrap_or_default()),
                other => format!("http: {other}"),
            })?;
            let body: Value = serde_json::from_str(&response.into_string().map_err(|error| format!("read: {error}"))?).map_err(|error| format!("response is not JSON: {error}"))?;
            let vectors: Vec<Vec<f64>> = body["embeddings"].as_array().ok_or("no embeddings in the answer")?.iter().map(|vector| vector.as_array().map(|values| values.iter().filter_map(Value::as_f64).collect()).unwrap_or_default()).collect();
            if vectors.len() != texts.len() {
                return Err(format!("{} vectors for {} texts", vectors.len(), texts.len()));
            }
            Ok((vectors, body["prompt_eval_count"].as_u64().unwrap_or(0)))
        };
        match attempt() {
            Ok(done) => return Ok(done),
            Err(error) => last_error = error.chars().take(200).collect(),
        }
    }
    Err(last_error)
}

// --- the stage --------------------------------------------------------------------------------

const MAGIC: &[u8; 8] = b"NSVEC001";

/// The vectors of one source as they are on disk: a line per text, by id, and the matrix those
/// lines point into (`row` is a line's row in it; null when the text has no vector).
pub struct Cache {
    pub rows: BTreeMap<String, Value>,
    pub matrix: Vec<f32>,
    pub dims: usize,
}

impl Cache {
    pub fn vector(&self, row: &Value) -> Option<&[f32]> {
        let at = row["row"].as_u64()? as usize * self.dims;
        self.matrix.get(at..at + self.dims)
    }
}

/// Reads a source's file. Empty if there is none; an error if it is not what this stage writes.
pub fn read_cache(path: &Path) -> Result<Cache, Fail> {
    let Ok(data) = fs::read(path) else { return Ok(Cache { rows: BTreeMap::new(), matrix: Vec::new(), dims: 0 }) };
    let broken = || Fail::new(format!("{} is not a vector file of this version: delete it and embed again", path.display()));
    if data.len() < 24 || &data[..8] != MAGIC {
        return Err(broken());
    }
    let number = |at: usize| u64::from_le_bytes(data[at..at + 8].try_into().expect("eight bytes")) as usize;
    let (index_len, dims) = (number(8), number(16));
    let index = data.get(24..24 + index_len).ok_or_else(broken)?;
    let floats = &data[24 + index_len..];
    if floats.len() % 4 != 0 || (dims > 0 && floats.len() % (4 * dims) != 0) {
        return Err(broken());
    }
    let mut rows = BTreeMap::new();
    for line in String::from_utf8_lossy(index).lines().filter(|line| !line.is_empty()) {
        let row: Value = serde_json::from_str(line)?;
        rows.insert(text(&row, "id").to_string(), row);
    }
    Ok(Cache { rows, matrix: floats.chunks_exact(4).map(|bytes| f32::from_le_bytes(bytes.try_into().expect("four bytes"))).collect(), dims })
}

/// Writes a source's file: the lines in id order, each given its row in the matrix. Returns the file's id.
fn write_cache(path: &Path, entries: BTreeMap<String, (Value, Option<Vec<f32>>)>) -> Result<(String, Option<usize>), Fail> {
    let dims = entries.values().find_map(|(_, vector)| vector.as_ref().map(Vec::len));
    let mut index = String::new();
    let mut floats: Vec<u8> = Vec::with_capacity(entries.len() * dims.unwrap_or(0) * 4);
    let mut position = 0u64;
    for (id, (mut row, vector)) in entries {
        row["row"] = match &vector {
            Some(vector) => {
                if Some(vector.len()) != dims {
                    return Err(Fail::new(format!("the vector of {id} has {} dimensions, the others {dims:?}", vector.len())));
                }
                vector.iter().for_each(|x| floats.extend_from_slice(&x.to_le_bytes()));
                position += 1;
                json!(position - 1)
            }
            None => Value::Null,
        };
        index.push_str(&store::canonical(&row));
        index.push('\n');
    }
    let mut file = Vec::with_capacity(24 + index.len() + floats.len());
    file.extend_from_slice(MAGIC);
    file.extend_from_slice(&(index.len() as u64).to_le_bytes());
    file.extend_from_slice(&(dims.unwrap_or(0) as u64).to_le_bytes());
    file.extend_from_slice(index.as_bytes());
    file.extend_from_slice(&floats);
    store::write_atomic(path, &file)?;
    Ok((store::content_id(&file), dims))
}

fn row(id: &str, sha: &str, source: &str, digest: &str, dims: Option<usize>, error: Option<String>) -> Value {
    json!({ "id": id, "text_sha": sha, "source": source, "source_digest": digest, "dims": dims, "row": null, "error": error })
}

/// Embeds every article whose (text, source) is not already in the cache. A failed article is
/// written with `error` set and no vector, and is counted: the map says how many it could not place.
pub fn run(paths: &Paths, options: &Options) -> Result<Value, Fail> {
    let started = Instant::now();
    let texts: Vec<(String, String, String)> = match &options.texts {
        // Other texts than the articles: hashed the same way, so a question changed is a question embedded again.
        Some(file) => store::read_jsonl(file)?.iter().map(|row| { let body = text(row, "text").trim().to_string(); let sha = store::sha256_hex(body.as_bytes())[..16].to_string(); (text(row, "id").to_string(), body, sha) }).collect(),
        None => store::load_articles(paths)?.1.iter().map(|article| { let (body, sha) = article_text(article); (text(article, "id").to_string(), body, sha) }).collect(),
    };
    let cache_path = paths.vectors(&match &options.texts { Some(_) => format!("{}.queries", slug(&options.source)), None => slug(&options.source) });

    if options.inputs {
        let rows: Vec<Value> = texts.iter().map(|(id, body, sha)| json!({ "id": id, "text_sha": sha, "text": body })).collect();
        store::write_atomic(&paths.embedding_inputs(), &store::jsonl(&rows))?;
        return Ok(json!({ "inputs": paths.embedding_inputs().display().to_string(), "articles": rows.len(), "max_text_chars": MAX_TEXT_CHARS }));
    }
    let source = options.source.as_str();
    if !SOURCES.contains(&source) {
        return Err(Fail::new(format!("unknown source {source:?}: this stage produces {SOURCES:?}; an `{EXTERNAL_PREFIX}NAME` source is written by another program from `embed --inputs`")));
    }

    let ollama_model = OLLAMA_MODELS.iter().find(|(name, _)| *name == source).map(|(_, model)| *model);
    let agent = ureq::AgentBuilder::new().timeout(options.timeout).build();
    let (digest, lexical) = match ollama_model {
        Some(model) => (enrich::model_digest(&agent, &options.ollama_url, model)?, None),
        None => {
            // The fitted rarities are the model: reused as they are until asked to fit again.
            // Its digest is that of the file as written. Parsing the numbers and writing them
            // again does not always give back the same digits, and a digest made that way named
            // one model two ways: every vector then looked stale.
            let (fitted, file) = match fs::read(paths.lexical_model()) {
                Ok(data) if !options.refit => (serde_json::from_slice(&data)?, data),
                // The rarities are those of the articles: other texts are embedded against them, never fitted on.
                _ if options.texts.is_some() => return Err(Fail::unavailable("no fitted lexical model for this corpus: run `newsearch embed --source lexical` first")),
                _ => {
                    let fitted = lexical_fit(&texts.iter().map(|(_, body, _)| body.clone()).collect::<Vec<_>>());
                    let file = store::canonical(&fitted).into_bytes();
                    store::write_atomic(&paths.lexical_model(), &file)?;
                    (fitted, file)
                }
            };
            (store::content_id(&file), Some(fitted))
        }
    };

    let known = read_cache(&cache_path)?;
    let mut rows: BTreeMap<String, (Value, Option<Vec<f32>>)> = BTreeMap::new();
    let mut work: Vec<&(String, String, String)> = Vec::new();
    for entry in &texts {
        match known.rows.get(&entry.0).and_then(|previous| known.vector(previous).map(|vector| (previous, vector))) {
            Some((previous, vector)) if text(previous, "text_sha") == entry.2 && text(previous, "source_digest") == digest => {
                rows.insert(entry.0.clone(), (previous.clone(), Some(vector.to_vec())));
            }
            _ => work.push(entry),
        }
    }
    let reused = rows.len();
    let mut prompt_tokens = 0u64;
    let fail = |rows: &mut BTreeMap<String, (Value, Option<Vec<f32>>)>, entry: &(String, String, String), reason: String| {
        rows.insert(entry.0.clone(), (row(&entry.0, &entry.2, source, &digest, None, Some(reason)), None));
    };
    let (fits, too_long): (Vec<_>, Vec<_>) = work.into_iter().partition(|entry| entry.1.chars().count() <= MAX_TEXT_CHARS && !entry.1.is_empty());
    for entry in too_long {
        let reason = if entry.1.is_empty() { "no title and no summary".to_string() } else { format!("text longer than {MAX_TEXT_CHARS} characters") };
        fail(&mut rows, entry, reason);
    }
    for batch in fits.chunks(EMBED_BATCH) {
        let vectors: Result<Vec<Vec<f64>>, String> = match (ollama_model, &lexical) {
            (Some(model), _) => ollama_batch(&agent, options, model, &batch.iter().map(|entry| entry.1.as_str()).collect::<Vec<_>>()).map(|(vectors, tokens)| {
                prompt_tokens += tokens;
                vectors
            }),
            (None, Some(fitted)) => Ok(batch.iter().map(|entry| lexical_vector(fitted, &entry.1).unwrap_or_default()).collect()),
            (None, None) => unreachable!("a source is lexical or served by Ollama"),
        };
        // A request that fails is asked again one text at a time, so that one text the model
        // refuses does not cost the others of its batch their vector. At most one more request
        // per article of the batch.
        let answers: Vec<Result<Vec<f64>, String>> = match (vectors, ollama_model) {
            (Ok(vectors), _) => vectors.into_iter().map(Ok).collect(),
            (Err(_), Some(model)) if batch.len() > 1 => batch.iter().map(|entry| ollama_batch(&agent, options, model, &[entry.1.as_str()]).map(|(mut vectors, tokens)| {
                prompt_tokens += tokens;
                vectors.pop().unwrap_or_default()
            })).collect(),
            (Err(reason), _) => batch.iter().map(|_| Err(reason.clone())).collect(),
        };
        for (entry, answer) in batch.iter().zip(answers) {
            match answer.map(normalised) {
                Ok(Some(unit)) => {
                    rows.insert(entry.0.clone(), (row(&entry.0, &entry.2, source, &digest, Some(unit.len()), None), Some(unit.iter().map(|x| *x as f32).collect())));
                }
                Ok(None) => fail(&mut rows, entry, "the source returned an empty vector".to_string()),
                Err(reason) => fail(&mut rows, entry, reason),
            }
        }
    }

    let failed: Vec<String> = rows.iter().filter(|(_, (row, _))| !row["error"].is_null()).map(|(id, _)| id.clone()).collect();
    let (embedding_id, dims) = write_cache(&cache_path, rows)?;
    Ok(json!({
        "source": source, "source_digest": digest, "embedding_id": embedding_id, "dims": dims, "path": cache_path.display().to_string(),
        "articles": texts.len(), "embedded_this_run": texts.len() - reused, "reused_from_cache": reused,
        "failed": failed.len(), "failed_ids": failed.iter().take(20).collect::<Vec<_>>(),
        "options": { "batch": EMBED_BATCH, "num_ctx": NUM_CTX, "truncate": false, "max_text_chars": MAX_TEXT_CHARS, "lexical_dims": LEXICAL_DIMS, "lexical_ngram": LEXICAL_NGRAM },
        "prompt_tokens": prompt_tokens, "wall_s": started.elapsed().as_secs_f64(),
    }))
}

/// The vectors of a source for the current corpus: (ids, unit vectors, the source's digest,
/// articles without a vector). A cache that does not match the corpus is refused, with the
/// command that refreshes it: a map of other texts would look just as convincing.
pub fn load(paths: &Paths, source: &str, articles: &[Value]) -> Result<(Vec<String>, Vec<Vec<f64>>, String, Vec<String>), Fail> {
    let known = read_cache(&paths.vectors(&slug(source)))?;
    let fix = if source.starts_with(EXTERNAL_PREFIX) { format!("write its vectors from `newsearch embed --inputs` ({})", paths.vectors(&slug(source)).display()) } else { format!("run `newsearch embed --source {source}`") };
    if known.rows.is_empty() {
        return Err(Fail::unavailable(format!("no vectors for {source}: {fix}")));
    }
    let (mut ids, mut vectors, mut missing) = (Vec::new(), Vec::new(), Vec::new());
    let mut digest = String::new();
    for article in articles {
        let (id, (_, sha)) = (text(article, "id"), article_text(article));
        let Some(found) = known.rows.get(id) else { return Err(Fail::unavailable(format!("the vectors of {source} do not cover this corpus (article {id}): {fix}"))) };
        if text(found, "text_sha") != sha {
            return Err(Fail::unavailable(format!("the vectors of {source} were made from another text of article {id}: {fix}")));
        }
        digest = text(found, "source_digest").to_string();
        match known.vector(found).map(|vector| vector.iter().map(|x| f64::from(*x)).collect::<Vec<f64>>()).and_then(normalised) {
            Some(unit) => {
                ids.push(id.to_string());
                vectors.push(unit);
            }
            None => missing.push(id.to_string()),
        }
    }
    Ok((ids, vectors, digest, missing))
}

/// The vectors of the texts embedded with `embed --texts`, as (ids, unit vectors).
pub fn load_queries(paths: &Paths, source: &str) -> Result<(Vec<String>, Vec<Vec<f64>>), Fail> {
    let known = read_cache(&paths.vectors(&format!("{}.queries", slug(source))))?;
    if known.rows.is_empty() {
        return Err(Fail::unavailable(format!("no question was embedded with {source}: run `embed --source {source} --texts FILE`")));
    }
    Ok(known.rows.iter().filter_map(|(id, row)| known.vector(row).map(|vector| vector.iter().map(|x| f64::from(*x)).collect::<Vec<f64>>()).and_then(normalised).map(|unit| (id.clone(), unit))).unzip())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    #[test]
    fn lexical_vectors_are_stable_unit_vectors_that_put_like_texts_together() {
        let texts: Vec<String> = ["Spain votes in a general election", "Voters in Madrid queue for the elections", "Nvidia shares fall after chip export ruling", "Chip maker Nvidia faces new export limits"]
            .iter().map(|t| t.to_string()).collect();
        let model = lexical_fit(&texts);
        let vectors: Vec<Vec<f64>> = texts.iter().map(|body| lexical_vector(&model, body).expect("a text with words has a vector")).collect();
        for vector in &vectors {
            assert!((cosine(vector, vector) - 1.0).abs() < 1e-9 && vector.len() == LEXICAL_DIMS);
        }
        // "election" and "elections", "voters" and "votes" share their 4-letter pieces.
        assert!(cosine(&vectors[0], &vectors[1]) > cosine(&vectors[0], &vectors[2]) && cosine(&vectors[2], &vectors[3]) > cosine(&vectors[1], &vectors[3]));
        assert_eq!(lexical_vector(&model, &texts[0]), lexical_vector(&lexical_fit(&texts), &texts[0])); // same corpus, same vector
        assert!(lexical_vector(&model, "?! --").is_none() && fnv1a("") == 0xcbf2_9ce4_8422_2325);
        assert_eq!(slug("ollama:bge-m3"), "ollama-bge-m3");
    }
}
