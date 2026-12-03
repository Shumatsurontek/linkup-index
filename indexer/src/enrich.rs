//! Stage 4: a small local LLM writes search terms for each article.
//!
//! The model reads the title, the feed summary and the start of the crawled prose. Its answer
//! is stored in data/snapshot/keywords.jsonl (committed), so the app and the benchmarks never
//! need the model: only this stage talks to Ollama.
//!
//! The prompt is versioned and frozen before any relevance run. Changing it is a new experiment.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::store::{self, Fail, Paths, text};

pub const MODEL: &str = "gemma4-e2b-q4:latest";
pub const PROMPT_VERSION: &str = "kw-v2";

// Every sampling and budget parameter is named here: an Ollama default change must not
// silently change the index.
const TEMPERATURE: f64 = 0.0;
const SEED: u64 = 7;
const NUM_PREDICT: u64 = 320;
const NUM_CTX: u64 = 4096;
const ATTEMPTS: u32 = 2; // one retry on an unusable answer, then the failure is recorded
const WORKERS: usize = 4;

const MAX_PROSE_CHARS: usize = 4000; // the model reads the lead of the article, not all of it
const MIN_KEYWORDS: usize = 6;
const MAX_KEYWORDS: usize = 12;
const MAX_KEYWORD_WORDS: usize = 4;
// kw-v2 also asks how a caller who does not know the names would put it, and what it would ask.
const MAX_ALIASES: usize = 6;
const MAX_ALIAS_WORDS: usize = 7;
const MAX_QUESTIONS: usize = 3;
const MAX_QUESTION_WORDS: usize = 18;

// kw-v1 wrote a bag of keywords for whatever was on the page. Two things went wrong: a page
// with several stories (a live blog) got keywords for all of them, and the keywords repeated the
// article's own vocabulary, while callers that are agents describe what they need in theirs.
// kw-v2 keeps to the story the title is about and adds the caller's side: descriptions and questions.
const PROMPT: &str = "You index news articles for a search engine whose users are AI agents. An agent describes what it needs in full sentences and often does not use the article's own words.

Read the article and write search terms for its MAIN story only: the one the title is about. Ignore any other story on the page (live blogs and newsletters carry several).

Return JSON with three lists:
- \"keywords\": 8 to 12 terms of 1 to 3 words: the people, organisations and places of the main story, the kind of event, the topic.
- \"aliases\": 3 to 6 other ways to refer to the main actors or the event, as someone who does not know the names would describe them: a role, a nationality, a sector, a plain description.
- \"questions\": 2 or 3 short questions this article answers.

Rules: lowercase. Keywords are not sentences. Do not repeat a term. Use only what the article states.

Title: {title}
Summary: {summary}
Text: {prose}";

pub struct Options {
    pub ollama_url: String,
    pub timeout: Duration,
}

impl Default for Options {
    fn default() -> Self {
        Options { ollama_url: "http://localhost:11434".to_string(), timeout: Duration::from_secs(60) }
    }
}

fn or<'a>(value: &'a str, fallback: &'a str) -> &'a str {
    if value.is_empty() { fallback } else { value }
}

pub fn build_prompt(article: &Value, prose: &str) -> String {
    let lead: String = prose.chars().take(MAX_PROSE_CHARS).collect();
    PROMPT.replace("{title}", text(article, "title")).replace("{summary}", or(text(article, "summary"), "(none)")).replace("{prose}", or(&lead, "(not available)"))
}

/// What pins a cached answer: the prompt version, the exact model and the exact input.
fn input_sha(prompt: &str, model_digest: &str) -> String {
    store::sha256_hex(format!("{PROMPT_VERSION}\n{model_digest}\n{prompt}").as_bytes())[..16].to_string()
}

/// Lower-cased words of a keyword, joined by one space. Same normalisation as a query.
fn normalise(keyword: &str) -> String {
    keyword.split(|c: char| !c.is_alphanumeric()).filter(|word| !word.is_empty()).map(str::to_lowercase).collect::<Vec<_>>().join(" ")
}

/// Normalises one of the model's lists: lower-cased words, no duplicate, at most `max_words`
/// words per item and `max_items` items. A missing list is an empty list; a malformed one is an error.
fn clean(raw: Option<&Value>, max_words: usize, max_items: usize) -> Result<Vec<String>, String> {
    let Some(raw) = raw else { return Ok(Vec::new()) };
    let items = raw.as_array().ok_or("a list was expected")?;
    let mut cleaned: Vec<String> = Vec::new();
    for item in items {
        let term = normalise(item.as_str().ok_or("a list item is not a string")?);
        if !term.is_empty() && term.split(' ').count() <= max_words && !cleaned.contains(&term) {
            cleaned.push(term);
        }
    }
    cleaned.truncate(max_items);
    Ok(cleaned)
}

/// The model's answer as (keywords, aliases, questions). Keywords are required; an answer with
/// too few of them is rejected rather than indexed half-empty.
fn parse_answer(answer: &Value) -> Result<[Vec<String>; 3], String> {
    let keywords = clean(answer.get("keywords"), MAX_KEYWORD_WORDS, MAX_KEYWORDS)?;
    if keywords.len() < MIN_KEYWORDS {
        return Err(format!("only {} usable keywords", keywords.len()));
    }
    Ok([keywords, clean(answer.get("aliases"), MAX_ALIAS_WORDS, MAX_ALIASES)?, clean(answer.get("questions"), MAX_QUESTION_WORDS, MAX_QUESTIONS)?])
}

fn agent(options: &Options) -> ureq::Agent {
    ureq::AgentBuilder::new().timeout(options.timeout).build()
}

/// The exact build of a model, as Ollama names it: what pins a cached answer to the model that gave it.
pub fn model_digest(agent: &ureq::Agent, ollama_url: &str, model: &str) -> Result<String, Fail> {
    let response = agent.get(&format!("{ollama_url}/api/tags")).call().map_err(|error| Fail::new(format!("Ollama is not reachable at {ollama_url}: {error}")))?;
    let tags: Value = serde_json::from_str(&response.into_string()?)?;
    let models = tags["models"].as_array().cloned().unwrap_or_default();
    let found = models.iter().find(|installed| text(installed, "name") == model);
    match found {
        Some(installed) => Ok(text(installed, "digest").chars().take(16).collect()),
        None => Err(Fail::new(format!("Ollama does not have {model}; installed: {:?}", models.iter().map(|m| text(m, "name")).collect::<Vec<_>>()))),
    }
}

/// One article. Returns (keywords, usage), or the last error after ATTEMPTS bad answers.
fn generate(agent: &ureq::Agent, options: &Options, prompt: &str) -> Result<([Vec<String>; 3], Value), String> {
    let request = json!({
        "model": MODEL,
        "messages": [{ "role": "user", "content": prompt }],
        "stream": false,
        "think": false,
        "format": {
            "type": "object",
            "properties": {
                "keywords": { "type": "array", "items": { "type": "string" }, "minItems": MIN_KEYWORDS, "maxItems": MAX_KEYWORDS },
                "aliases": { "type": "array", "items": { "type": "string" }, "maxItems": MAX_ALIASES },
                "questions": { "type": "array", "items": { "type": "string" }, "maxItems": MAX_QUESTIONS },
            },
            "required": ["keywords", "aliases", "questions"],
        },
        "options": { "temperature": TEMPERATURE, "seed": SEED, "num_predict": NUM_PREDICT, "num_ctx": NUM_CTX },
    })
    .to_string();
    let mut last_error = "no attempt".to_string();
    for _ in 0..ATTEMPTS {
        let attempt = || -> Result<([Vec<String>; 3], Value), String> {
            let response = agent.post(&format!("{}/api/chat", options.ollama_url)).set("Content-Type", "application/json").send_string(&request).map_err(|error| format!("http: {error}"))?;
            let body: Value = serde_json::from_str(&response.into_string().map_err(|error| format!("read: {error}"))?).map_err(|error| format!("response is not JSON: {error}"))?;
            let content = body["message"]["content"].as_str().ok_or("no message content")?;
            let answer: Value = serde_json::from_str(content).map_err(|error| format!("answer is not JSON: {error}"))?;
            let terms = parse_answer(&answer)?;
            // Ollama's own clock for the request. With several workers it includes time queued
            // behind the others, so the sum over articles exceeds the stage's wall time.
            let usage = json!({
                "prompt_tokens": body["prompt_eval_count"].as_u64().unwrap_or(0),
                "output_tokens": body["eval_count"].as_u64().unwrap_or(0),
                "model_s": body["total_duration"].as_f64().unwrap_or(0.0) / 1e9,
            });
            Ok((terms, usage))
        };
        match attempt() {
            Ok(done) => return Ok(done),
            Err(error) => last_error = error.chars().take(200).collect(),
        }
    }
    Err(last_error)
}

struct Work {
    id: String,
    basis: &'static str,
    prompt: String,
    sha: String,
}

/// Enriches every article whose (prompt version, model, input) is not already answered.
/// A failed article is written with `error` set and an empty keyword list, and is counted.
pub fn run(paths: &Paths, options: &Options) -> Result<Value, Fail> {
    let started = Instant::now();
    let (_, articles) = store::load_articles(paths)?;
    let known = store::read_by_id(&paths.keywords())?;
    let agent = agent(options);
    let digest = model_digest(&agent, &options.ollama_url, MODEL)?;

    let mut rows: BTreeMap<String, Value> = BTreeMap::new();
    let mut work: Vec<Work> = Vec::new();
    for article in &articles {
        let id = text(article, "id");
        let prose = store::load_body(paths, id)?.map(|(blocks, _)| store::prose(&blocks)).unwrap_or_default();
        let prompt = build_prompt(article, &prose);
        let sha = input_sha(&prompt, &digest);
        match known.get(id) {
            Some(previous) if text(previous, "input_sha") == sha && previous["error"].is_null() => {
                rows.insert(id.to_string(), previous.clone());
            }
            _ => work.push(Work { id: id.to_string(), basis: if prose.is_empty() { "summary" } else { "prose" }, prompt, sha }),
        }
    }

    let next = AtomicUsize::new(0);
    let done: Mutex<Vec<(Value, Option<Value>)>> = Mutex::new(Vec::with_capacity(work.len()));
    thread::scope(|scope| {
        for _ in 0..WORKERS.min(work.len()) {
            scope.spawn(|| {
                loop {
                    let Some(item) = work.get(next.fetch_add(1, Ordering::Relaxed)) else { break };
                    let mut row = json!({ "id": item.id, "keywords": [], "aliases": [], "questions": [], "basis": item.basis, "prompt_version": PROMPT_VERSION, "model": MODEL, "input_sha": item.sha, "error": null });
                    let usage = match generate(&agent, options, &item.prompt) {
                        Ok(([keywords, aliases, questions], usage)) => {
                            row["keywords"] = json!(keywords);
                            row["aliases"] = json!(aliases);
                            row["questions"] = json!(questions);
                            Some(usage)
                        }
                        Err(error) => {
                            row["error"] = json!(error);
                            None
                        }
                    };
                    done.lock().expect("enrich results lock").push((row, usage));
                }
            });
        }
    });

    let mut usages: Vec<Value> = Vec::new();
    for (row, usage) in done.into_inner().expect("enrich results lock") {
        rows.insert(text(&row, "id").to_string(), row);
        usages.extend(usage);
    }
    let ordered: Vec<Value> = rows.values().cloned().collect();
    let data = store::jsonl(&ordered);
    store::write_atomic(&paths.keywords(), &data)?;

    let failed: Vec<&str> = ordered.iter().filter(|row| !row["error"].is_null()).map(|row| text(row, "id")).collect();
    let mut basis: BTreeMap<&str, u64> = BTreeMap::new();
    for row in &ordered {
        *basis.entry(text(row, "basis")).or_default() += 1;
    }
    let sum = |key: &str| usages.iter().map(|usage| usage[key].as_f64().unwrap_or(0.0)).sum::<f64>();
    let wall = started.elapsed().as_secs_f64();
    Ok(json!({
        "enrichment_id": store::content_id(&data),
        "model": MODEL,
        "model_digest": digest,
        "prompt_version": PROMPT_VERSION,
        "options": { "temperature": TEMPERATURE, "seed": SEED, "num_predict": NUM_PREDICT, "num_ctx": NUM_CTX, "think": false, "workers": WORKERS, "max_prose_chars": MAX_PROSE_CHARS },
        "articles": ordered.len(),
        "generated_this_run": work.len(),
        "reused_from_cache": ordered.len() - work.len(),
        "failed": failed.len(),
        "failed_ids": failed.iter().take(20).collect::<Vec<_>>(),
        "basis": basis,
        "keywords_total": ordered.iter().map(|row| ["keywords", "aliases", "questions"].iter().map(|list| row[*list].as_array().map_or(0, Vec::len)).sum::<usize>()).sum::<usize>(),
        "prompt_tokens": sum("prompt_tokens") as u64,
        "output_tokens": sum("output_tokens") as u64,
        "model_s": sum("model_s"),
        "model_s_per_article": if usages.is_empty() { Value::Null } else { json!(sum("model_s") / usages.len() as f64) },
        "wall_s": wall,
        "articles_per_s": if work.is_empty() { Value::Null } else { json!(work.len() as f64 / wall) },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keywords_are_normalised_deduplicated_and_bounded() {
        let raw = json!(["Dock Workers", "dock workers", "PORT-strike!", "a b c d e", "union", "shipping", "harbour", "wages", "labour"]);
        let answer = json!({ "keywords": raw, "aliases": ["the country's largest port", "Port Workers' Union!"], "questions": ["Why are dock workers on strike?"] });
        let [keywords, aliases, questions] = parse_answer(&answer).unwrap();
        assert_eq!(keywords, ["dock workers", "port strike", "union", "shipping", "harbour", "wages", "labour"]);
        assert_eq!(aliases, ["the country s largest port", "port workers union"]);
        assert_eq!(questions, ["why are dock workers on strike"]);
        assert!(parse_answer(&json!({ "keywords": raw })).unwrap()[1].is_empty()); // aliases and questions may be missing
        assert!(parse_answer(&json!({ "keywords": ["one", "two"] })).is_err() && parse_answer(&json!({ "keywords": "text" })).is_err() && parse_answer(&json!({})).is_err());
    }

    #[test]
    fn the_prompt_carries_the_lead_of_the_prose_and_says_when_there_is_none() {
        let article = json!({ "title": "Port strike", "summary": "" });
        let long: String = "x".repeat(MAX_PROSE_CHARS + 50);
        let prompt = build_prompt(&article, &long);
        assert!(prompt.contains("Title: Port strike\nSummary: (none)\nText: x") && prompt.ends_with(&"x".repeat(MAX_PROSE_CHARS)) && !prompt.ends_with(&"x".repeat(MAX_PROSE_CHARS + 1)));
        assert!(build_prompt(&article, "").ends_with("Text: (not available)"));
        assert_ne!(input_sha(&prompt, "a"), input_sha(&prompt, "b"));
    }
}
