//! newsearch-indexer: the indexing stages of newsearch, one subcommand per stage.
//!
//!     crawl   article URL  -> data/pages/<id>.html.gz               (network)
//!     prune   HTML         -> data/bodies/<id>.json, crawl.jsonl    (no model)
//!     enrich  prose        -> data/snapshot/keywords.jsonl          (Ollama)
//!     index   columns      -> data/index/news-<index_id>.sqlite     (FTS5)
//!
//! Two more subcommands concern the query side, which is otherwise Python:
//!
//!     serve   GET /api/search over the index files, same contract as the Python API
//!     load    a load generator for that endpoint, to compare the two servers
//!
//! Each stage reads and writes files under `--root` and prints one JSON report on stdout.
//! Exit code 0 = done, 3 = an arm's inputs are not on this machine, anything else = failure;
//! the reason goes to stderr. The query side (search, disclosure, evaluation) is Python and
//! only reads the files written here.

mod crawl;
mod enrich;
mod index;
mod load;
mod prune;
mod serve;
mod store;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use store::{Fail, Paths};

const USAGE: &str = "usage: newsearch-indexer <crawl|prune|enrich|index> --root DIR [options]
  crawl   [--delay-ms N] [--timeout-ms N] [--total-timeout-ms N]
  prune
  enrich  [--ollama-url URL] [--timeout-ms N]
  index   --columns title,summary[,body][,keywords] [--out DIR] [--if-missing] [--tokenizer T]
       newsearch-indexer serve --config FILE [--host H] [--port N] [--workers N]
       newsearch-indexer load --base-url URL --queries FILE --variant ID --clients N --requests N [--warmups N]";

/// `--key value` pairs and bare `--flag`s after the stage name.
fn parse(args: &[String]) -> Result<BTreeMap<String, String>, Fail> {
    let mut options = BTreeMap::new();
    let mut position = 0;
    while position < args.len() {
        let key = args[position].strip_prefix("--").ok_or_else(|| Fail::new(format!("unexpected argument {:?}\n{USAGE}", args[position])))?;
        match args.get(position + 1).filter(|value| !value.starts_with("--")) {
            Some(value) => {
                options.insert(key.to_string(), value.clone());
                position += 2;
            }
            None => {
                options.insert(key.to_string(), String::new());
                position += 1;
            }
        }
    }
    Ok(options)
}

fn millis(options: &BTreeMap<String, String>, key: &str, default: Duration) -> Result<Duration, Fail> {
    match options.get(key) {
        Some(value) => value.parse().map(Duration::from_millis).map_err(|_| Fail::new(format!("--{key} expects milliseconds, got {value:?}"))),
        None => Ok(default),
    }
}

fn count(options: &BTreeMap<String, String>, key: &str, default: usize) -> Result<usize, Fail> {
    match options.get(key) {
        Some(value) => value.parse().map_err(|_| Fail::new(format!("--{key} expects a number, got {value:?}"))),
        None => Ok(default),
    }
}

fn required<'a>(options: &'a BTreeMap<String, String>, key: &str) -> Result<&'a String, Fail> {
    options.get(key).filter(|value| !value.is_empty()).ok_or_else(|| Fail::new(format!("--{key} is required\n{USAGE}")))
}

fn run(args: &[String]) -> Result<serde_json::Value, Fail> {
    let stage = args.first().ok_or_else(|| Fail::new(USAGE))?;
    let options = parse(&args[1..])?;
    match stage.as_str() {
        "serve" => {
            let workers = count(&options, "workers", std::thread::available_parallelism().map(usize::from).unwrap_or(4))?;
            return serve::run(&serve::Options {
                config: PathBuf::from(required(&options, "config")?),
                host: options.get("host").cloned().unwrap_or_else(|| "127.0.0.1".to_string()),
                port: count(&options, "port", 8001)? as u16,
                workers,
            });
        }
        "load" => {
            return load::run(&load::Options {
                base_url: required(&options, "base-url")?.clone(),
                queries: PathBuf::from(required(&options, "queries")?),
                variant: required(&options, "variant")?.clone(),
                clients: count(&options, "clients", 1)?,
                requests: count(&options, "requests", 100)?,
                warmups: count(&options, "warmups", 0)?,
                limit: count(&options, "limit", 5)?,
                timeout: millis(&options, "timeout-ms", Duration::from_secs(10))?,
            });
        }
        _ => {}
    }
    let root = options.get("root").filter(|value| !value.is_empty()).ok_or_else(|| Fail::new(format!("--root is required\n{USAGE}")))?;
    let paths = Paths { root: PathBuf::from(root) };
    match stage.as_str() {
        "crawl" => {
            let defaults = crawl::Options::default();
            crawl::run(&paths, &crawl::Options {
                delay: millis(&options, "delay-ms", defaults.delay)?,
                timeout: millis(&options, "timeout-ms", defaults.timeout)?,
                total_timeout: millis(&options, "total-timeout-ms", defaults.total_timeout)?,
            })
        }
        "prune" => prune::run(&paths),
        "enrich" => {
            let defaults = enrich::Options::default();
            enrich::run(&paths, &enrich::Options {
                ollama_url: options.get("ollama-url").cloned().unwrap_or(defaults.ollama_url),
                timeout: millis(&options, "timeout-ms", defaults.timeout)?,
            })
        }
        "index" => {
            let columns = options.get("columns").ok_or_else(|| Fail::new(format!("--columns is required\n{USAGE}")))?;
            index::run(&paths, &index::Options {
                columns: columns.split(',').map(str::to_string).collect(),
                out: options.get("out").map(PathBuf::from),
                if_missing: options.contains_key("if-missing"),
                tokenizer: options.get("tokenizer").cloned().unwrap_or_else(|| store::TOKENIZER.to_string()),
            })
        }
        other => Err(Fail::new(format!("unknown stage {other:?}\n{USAGE}"))),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(report) => {
            println!("{report}");
            ExitCode::SUCCESS
        }
        Err(fail) => {
            eprintln!("{}", fail.message);
            ExitCode::from(fail.code as u8)
        }
    }
}
