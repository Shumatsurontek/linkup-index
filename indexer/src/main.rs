//! newsearch-indexer: the indexing stages of newsearch, one subcommand per stage.
//!
//!     crawl   article URL  -> data/pages/<id>.html.gz               (network)
//!     prune   HTML         -> data/bodies/<id>.json, crawl.jsonl    (no model)
//!     enrich  prose        -> data/snapshot/keywords.jsonl          (Ollama)
//!     index   columns      -> data/index/news-<index_id>.sqlite     (FTS5)
//!
//! Each stage reads and writes files under `--root` and prints one JSON report on stdout.
//! Exit code 0 = done, 3 = an arm's inputs are not on this machine, anything else = failure;
//! the reason goes to stderr. The query side (search, disclosure, evaluation) is Python and
//! only reads the files written here.

mod crawl;
mod enrich;
mod index;
mod prune;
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
  index   --columns title,summary[,body|,keywords] [--out DIR] [--if-missing]";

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

fn run(args: &[String]) -> Result<serde_json::Value, Fail> {
    let stage = args.first().ok_or_else(|| Fail::new(USAGE))?;
    let options = parse(&args[1..])?;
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
