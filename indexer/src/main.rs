//! newsearch-indexer: the indexing stages of newsearch, one subcommand per stage.
//!
//!     crawl   article URL  -> data/pages/<id>.html.gz               (network)
//!     robots  hosts        -> data/snapshot/robots.jsonl            (network, one request per host)
//!     prune   HTML         -> data/bodies/<id>.json, crawl.jsonl    (no model)
//!     enrich  prose        -> data/snapshot/keywords.jsonl          (Ollama)
//!     harvest archive      -> articles.jsonl, data/bodies/, crawl.jsonl, meta.jsonl  (network: Common Crawl only)
//!     index   columns      -> data/index/news-<index_id>.sqlite     (FTS5)
//!     embed   title+summary -> data/embeddings/<source>.jsonl       (no model, or Ollama)
//!     map     vectors      -> data/snapshot/map.jsonl, map.json     (clusters and positions)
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
mod embed;
mod enrich;
mod harvest;
mod index;
mod load;
mod map;
mod prune;
mod robots;
mod serve;
mod store;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use store::{Fail, Paths};

const USAGE: &str = "usage: newsearch-indexer <crawl|robots|prune|enrich|index|embed|map|harvest> --root DIR [options]
  crawl   [--delay-ms N] [--timeout-ms N] [--total-timeout-ms N]
  robots  [--url URL] [--timeout-ms N] [--total-timeout-ms N]
  prune
  enrich  [--ollama-url URL] [--timeout-ms N]
  index   --columns title,summary[,body][,keywords] [--out DIR] [--if-missing] [--tokenizer T]
  embed   --source lexical|ollama:bge-m3 [--refit] [--texts FILE] [--ollama-url URL] [--timeout-ms N] | --inputs
  map     --source SOURCE [--assign | --neighbours K [--of-queries]]
  harvest --months 2026/11[,2026/10] --max-warcs N --target N [--max-per-host N] [--workers N] [--base-url URL] --tracking-prefixes a,b --tracking-params a,b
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
        "crawl" | "robots" => {
            let defaults = crawl::Options::default();
            let crawl_options = crawl::Options {
                delay: millis(&options, "delay-ms", defaults.delay)?,
                timeout: millis(&options, "timeout-ms", defaults.timeout)?,
                total_timeout: millis(&options, "total-timeout-ms", defaults.total_timeout)?,
            };
            match (stage.as_str(), options.get("url")) {
                ("crawl", _) => crawl::run(&paths, &crawl_options),
                // One URL: its verdict, read live, nothing written. No URL: every host of the snapshot.
                (_, Some(url)) => robots::check(url, &crawl_options),
                (_, None) => robots::run(&paths, &crawl_options),
            }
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
        "harvest" => {
            let list = |key: &str| -> Result<Vec<String>, Fail> { Ok(required(&options, key)?.split(',').filter(|item| !item.is_empty()).map(str::to_string).collect()) };
            harvest::run(&paths, &harvest::Options {
                months: list("months")?,
                max_warcs: count(&options, "max-warcs", 1)?,
                target: count(&options, "target", 0)?,
                max_per_host: count(&options, "max-per-host", harvest::DEFAULT_MAX_PER_HOST)?,
                workers: count(&options, "workers", 4)?,
                base_url: options.get("base-url").cloned().unwrap_or_else(|| harvest::DEFAULT_BASE_URL.to_string()),
                tracking_prefixes: list("tracking-prefixes")?,
                tracking_params: list("tracking-params")?,
            })
        }
        "embed" => {
            let defaults = embed::Options::new(options.get("source").cloned().unwrap_or_default());
            embed::run(&paths, &embed::Options {
                ollama_url: options.get("ollama-url").cloned().unwrap_or(defaults.ollama_url.clone()),
                timeout: millis(&options, "timeout-ms", defaults.timeout)?,
                refit: options.contains_key("refit"),
                inputs: options.contains_key("inputs"),
                texts: options.get("texts").map(PathBuf::from),
                ..defaults
            })
        }
        "map" => map::run(&paths, &map::Options {
            source: required(&options, "source")?.clone(),
            assign: options.contains_key("assign"),
            neighbours: options.get("neighbours").map(|_| count(&options, "neighbours", 0)).transpose()?,
            of_queries: options.contains_key("of-queries"),
        }),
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
