"""Bridge to the Rust indexer (`indexer/`), which implements stages 2 to 5.

    crawl   article URL -> data/pages/            indexer/src/crawl.rs
    robots  hosts       -> robots.jsonl           indexer/src/robots.rs
    prune   HTML        -> data/bodies/, crawl.jsonl   indexer/src/prune.rs
    enrich  prose       -> keywords.jsonl         indexer/src/enrich.rs
    index   columns     -> data/index/news-*.sqlite    indexer/src/index.rs
    embed   title+summary -> data/embeddings/     indexer/src/embed.rs
    map     vectors     -> map.jsonl, map.json    indexer/src/map.rs

Each stage is one process that reads and writes files under a root and prints a JSON report.
This module only runs it and reads that report: there is no second implementation of a stage
in Python. The query side (search, disclosure, evaluation) stays in Python and only reads
the files the indexer wrote.
"""

import json
import os
import resource
import shutil
import subprocess
import sys
from pathlib import Path

from newsearch.config import ROOT, Paths

CRATE = ROOT / "indexer"
BUILD_TIMEOUT_S = 900  # first build compiles the bundled SQLite
STAGE_TIMEOUT_S = 3600  # a full enrichment is the long one; each stage bounds its own requests
UNAVAILABLE_EXIT = 3


class ArmUnavailable(Exception):
    """An arm's inputs are not on this machine (for example, the prose cache after a clone)."""


def _cargo() -> str | None:
    return shutil.which("cargo") or next((str(p) for p in [Path.home() / ".cargo" / "bin" / "cargo"] if p.exists()), None)


def binary() -> Path:
    """The indexer executable, built on first use and rebuilt when its sources are newer."""
    override = os.environ.get("NEWSEARCH_INDEXER")
    if override:
        return Path(override)
    target = CRATE / "target" / "release" / "newsearch-indexer"
    sources = [CRATE / "Cargo.toml", CRATE / "Cargo.lock", *(CRATE / "src").glob("*.rs")]
    if target.exists() and target.stat().st_mtime >= max(source.stat().st_mtime for source in sources):
        return target
    cargo = _cargo()
    if cargo is None:
        raise RuntimeError("the Rust indexer is not built and `cargo` was not found. Install Rust (https://rustup.rs), then run: cargo build --release --manifest-path indexer/Cargo.toml")
    print("building the Rust indexer (first run, or its sources changed)...", file=sys.stderr)
    subprocess.run([cargo, "build", "--release", "--manifest-path", str(CRATE / "Cargo.toml")], check=True, timeout=BUILD_TIMEOUT_S, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return target


def run(stage: str, paths: Paths, *options: str) -> dict:
    """Runs one stage and returns its report, with `cpu_s`: user + system CPU seconds of that process."""
    executable = str(binary())
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    done = subprocess.run([executable, stage, "--root", str(paths.root), *options], capture_output=True, text=True, timeout=STAGE_TIMEOUT_S)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    if done.returncode == UNAVAILABLE_EXIT:
        raise ArmUnavailable(done.stderr.strip())
    if done.returncode != 0:
        raise RuntimeError(f"indexer {stage} failed: {done.stderr.strip()}")
    report = json.loads(done.stdout)
    report["cpu_s"] = round((after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime), 4)
    return report


def _flags(**values: object) -> list[str]:
    return [part for key, value in values.items() if value is not None for part in (f"--{key.replace('_', '-')}", str(value))]


def crawl(paths: Paths, *, delay_ms: int | None = None, timeout_ms: int | None = None, total_timeout_ms: int | None = None) -> dict:
    """Stage 2. NETWORK. The overrides exist for tests; production uses the indexer's defaults."""
    return run("crawl", paths, *_flags(delay_ms=delay_ms, timeout_ms=timeout_ms, total_timeout_ms=total_timeout_ms))


def robots(paths: Paths, *, url: str | None = None, timeout_ms: int | None = None, total_timeout_ms: int | None = None) -> dict:
    """NETWORK, one request per host. Without `url`: reads the robots.txt of every host of the
    snapshot and writes robots.jsonl. With `url`: the verdict for that URL, nothing written."""
    return run("robots", paths, *_flags(url=url, timeout_ms=timeout_ms, total_timeout_ms=total_timeout_ms))


def prune(paths: Paths) -> dict:
    """Stage 3. Deterministic, no model."""
    report = run("prune", paths)
    report["cpu_ms_per_page"] = round(1000 * report["cpu_s"] / report["with_body"], 2) if report["with_body"] else None
    return report


def enrich(paths: Paths, *, ollama_url: str | None = None, timeout_ms: int | None = None) -> dict:
    """Stage 4. OLLAMA."""
    return run("enrich", paths, *_flags(ollama_url=ollama_url, timeout_ms=timeout_ms))


def index(paths: Paths, columns: tuple[str, ...], *, out: Path | None = None, if_missing: bool = False, tokenizer: str | None = None) -> dict:
    """Stage 5. Raises ArmUnavailable when the columns' inputs are not on this machine.
    `tokenizer` other than config.TOKENIZER is for experiments (`tuning.py`): servers refuse to open those files."""
    return run("index", paths, "--columns", ",".join(columns), *_flags(out=out, tokenizer=tokenizer), *(["--if-missing"] if if_missing else []))


def embed(paths: Paths, source: str, *, refit: bool = False, texts: Path | None = None, ollama_url: str | None = None, timeout_ms: int | None = None) -> dict:
    """One vector per article for `source`. OLLAMA when the source is a model; `lexical` needs nothing.
    `texts` (JSONL of `id`, `text`) embeds those instead, kept apart: questions, for `neighbours(of_queries=True)`."""
    return run("embed", paths, *_flags(source=source, texts=texts, ollama_url=ollama_url, timeout_ms=timeout_ms), *(["--refit"] if refit else []))


def embed_inputs(paths: Paths) -> dict:
    """Writes the text of each article with the hash that pins it, for a program that embeds them
    outside this pipeline (`external:` sources). The text and the hash are defined in Rust only."""
    return run("embed", paths, "--inputs")


def topic_map(paths: Paths, source: str, *, assign: bool = False) -> dict:
    """Clusters and positions from the vectors of `source`. `assign` places the articles that
    arrived since, without moving the others. Raises ArmUnavailable when the vectors are missing."""
    return run("map", paths, "--source", source, *(["--assign"] if assign else []))


def neighbours(paths: Paths, source: str, k: int, *, of_queries: bool = False) -> dict:
    """Each article's `k` nearest articles by cosine, written next to the vectors. For `map-bench`.
    `of_queries`: the `k` nearest articles of each text embedded with `embed(texts=...)` instead."""
    return run("map", paths, "--source", source, "--neighbours", str(k), *(["--of-queries"] if of_queries else []))
