"""The Rust search server (`indexer/src/serve.rs`): `GET /api/search`, same contract as `api.py`.

It is the serving implementation of the ranking that `retrieval.py` defines. Nothing is decided
twice: this module writes one config file from `config.py` and `retrieval.py` (arms, weights,
bounds, request-focusing rules, index files) and the server applies it. A test compares the two
servers' answers on every benchmark query.

It answers the search endpoint only. The UI, the article endpoints, the benchmark payload and
the MCP tools stay on the Python app.
"""

import json
import os
import socket
import subprocess
import time
from contextlib import contextmanager

import httpx

from newsearch import config
from newsearch.engine import disclosure, index, indexer, retrieval, snapshot
from newsearch.config import Paths

START_TIMEOUT_S = 20.0
HEALTH_TIMEOUT_S = 1.0


def server_config(paths: Paths) -> dict:
    """Everything the server needs to answer exactly like the Python API."""
    variants = {}
    for variant in config.VARIANTS.values():
        entry = {"label": variant.label, "role": variant.role, "columns": list(variant.columns), "weights": list(variant.weights),
                 "index_path": None, "index_id": None, "reason": None}
        try:
            entry["index_id"] = index.ensure(paths, variant.columns)
            entry["index_path"] = str(index.index_path(paths, entry["index_id"]))
        except index.ArmUnavailable as reason:
            entry["reason"] = str(reason)
        variants[variant.id] = entry
    return {
        "corpus_version": snapshot.content_id(paths.articles.read_bytes()),
        "control": config.EXPERIMENT[0],
        "variants": variants,
        "bounds": {"max_query_chars": config.MAX_QUERY_CHARS, "max_query_tokens": config.MAX_QUERY_TOKENS, "max_limit": config.MAX_LIMIT, "max_offset": config.MAX_OFFSET,
                   "default_limit": config.DEFAULT_LIMIT, "request_min_words": config.REQUEST_MIN_WORDS, "card_terms": disclosure.CARD_TERMS, "levels": list(disclosure.LEVELS)},
        "focus": retrieval.focus_rules(),
        # Raw query text is user data: it stays out of the logs unless explicitly enabled.
        "log_queries": os.environ.get("NEWSEARCH_LOG_QUERIES") == "1",
    }


def command(paths: Paths, host: str, port: int, workers: int | None = None) -> list[str]:
    target = paths.index / "search-server.json"
    snapshot.write_atomic(target, json.dumps(server_config(paths), indent=1).encode("utf-8"))
    return [str(indexer.binary()), "serve", "--config", str(target), "--host", host, "--port", str(port), *(["--workers", str(workers)] if workers else [])]


@contextmanager
def on_free_port(argv, name: str):
    """Starts `argv(port)` on a free local port, waits until /api/health answers, yields
    (process, base_url), and stops the process on exit. One launcher for both servers."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    # The structured search log goes to stderr; it is still produced, just discarded here.
    process = subprocess.Popen(argv(port), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base_url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + START_TIMEOUT_S
        while True:
            try:
                health(base_url)
                break
            except httpx.HTTPError:
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"the {name} server did not start")
                time.sleep(0.02)
        yield process, base_url
    finally:
        process.terminate()
        process.wait(timeout=10)


def health(base_url: str) -> dict:
    response = httpx.get(f"{base_url}/api/health", timeout=HEALTH_TIMEOUT_S)
    response.raise_for_status()
    return response.json()


def running(paths: Paths, workers: int | None = None):
    """The Rust search server on a free port. Used by the tests and the benchmark."""
    return on_free_port(lambda port: command(paths, "127.0.0.1", port, workers), "Rust search")
