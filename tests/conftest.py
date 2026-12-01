"""Shared builders. Every test corpus lives under a temp root, with the same layout as the repo.

The indexing stages run in the Rust indexer, a separate process, so anything they fetch is
served by a real HTTP server on localhost: a small news site, or a fake Ollama.
"""

import hashlib
import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from newsearch import config
from newsearch.engine import index, retrieval, snapshot
from newsearch.config import Paths

MODEL = "gemma4-e2b-q4:latest"  # must match indexer/src/enrich.rs
FAST_CRAWL = {"delay_ms": 0, "timeout_ms": 150, "total_timeout_ms": 300}


def article(id_: str, title: str, summary: str = "", source: str = "Test Wire", url: str | None = None) -> dict:
    return {"id": id_, "url": url or f"https://example.org/{id_}", "source": source, "feeds": ["t"], "title": title, "summary": summary, "published_at": None}


CONTROL, PROSE, KEYWORDS = (config.VARIANTS[v] for v in config.EXPERIMENT)
ARMS = config.EXPERIMENT


def ids(idx, query, variant, limit=5, offset=0):
    return [hit.id for hit in retrieval.search(idx, query, variant, limit, offset).hits]


FILLER = [article(f"f{i:02d}", f"filler headline {i}", "nothing to see in this text at all") for i in range(20)]


def write_corpus(paths: Paths, articles: list[dict], keywords: dict[str, list[str]] | None = None, bodies: dict[str, list[str]] | None = None) -> Paths:
    """Writes the snapshot and, when given, what the enrich and prune stages would have produced."""
    snapshot.write_atomic(paths.articles, snapshot.serialize(articles))
    if keywords is not None:
        rows = [{"id": a["id"], "keywords": keywords.get(a["id"], []), "basis": "summary", "prompt_version": "test", "model": "test", "input_sha": "0", "error": None} for a in articles]
        snapshot.write_atomic(paths.keywords, "".join(json.dumps(row) + "\n" for row in rows).encode())
    if bodies is not None:
        rows = []
        for a in articles:
            blocks = [{"heading": "", "text": text} for text in bodies.get(a["id"], [])]
            file = json.dumps({"id": a["id"], "blocks": blocks}).encode()
            if blocks:
                snapshot.write_atomic(paths.bodies / f"{a['id']}.json", file)
            rows.append({"id": a["id"], "status": "ok" if blocks else "refused", "http_status": 200 if blocks else 403, "bytes": 1000 if blocks else 0,
                         "layer": "semantic" if blocks else None, "words": sum(len(b["text"].split()) for b in blocks), "truncated": False,
                         # A body is pinned by the hash of its file, whatever wrote it.
                         "body_sha": hashlib.sha256(file).hexdigest()[:16] if blocks else None})
        snapshot.write_atomic(paths.crawl, "".join(json.dumps(row) + "\n" for row in rows).encode())
    return paths


@pytest.fixture
def paths(tmp_path) -> Paths:
    return Paths(tmp_path)


@pytest.fixture
def corpus(paths):
    """corpus(articles, keywords=..., bodies=...) -> Paths with that corpus written."""
    return lambda articles, keywords=None, bodies=None: write_corpus(paths, articles, keywords, bodies)


def arm(paths: Paths, variant_id: str) -> index.Index:
    return index.open_arm(paths, config.VARIANTS[variant_id].columns)


@contextmanager
def serve(respond):
    """A localhost HTTP server. `respond(method, path, body) -> (status, content_type, bytes)`."""

    class Handler(BaseHTTPRequestHandler):
        def _answer(self, method: str) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            status, content_type, payload = respond(method, self.path, body)
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the client gave up first: that is what the timeout tests are about

        def do_GET(self) -> None:
            self._answer("GET")

        def do_POST(self) -> None:
            self._answer("POST")

        def log_message(self, *_) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


@contextmanager
def site(routes: dict, robots: str = "", seen: list | None = None):
    """A small publisher. A route is HTML bytes, a status code, or "slow" (answers after the crawler's timeout)."""

    def respond(method: str, path: str, _: bytes):
        if seen is not None:
            seen.append(path)
        if path == "/robots.txt":
            return 200, "text/plain", robots.encode()
        answer = routes.get(path, 404)
        if answer == "slow":
            time.sleep(1.0)
            return 200, "text/html", b"<html></html>"
        if isinstance(answer, int):
            return answer, "text/plain", b""
        return 200, "text/html; charset=utf-8", answer

    with serve(respond) as base_url:
        yield base_url


@contextmanager
def fake_ollama(answer, calls: list | None = None):
    """An Ollama that answers /api/chat with `answer(prompt)`: a list of keywords, or a raw string."""

    def respond(method: str, path: str, body: bytes):
        if path == "/api/tags":
            return 200, "application/json", json.dumps({"models": [{"name": MODEL, "digest": "f" * 64}]}).encode()
        prompt = json.loads(body)["messages"][0]["content"]
        if calls is not None:
            calls.append(prompt)
        result = answer(prompt)
        content = result if isinstance(result, str) else json.dumps({"keywords": result})
        return 200, "application/json", json.dumps({"message": {"content": content}, "prompt_eval_count": 100, "eval_count": 20, "total_duration": 250_000_000}).encode()

    with serve(respond) as base_url:
        yield base_url
