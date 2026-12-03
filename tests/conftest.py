"""Shared builders. Every test corpus lives under a temp root, with the same layout as the repo.

The indexing stages run in the Rust indexer, a separate process, so anything they fetch is
served by a real HTTP server on localhost: a small news site, or a fake Ollama.
"""

import gzip
import hashlib
import json
import struct
import threading
import time
from contextlib import contextmanager
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from newsearch import config
from newsearch.engine import index, retrieval, snapshot
from newsearch.config import Paths

MODEL = "gemma4-e2b-q4:latest"  # must match indexer/src/enrich.rs
EMBED_MODEL = "bge-m3:latest"  # must match indexer/src/embed.rs (OLLAMA_MODELS)


def read_vectors(path) -> dict[str, dict]:
    """A vector file of the indexer's `embed` stage, as `{id: row}` with each row's `vector` (None when it has none)."""
    data = path.read_bytes()
    assert data[:8] == b"NSVEC001"
    index_len, dims = struct.unpack("<QQ", data[8:24])
    rows = [json.loads(line) for line in data[24:24 + index_len].decode().splitlines()]
    floats = data[24 + index_len:]
    return {row["id"]: {**row, "vector": None if row["row"] is None else list(struct.unpack_from(f"<{dims}f", floats, 4 * dims * row["row"]))} for row in rows}


def fake_vector(text: str) -> list[float]:
    """What the fake embedding model answers: a direction per topic word, not normalised
    (the stage must not rely on the server for that)."""
    words = text.lower().split()
    return [3.0 * sum(word.startswith(topic) for word in words) + 0.1 for topic in ("strike", "budget", "storm", "chess")]
FAST_CRAWL = {"delay_ms": 0, "timeout_ms": 150, "total_timeout_ms": 300}
DRIP = "drip"  # a response sent one byte every 50 ms: each read succeeds, the request never ends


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
                if content_type == DRIP:  # a host that answers one byte at a time, for longer than any request should last
                    for byte in b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nX-Slow: " + b"x" * 40:
                        self.wfile.write(bytes([byte]))
                        self.wfile.flush()
                        time.sleep(0.05)
                    return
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
def site(routes: dict, robots="", seen: list | None = None):
    """A small publisher. A route is HTML bytes, a status code, "slow" (answers after the crawler's
    timeout) or "drip" (answers at once, one byte at a time, for seconds).
    `robots` is the text of its robots.txt, a status code it answers instead, or a function
    returning either: a publisher whose robots.txt changes between two crawls."""

    def respond(method: str, path: str, _: bytes):
        if seen is not None:
            seen.append(path)
        if path == "/robots.txt":
            current = robots() if callable(robots) else robots
            return (current, "text/plain", b"") if isinstance(current, int) else (200, "text/plain", current.encode())
        answer = routes.get(path, 404)
        if answer == "drip":
            return 200, DRIP, b""
        if answer == "slow":
            time.sleep(1.0)
            return 200, "text/html", b"<html></html>"
        if isinstance(answer, int):
            return answer, "text/plain", b""
        return 200, "text/html; charset=utf-8", answer

    with serve(respond) as base_url:
        yield base_url


ARTICLE_PAGE = ("<html><body><article>" + "".join(f"<p>Enough words to be paragraph {i} of an article, with a second clause to make it long.</p>" for i in range(6)) + "</article></body></html>").encode()


@contextmanager
def newsroom(items: list[dict], seen: list | None = None):
    """A publisher whose feed changes: `items` ({"slug", "title", "summary", "published": epoch
    seconds or None}) is read at every request, so a test adds an article by appending to it.
    The feed carries an ETag and answers 304 to a reader that already has it; each item has a page."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            base = f"http://127.0.0.1:{self.server.server_port}"
            if seen is not None:
                seen.append((self.path, self.headers.get("If-None-Match")))
            if self.path == "/feed.xml":
                entries = "".join(f"<item><title>{item['title']}</title><link>{base}/{item['slug']}</link><description>{item['summary']}</description>"
                                  + (f"<pubDate>{formatdate(item['published'], usegmt=True)}</pubDate>" if item["published"] else "") + "</item>" for item in items)
                body = f'<rss version="2.0"><channel>{entries}</channel></rss>'.encode()
                etag = f'"{hashlib.sha256(body).hexdigest()[:16]}"'
                if self.headers.get("If-None-Match") == etag:
                    return self._send(304, "application/rss+xml", b"", etag)
                return self._send(200, "application/rss+xml", body, etag)
            if self.path == "/robots.txt":
                return self._send(200, "text/plain", b"User-agent: *\nAllow: /")
            known = self.path.lstrip("/") in {item["slug"] for item in items}
            self._send(200 if known else 404, "text/html; charset=utf-8", ARTICLE_PAGE if known else b"")

        def _send(self, status: int, content_type: str, payload: bytes, etag: str | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            if etag:
                self.send_header("ETag", etag)
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


def news_page(title: str, seed: str, lang: str = "en", published: str | None = "2026-11-16T13:30:00+01:00", words: int = 240, kind: str | None = "article", extra: str = "") -> bytes:
    """A publisher's page as an archive holds it: what it declares in its head, and a text made
    of `words` words that only this `seed` produces."""
    text = [f"{seed}{i}" for i in range(words)]
    paragraphs = "".join(f"<p>{' '.join(text[at:at + 24])}.</p>" for at in range(0, words, 24))
    head = f'<title>{title}</title><meta property="og:title" content="{title}"><meta name="description" content="About {title}"><meta property="og:site_name" content="The {seed.title()} Post">'
    head += (f'<meta property="og:type" content="{kind}">' if kind else "") + (f'<meta property="article:published_time" content="{published}">' if published else "")
    return f'<!doctype html><html lang="{lang}"><head><meta charset="utf-8">{head}</head><body><nav>Home World</nav><article><h1>{title}</h1>{extra}{paragraphs}</article></body></html>'.encode()


def warc(responses: list[tuple[str, int, str, bytes]]) -> bytes:
    """A WARC file as Common Crawl writes one: each record its own gzip member. A response is
    (URL, HTTP status, content type, body)."""
    def member(kind: str, headers: dict, block: bytes) -> bytes:
        head = "WARC/1.0\r\n" + "".join(f"{name}: {value}\r\n" for name, value in {"WARC-Type": kind, **headers, "Content-Length": len(block)}.items()) + "\r\n"
        return gzip.compress(head.encode() + block + b"\r\n\r\n")

    out = member("warcinfo", {}, b"software: test")
    for number, (url, status, content_type, body) in enumerate(responses):
        http = f"HTTP/1.1 {status} \r\ncontent-type: {content_type}\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body
        out += member("request", {"WARC-Target-URI": url}, b"GET / HTTP/1.1\r\n\r\n")
        out += member("response", {"WARC-Target-URI": url, "WARC-Record-ID": f"<urn:uuid:{number:04d}>", "WARC-Date": "2026-11-16T12:35:57Z"}, http)
    return out


@contextmanager
def archive(files: dict[str, bytes], month: str = "2026/11"):
    """Common Crawl's news archive, with these files listed for the month."""
    listing = gzip.compress("".join(f"crawl-data/CC-NEWS/{month}/{name}\n" for name in files).encode())

    def respond(method: str, path: str, _: bytes):
        if path == f"/crawl-data/CC-NEWS/{month}/warc.paths.gz":
            return 200, "application/gzip", listing
        name = path.rsplit("/", 1)[-1]
        return (200, "application/gzip", files[name]) if name in files else (404, "text/plain", b"")

    with serve(respond) as base_url:
        yield base_url


@contextmanager
def fake_ollama(answer, calls: list | None = None):
    """An Ollama that answers /api/chat with `answer(prompt)`: a list of keywords, or a raw string,
    and /api/embed with `fake_vector` of each text."""

    def respond(method: str, path: str, body: bytes):
        if path == "/api/tags":
            return 200, "application/json", json.dumps({"models": [{"name": MODEL, "digest": "f" * 64}, {"name": EMBED_MODEL, "digest": "e" * 64}]}).encode()
        if path == "/api/embed":
            request = json.loads(body)
            if calls is not None:
                calls.append(request)
            # Like Ollama with truncate=false: a text past the context is an error for the whole request.
            if any("TOO LONG FOR THE CONTEXT" in text for text in request["input"]):
                return 400, "application/json", json.dumps({"error": "the input length exceeds the context length"}).encode()
            return 200, "application/json", json.dumps({"model": request["model"], "embeddings": [fake_vector(text) for text in request["input"]], "prompt_eval_count": 7 * len(request["input"])}).encode()
        prompt = json.loads(body)["messages"][0]["content"]
        if calls is not None:
            calls.append(prompt)
        result = answer(prompt)
        content = result if isinstance(result, str) else json.dumps({"keywords": result})
        return 200, "application/json", json.dumps({"message": {"content": content}, "prompt_eval_count": 100, "eval_count": 20, "total_duration": 250_000_000}).encode()

    with serve(respond) as base_url:
        yield base_url
