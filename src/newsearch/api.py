"""HTTP surface: three JSON endpoints and the static frontend, served by one process.

The path of a search is short on purpose:
    GET /api/search -> search_endpoint -> retrieval.search -> one SQL statement on the FTS5 index.
No network or model call happens on that path.
"""

import json
import logging
import os
import sys
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from newsearch import config, index, report, retrieval

STATIC_DIR = Path(__file__).parent / "static"

# Raw query text is user data: it stays out of the logs unless explicitly enabled for debugging.
LOG_QUERIES = os.environ.get("NEWSEARCH_LOG_QUERIES") == "1"

log = logging.getLogger("newsearch")
if not log.handlers:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


def log_event(**fields: object) -> None:
    log.info(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **fields}, ensure_ascii=False))


def create_app(articles_path: Path = config.ARTICLES_PATH, index_dir: Path = config.INDEX_DIR) -> FastAPI:
    # Resolved once: this process serves exactly one corpus version until it restarts.
    snapshot_id = index.ensure(articles_path, index_dir)
    local = threading.local()

    def current_index() -> index.Index:
        # sqlite3 connections are not shared across threads; the endpoint runs in a thread pool.
        if not hasattr(local, "index"):
            local.index = index.open_index(index_dir, snapshot_id)
        return local.index

    app = FastAPI(title="newsearch", docs_url="/api/docs", redoc_url=None)

    @app.get("/api/health")
    def health() -> dict:
        idx = current_index()
        return {
            "status": "ok",
            "corpus_version": idx.snapshot_id,
            "article_count": idx.article_count,
            "indexed_fields": ["title", "summary"],
            "tokenizer": config.TOKENIZER,
            "experiment": {"control": config.EXPERIMENT[0], "candidate": config.EXPERIMENT[1]},
            "variants": {v.id: {"label": v.label, "weights": [v.title_weight, v.summary_weight]} for v in config.VARIANTS.values()},
        }

    @app.get("/api/search")
    def search_endpoint(
        response: Response,
        q: str,
        variant: str = config.EXPERIMENT[0],
        limit: int = config.DEFAULT_LIMIT,
        offset: int = 0,
    ):
        # Bounds on q, limit and offset are enforced in retrieval.search, the one place every
        # caller goes through; a violation comes back as InvalidQuery -> 422.
        request_id = uuid.uuid4().hex
        response.headers["X-Request-ID"] = request_id
        known = variant in config.VARIANTS
        # An unknown variant is free text from the client, so it is not echoed into the log.
        event = {"event": "search", "request_id": request_id, "variant": variant if known else None, "corpus_version": snapshot_id, "query_chars": len(q)}
        if LOG_QUERIES:
            event["query"] = q

        if not known:
            log_event(**event, error="unknown_variant")
            return JSONResponse({"detail": f"unknown variant {variant!r}; known: {sorted(config.VARIANTS)}", "request_id": request_id}, status_code=422, headers={"X-Request-ID": request_id})
        try:
            result = retrieval.search(current_index(), q, config.VARIANTS[variant], limit, offset)
        except retrieval.InvalidQuery as error:
            log_event(**event, error=str(error))
            return JSONResponse({"detail": str(error), "request_id": request_id}, status_code=422, headers={"X-Request-ID": request_id})
        except Exception as error:  # logged with its request id, then surfaced as a 500: never an empty 200
            log_event(**event, error=repr(error))
            raise

        log_event(**event, duration_ms=round(result.retrieval_ms, 3), n_results=len(result.hits), error=None)
        return {
            "request_id": request_id,
            "query": result.query,
            "variant": {"id": result.variant.id, "label": result.variant.label, "weights": [result.variant.title_weight, result.variant.summary_weight]},
            "corpus_version": result.corpus_version,
            "retrieval_ms": round(result.retrieval_ms, 3),
            "limit": result.limit,
            "offset": result.offset,
            "results": [asdict(hit) for hit in result.hits],
        }

    @app.get("/api/benchmark")
    def benchmark() -> dict:
        """Latest relevance and performance runs, read from the files the benchmarks wrote."""
        perf = report.read_json(config.PERF_PATH)
        return {
            "corpus_version": snapshot_id,
            "quality": report.read_json(config.QUALITY_PATH),
            "perf": perf,
            "perf_table": report.perf_rows(perf) if perf else None,  # formatted once, shared with the README
        }

    for route in ("/", "/compare", "/evaluation"):
        app.add_api_route(route, lambda: FileResponse(STATIC_DIR / "index.html"), include_in_schema=False)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app

