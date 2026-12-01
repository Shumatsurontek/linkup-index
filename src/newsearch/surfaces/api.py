"""HTTP surface: JSON endpoints and the static frontend, served by one process.

The path of a search is short on purpose:
    GET /api/search -> search_endpoint -> retrieval.search -> one SQL statement on one FTS5 index.
No network or model call happens on that path: the LLM ran at indexing time, not at query time.
"""

import json
import logging
import os
import sys
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from newsearch import config
from newsearch.engine import disclosure, index, pipeline, retrieval, snapshot
from newsearch.benchmarks import agentbench, evaluation, report
from newsearch.config import Paths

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


def create_app(paths: Paths = config.PATHS) -> FastAPI:
    # Resolved once: this process serves one index per arm until it restarts. An arm whose
    # inputs are not on this machine is reported as unavailable, with the command that fixes it.
    arms: dict[str, str] = {}
    unavailable: dict[str, str] = {}
    for variant in config.VARIANTS.values():
        try:
            arms[variant.id] = index.ensure(paths, variant.columns)
        except index.ArmUnavailable as reason:
            unavailable[variant.id] = str(reason)
    assert config.EXPERIMENT[0] in arms, "the control arm needs only the committed snapshot and must always build"
    local = threading.local()

    def arm(variant_id: str) -> index.Index:
        # sqlite3 connections are not shared across threads; endpoints run in a thread pool.
        if not hasattr(local, "indexes"):
            local.indexes = {}
        if variant_id not in local.indexes:
            local.indexes[variant_id] = index.open_index(paths, arms[variant_id])
        return local.indexes[variant_id]

    def error(status: int, detail: str, request_id: str | None = None) -> JSONResponse:
        headers = {"X-Request-ID": request_id} if request_id else None
        return JSONResponse({"detail": detail, "request_id": request_id}, status_code=status, headers=headers)

    app = FastAPI(title="newsearch", docs_url="/api/docs", redoc_url=None)

    @app.get("/api/health")
    def health() -> dict:
        control = arm(config.EXPERIMENT[0])
        return {
            "status": "ok",
            "corpus_version": control.snapshot_id,
            "article_count": control.article_count,
            "tokenizer": config.TOKENIZER,
            "experiment": {"control": config.EXPERIMENT[0], "candidates": list(config.EXPERIMENT[1:])},
            "variants": {
                v.id: {"label": v.label, "role": v.role, "columns": list(v.columns), "weights": list(v.weights),
                       "available": v.id in arms, "index_id": arms.get(v.id), "reason": unavailable.get(v.id)}
                for v in config.VARIANTS.values()
            },
            "limits": {"query_chars": config.MAX_QUERY_CHARS, "query_words": config.MAX_QUERY_TOKENS, "limit": config.MAX_LIMIT, "passage_budget_tokens": config.PASSAGE_BUDGET_TOKENS},
        }

    @app.get("/api/search")
    def search_endpoint(response: Response, q: str, variant: str = config.EXPERIMENT[0], limit: int = config.DEFAULT_LIMIT, offset: int = 0, level: int = 1):
        # Bounds on q, limit and offset are enforced in retrieval.search, the one place every
        # caller goes through; a violation comes back as InvalidQuery -> 422.
        request_id = uuid.uuid4().hex
        response.headers["X-Request-ID"] = request_id
        known = variant in config.VARIANTS
        # An unknown variant is free text from the client, so it is not echoed into the log.
        event = {"event": "search", "request_id": request_id, "variant": variant if known else None, "query_chars": len(q), "level": level}
        if LOG_QUERIES:
            event["query"] = q

        if not known:
            log_event(**event, error="unknown_variant")
            return error(422, f"unknown variant {variant!r}; known: {sorted(config.VARIANTS)}", request_id)
        if variant not in arms:
            log_event(**event, error="arm_unavailable")
            return error(503, f"{variant} is unavailable: {unavailable[variant]}", request_id)
        if level not in disclosure.LEVELS:
            log_event(**event, error="invalid_level")
            return error(422, f"level must be one of {list(disclosure.LEVELS)}; passages and full text are per-article requests", request_id)
        try:
            result = retrieval.search(arm(variant), q, config.VARIANTS[variant], limit, offset)
        except retrieval.InvalidQuery as invalid:
            log_event(**event, error=str(invalid))
            return error(422, str(invalid), request_id)
        except Exception as failure:  # logged with its request id, then surfaced as a 500: never an empty 200
            log_event(**event, error=repr(failure))
            raise

        cards = [disclosure.card(hit, level) for hit in result.hits]
        log_event(**event, corpus_version=result.corpus_version, index_id=result.index_id, duration_ms=round(result.retrieval_ms, 3), n_results=len(cards), error=None)
        return {
            "request_id": request_id,
            "query": result.query,
            "variant": {"id": result.variant.id, "label": result.variant.label, "role": result.variant.role, "columns": list(result.variant.columns), "weights": list(result.variant.weights)},
            "corpus_version": result.corpus_version,
            "index_id": result.index_id,
            "retrieval_ms": round(result.retrieval_ms, 3),
            # A long query is read as a written request: these are the terms it was reduced to.
            "focused": result.focused,
            "terms": result.terms,
            "limit": result.limit,
            "offset": result.offset,
            "level": level,
            "tokens_estimate": sum(card["tokens_estimate"] for card in cards),
            "results": cards,
        }

    @app.get("/api/articles/{article_id}/passages")
    def passages(article_id: str, q: str = ""):
        """Level 2: the paragraphs of this article that answer the query, within the budget."""
        if len(q) > config.MAX_QUERY_CHARS:
            return error(422, f"query longer than {config.MAX_QUERY_CHARS} characters")
        try:
            blocks = disclosure.load_body(paths, article_id)
        except disclosure.BodyUnavailable as reason:
            return {"article_id": article_id, "level": 2, "available": False, "reason": str(reason)}
        return {"article_id": article_id, "level": 2, "available": True, **disclosure.passages(blocks, q)}

    @app.get("/api/articles/{article_id}/body")
    def body(article_id: str):
        """Level 3: the whole pruned article, from the local cache."""
        try:
            blocks = disclosure.load_body(paths, article_id)
        except disclosure.BodyUnavailable as reason:
            return {"article_id": article_id, "level": 3, "available": False, "reason": str(reason)}
        return {"article_id": article_id, "level": 3, "available": True, **disclosure.body(blocks)}

    @app.get("/api/articles/{article_id}/levels")
    def levels(article_id: str, q: str = ""):
        """One article at every disclosure level: what a caller receives as it asks for more."""
        if len(q) > config.MAX_QUERY_CHARS:
            return error(422, f"query longer than {config.MAX_QUERY_CHARS} characters")
        article = next((a for a in snapshot.load(paths.articles)[1] if a["id"] == article_id), None)
        if article is None:
            return error(404, "unknown article id")
        return {"article_id": article_id, "query": q, "levels": disclosure.levels(paths, article, snapshot.load_by_id(paths.keywords).get(article_id), q)}

    @app.get("/api/articles/{article_id}/trace")
    def trace(article_id: str):
        """One article followed through the indexing stages."""
        found = pipeline.trace(paths, article_id)
        return found if found else error(404, "unknown article id")

    @app.get("/api/benchmark")
    def benchmark() -> dict:
        """Latest runs, read from the files the benchmarks wrote, and the verdict they imply."""
        quality, perf, reindex, agent = report.read_json(paths.quality), report.read_json(paths.perf), report.read_json(paths.reindex), report.read_json(paths.agent)
        return {
            "corpus_version": arm(config.EXPERIMENT[0]).snapshot_id,
            "serving_index_ids": arms,
            "quality": quality,
            "perf": perf,
            "perf_table": report.perf_rows(perf) if perf else None,  # formatted once, shared with the README
            "reindex": reindex,
            "decision": evaluation.decide(quality, perf, reindex),
            # What one article and one query cost: the inputs of the cost simulator.
            "unit_costs": report.unit_costs(reindex, perf) if reindex and perf else None,
            # What an agent answered through each index, graded blind, and where the grade moved.
            "agent": agent,
            "agent_changes": agentbench.changed(agent) if agent else None,
            "agent_better": agentbench.better_than_control(agent) if agent else None,
        }

    for route in ("/", "/compare", "/pipeline", "/evaluation"):
        app.add_api_route(route, lambda: FileResponse(STATIC_DIR / "index.html"), include_in_schema=False)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app
