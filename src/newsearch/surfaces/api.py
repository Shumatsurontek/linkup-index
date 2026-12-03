"""HTTP surface: JSON endpoints and the static frontend, served by one process.

The path of a search is short on purpose:
    GET /api/search -> search_endpoint -> retrieval.search -> one SQL statement on one FTS5 index.
No network or model call happens on that path: the LLM ran at indexing time, not at query time.
"""

import json
import logging
import os
import sqlite3
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from newsearch import config
from newsearch.engine import catalog, disclosure, graph, index, live, pipeline, retrieval, topicmap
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


@dataclass(frozen=True)
class Serving:
    """What this process answers from, resolved together: one index file per arm, all built from
    the same snapshot. A request reads it once, so it never mixes two states of the corpus."""

    generation: int
    arms: dict[str, str]  # variant id -> index id
    unavailable: dict[str, str]  # variant id -> why, with the command that fixes it
    # Payloads computed from the corpus files once per generation (stats, ...), never per request.
    derived: dict[str, object] = field(default_factory=dict, compare=False)
    lock: threading.Lock = field(default_factory=threading.Lock, compare=False)

    def once(self, name: str, compute):
        with self.lock:
            if name not in self.derived:
                self.derived[name] = compute()
            return self.derived[name]


def _or_reason(compute):
    """The value, or the reason it cannot be had: both are worth computing once per generation."""
    try:
        return compute()
    except (graph.GraphUnavailable, topicmap.MapUnavailable) as reason:
        return reason


RUNS_SHOWN = 200  # ticks of a self-refreshing corpus returned to the Pipeline screen


def create_app(paths: Paths = config.PATHS, reload_check_s: float = config.RELOAD_CHECK_S) -> FastAPI:
    # An arm whose inputs are not on this machine is reported as unavailable, with the command
    # that fixes it.
    held = {"serving": Serving(0, *index.resolve(paths)), "checked_at": time.monotonic()}
    assert config.EXPERIMENT[0] in held["serving"].arms, "the control arm needs only the committed snapshot and must always build"
    local = threading.local()
    switching = threading.Lock()

    def current(recheck: bool = False) -> Serving:
        """What to answer from. A frozen corpus is resolved once, at startup. A corpus that
        refreshes itself writes a pointer when new index files are complete: it is read at most
        every `reload_check_s`, and the switch happens only once every file it names opens."""
        serving = held["serving"]
        if not recheck and time.monotonic() - held["checked_at"] < reload_check_s:
            return serving
        with switching:
            held["checked_at"] = time.monotonic()
            pointer = live.read_pointer(paths)  # None on a frozen corpus, or while the file is unreadable
            if pointer is None or (pointer.get("arms"), pointer.get("unavailable")) == (serving.arms, serving.unavailable):
                return serving
            try:
                assert config.EXPERIMENT[0] in pointer["arms"], "a pointer without the control arm"
                for index_id in pointer["arms"].values():
                    index.open_index(paths, index_id).conn.close()
            except Exception as failure:  # a pointer this process cannot serve: keep answering from the files it has
                log_event(event="reload", generation=serving.generation, error=repr(failure))
                return serving
            held["serving"] = Serving(serving.generation + 1, dict(pointer["arms"]), dict(pointer["unavailable"]))
            log_event(event="reload", generation=held["serving"].generation, corpus_version=pointer.get("snapshot_id"), error=None)
            return held["serving"]

    def arm(now: Serving, variant_id: str) -> index.Index:
        # sqlite3 connections are not shared across threads; endpoints run in a thread pool.
        # A thread's connections belong to one generation: they are closed, by the thread that
        # owns them, the first time it serves another.
        if getattr(local, "generation", None) != now.generation:
            for opened in getattr(local, "indexes", {}).values():
                opened.conn.close()
            local.indexes, local.generation = {}, now.generation
        if variant_id not in local.indexes:
            local.indexes[variant_id] = index.open_index(paths, now.arms[variant_id])
        return local.indexes[variant_id]

    def serving_arm(variant_id: str) -> tuple[Serving, index.Index]:
        """The current state and one of its indexes, opened. A thread that was idle through
        several refreshes may hold a state whose file is gone: it then looks at the pointer
        again, once, instead of failing the request."""
        now = current()
        try:
            return now, arm(now, variant_id)
        except sqlite3.OperationalError:
            now = current(recheck=True)
            return now, arm(now, variant_id)

    def error(status: int, detail: str, request_id: str | None = None) -> JSONResponse:
        headers = {"X-Request-ID": request_id} if request_id else None
        return JSONResponse({"detail": detail, "request_id": request_id}, status_code=status, headers=headers)

    app = FastAPI(title="newsearch", docs_url="/api/docs", redoc_url=None)

    @app.get("/api/health")
    def health() -> dict:
        now, control = serving_arm(config.EXPERIMENT[0])
        arms, unavailable = now.arms, now.unavailable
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
            "limits": {"query_chars": config.MAX_QUERY_CHARS, "query_words": config.MAX_QUERY_TOKENS, "limit": config.MAX_LIMIT, "passage_budget_tokens": config.PASSAGE_BUDGET_TOKENS,
                       "request_min_words": config.REQUEST_MIN_WORDS, "live_prefix_min_chars": config.LIVE_PREFIX_MIN_CHARS},
        }

    @app.get("/api/search")
    def search_endpoint(response: Response, q: str, variant: str = config.EXPERIMENT[0], limit: int = config.DEFAULT_LIMIT, offset: int = 0, level: int = 1, live: int = 0):
        # Bounds on q, limit and offset are enforced in retrieval.search, the one place every
        # caller goes through; a violation comes back as InvalidQuery -> 422.
        request_id = uuid.uuid4().hex
        response.headers["X-Request-ID"] = request_id
        known = variant in config.VARIANTS
        # An unknown variant is free text from the client, so it is not echoed into the log.
        # `live` separates the requests a search box sends at every keystroke from submitted searches.
        event = {"event": "search", "request_id": request_id, "variant": variant if known else None, "query_chars": len(q), "level": level, "live": live}
        if LOG_QUERIES:
            event["query"] = q
        now = current()
        arms, unavailable = now.arms, now.unavailable

        if not known:
            log_event(**event, error="unknown_variant")
            return error(422, f"unknown variant {variant!r}; known: {sorted(config.VARIANTS)}", request_id)
        if variant not in arms:
            log_event(**event, error="arm_unavailable")
            return error(503, f"{variant} is unavailable: {unavailable[variant]}", request_id)
        if level not in disclosure.LEVELS:
            log_event(**event, error="invalid_level")
            return error(422, f"level must be one of {list(disclosure.LEVELS)}; passages and full text are per-article requests", request_id)
        if live not in (0, 1):
            log_event(**event, error="invalid_live")
            return error(422, "live must be 0 or 1", request_id)
        try:
            result = retrieval.search(serving_arm(variant)[1], q, config.VARIANTS[variant], limit, offset, live=bool(live))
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
            # Search as you type: the unfinished word, matched as a beginning of word.
            "live": result.live,
            "prefix": result.prefix,
            "tokens_estimate": sum(card["tokens_estimate"] for card in cards),
            "results": cards,
        }

    @app.get("/api/search/explain")
    def explain_endpoint(q: str, variant: str = config.EXPERIMENT[0], limit: int = config.DEFAULT_LIMIT, live: int = 0):
        """The query inspector: the terms the index ranked on, how many articles each matches,
        and what each brings to every result's score. A debugging view, answered by this server
        only (the Rust server has no such endpoint), and never logged with its query."""
        now = current()
        if variant not in config.VARIANTS:
            return error(422, f"unknown variant {variant!r}; known: {sorted(config.VARIANTS)}")
        if variant not in now.arms:
            return error(503, f"{variant} is unavailable: {now.unavailable[variant]}")
        if live not in (0, 1):
            return error(422, "live must be 0 or 1")
        try:
            return retrieval.explain(serving_arm(variant)[1], q, config.VARIANTS[variant], limit, live=bool(live))
        except retrieval.InvalidQuery as invalid:
            return error(422, str(invalid))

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
        article = catalog.get(paths, "articles", article_id)
        if article is None:
            return error(404, "unknown article id")
        return {"article_id": article_id, "query": q, "levels": disclosure.levels(paths, article, catalog.get(paths, "keywords", article_id), q)}

    @app.get("/api/articles/{article_id}/trace")
    def trace(article_id: str):
        """One article followed through the indexing stages."""
        found = pipeline.trace(paths, article_id)
        return found if found else error(404, "unknown article id")

    @app.get("/api/articles/{article_id}/graph")
    def article_graph(article_id: str):
        """The index graph around one article: its terms, and the articles that share them."""
        now = current()
        if catalog.get(paths, "articles", article_id) is None:
            return error(404, "unknown article id")
        loaded = now.once("graph", lambda: _or_reason(lambda: graph.load(paths)))
        if isinstance(loaded, graph.GraphUnavailable):
            return {"article_id": article_id, "available": False, "reason": str(loaded)}
        found = graph.ego(loaded, article_id)
        if found is None:
            return {"article_id": article_id, "available": False, "reason": "the model wrote no term for this article"}
        card = lambda other: {key: catalog.get(paths, "articles", other)[key] for key in ("id", "title", "source", "published_at")}
        return {"available": True, **found, "article": card(article_id), "neighbours": [{**neighbour, **card(neighbour["id"])} for neighbour in found["neighbours"]]}

    @app.get("/api/map")
    def topic_map(topic: int | None = None):
        """The topic map as the indexer wrote it. Without `topic`: every topic and a bounded
        sample of the points. With it: that topic opened, for someone inspecting it."""
        now = current()
        loaded = now.once("map", lambda: _or_reason(lambda: topicmap.load(paths)))
        if isinstance(loaded, topicmap.MapUnavailable):
            return {"available": False, "reason": str(loaded)}
        if topic is None:
            return {"available": True, **now.once("map_overview", lambda: topicmap.overview(loaded))}
        opened = topicmap.topic(loaded, topic)
        return {"available": True, **opened} if opened else error(404, "unknown topic")

    @app.get("/api/stats")
    def stats() -> dict:
        """What the corpus holds: articles, how many have text, and per publisher what the crawl
        and the host's robots.txt answered. Counted once per generation, from the stages' files."""
        return current().once("stats", lambda: pipeline.stats(paths))

    @app.get("/api/runs")
    def runs() -> dict:
        """The refreshes of a corpus that refreshes itself, oldest first. Empty on a frozen corpus."""
        pointer = live.read_pointer(paths)
        return {"live": pointer is not None, "pointer": pointer and {key: pointer[key] for key in ("generation", "snapshot_id", "written_at")}, "runs": live.runs(paths, RUNS_SHOWN)}

    @app.get("/api/benchmark")
    def benchmark() -> dict:
        """Latest runs, read from the files the benchmarks wrote, and the verdict they imply."""
        quality, perf, reindex, agent = report.read_json(paths.quality), report.read_json(paths.perf), report.read_json(paths.reindex), report.read_json(paths.agent)
        now, control = serving_arm(config.EXPERIMENT[0])
        # Apply the keystroke ceiling only to the exact indexes measured on a completed scale run.
        scale = report.read_json(paths.scale_quality)
        submit_only = {}
        if scale and scale["snapshot_id"] == control.snapshot_id and scale["writer"]["articles"] == config.SCALE_RULE.questions:
            for arm_id, measured in scale["latency"].items():
                if now.arms.get(arm_id) == scale["index_ids"][arm_id] and measured["p95_ms"] > config.SCALE_RULE.p95_ceiling_ms:
                    submit_only[arm_id] = measured["p95_ms"]
        return {
            "corpus_version": control.snapshot_id,
            "serving_index_ids": now.arms,
            "submit_only_p95_ms": submit_only,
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
            # Which vectors the topic map is built on, and what the comparison measured.
            "map_quality": report.read_json(paths.map_quality),
        }

    for route in ("/", "/compare", "/map", "/pipeline", "/evaluation"):
        app.add_api_route(route, lambda: FileResponse(STATIC_DIR / "index.html"), include_in_schema=False)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app
