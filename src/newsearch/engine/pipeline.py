"""The indexing pipeline end to end, with what each stage cost.

    feeds -> crawl -> prune -> enrich -> index (one per arm)

Stages 2 to 5 run in the Rust indexer; this module orders them, measures them from outside
and writes eval/results/reindex.json. Every stage is cached and resumable, so a second run
only pays for what changed. The report is what the Pipeline screen draws and what the verdict
uses to rank arms by indexing cost.
"""

import json
import tempfile
import time
from pathlib import Path

from newsearch import config
from newsearch.engine import disclosure, index, indexer, snapshot
from newsearch.config import Paths

INDEX_BUILDS = 5  # timed builds per arm, into a scratch directory; the median is reported


def _llama_cpu_seconds() -> float | None:
    """CPU time of Ollama's runner processes. The model also runs on the GPU, which this does
    not capture; it is reported as CPU time only."""
    try:
        import psutil
    except ImportError:
        return None
    total = 0.0
    for process in psutil.process_iter(["name", "cpu_times"]):
        if process.info["name"] in ("llama-server", "ollama", "ollama_llama_server") and process.info["cpu_times"]:
            total += process.info["cpu_times"].user + process.info["cpu_times"].system
    return total


def _enrich(paths: Paths, ollama_url: str | None) -> dict:
    before = _llama_cpu_seconds()
    report = indexer.enrich(paths, ollama_url=ollama_url)
    after = _llama_cpu_seconds()
    report["llama_cpu_s"] = round(after - before, 3) if before is not None and after is not None else None
    return report


def _build_arm(paths: Paths, variant: config.Variant) -> dict:
    """Builds the arm's real index once, then times INDEX_BUILDS more into a temp directory."""
    try:
        info = index.build(paths, variant.columns)
    except index.ArmUnavailable as reason:
        return {"available": False, "reason": str(reason)}
    wall, cpu = [], []
    for _ in range(INDEX_BUILDS):
        with tempfile.TemporaryDirectory() as scratch:
            timed = index.build(paths, variant.columns, Path(scratch))
            wall.append(timed.build_seconds)
            cpu.append(timed.cpu_seconds)
    return {
        "available": True,
        "index_id": info.index_id,
        "columns": list(variant.columns),
        "articles": info.article_count,
        "indexed_words": info.indexed_words,
        "size_bytes": info.size_bytes,
        "build_ms_median": round(1000 * sorted(wall)[len(wall) // 2], 2),
        "build_cpu_ms_median": round(1000 * sorted(cpu)[len(cpu) // 2], 2),
        "builds_timed": INDEX_BUILDS,
    }


def reindex(paths: Paths, *, network: bool = True, crawl_options: dict | None = None, ollama_url: str | None = None) -> dict:
    """Runs every stage and writes the report. `network=False` skips the crawl requests and
    reuses the page cache (prune, enrich and index still run). `crawl_options` and `ollama_url`
    are for tests; production uses the indexer's defaults."""
    started = time.perf_counter()
    snapshot_id, articles = snapshot.load(paths.articles)

    stages: dict[str, dict] = {"feeds": {"articles": len(articles), "snapshot_id": snapshot_id, "sources": len({a["source"] for a in articles})}}
    stages["crawl"] = indexer.crawl(paths, **(crawl_options or {})) if network else {"skipped": "network disabled; using the page cache"}
    stages["prune"] = indexer.prune(paths)
    stages["enrich"] = _enrich(paths, ollama_url)

    arms = {variant_id: _build_arm(paths, config.VARIANTS[variant_id]) for variant_id in config.EXPERIMENT}
    index.remove_stale(paths, {arm["index_id"] for arm in arms.values() if arm["available"]})

    # What an arm costs to index, beyond the control: the stages it alone needs. Wall seconds,
    # because the crawl is network-bound and the LLM is GPU-bound; CPU is reported per stage.
    crawl_s = stages["crawl"].get("wall_s", 0.0)
    extra = {"control": 0.0, "prose": crawl_s + stages["prune"]["wall_s"], "llm": crawl_s + stages["prune"]["wall_s"] + stages["enrich"]["wall_s"]}
    for variant_id, arm in arms.items():
        if arm["available"]:
            arm["indexing_s"] = round(extra[config.VARIANTS[variant_id].role] + arm["build_ms_median"] / 1000, 3)

    report = {
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "snapshot_id": snapshot_id,
        "wall_s": round(time.perf_counter() - started, 3),
        "indexer": "Rust (indexer/), one process per stage; CPU is the user + system time of that process",
        "stages": stages,
        "arms": arms,
        "note": "indexing_s = wall seconds of the stages only this arm needs, plus its index build. "
        "A cached stage costs almost nothing on a re-run: read the stage's own counters to see what was reused.",
    }
    snapshot.write_atomic(paths.reindex, (json.dumps(report, indent=1) + "\n").encode("utf-8"))
    return report


def trace(paths: Paths, article_id: str) -> dict | None:
    """One article followed through every stage: what each stage read and what it kept."""
    _, articles = snapshot.load(paths.articles)
    article = next((a for a in articles if a["id"] == article_id), None)
    if article is None:
        return None
    crawled = snapshot.load_by_id(paths.crawl).get(article_id)
    blocks = disclosure.read_blocks(paths, article_id)
    keywords = snapshot.load_by_id(paths.keywords).get(article_id)
    return {
        "feeds": {key: article[key] for key in ("id", "source", "title", "summary", "published_at", "url", "feeds")},
        "crawl": crawled and {key: crawled[key] for key in ("status", "http_status", "bytes")},
        "prune": crawled and {"layer": crawled["layer"], "words": crawled["words"], "truncated": crawled["truncated"],
                              "paragraphs": len(blocks) if blocks else 0, "lead": blocks[0]["text"] if blocks else None, "cached": blocks is not None},
        "enrich": keywords and {key: keywords.get(key, []) for key in ("keywords", "aliases", "questions", "basis", "model", "prompt_version", "error")},
        "index": {variant_id: list(config.VARIANTS[variant_id].columns) for variant_id in config.EXPERIMENT},
    }
