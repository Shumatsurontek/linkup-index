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
from newsearch.engine import catalog, disclosure, index, indexer, snapshot
from newsearch.config import Paths

INDEX_BUILDS = 5  # timed builds per arm, into a scratch directory; the median is reported
# What a surface shows of a host's line of robots.jsonl (written by `robots.rs` `host_record`).
ROBOTS_FIELDS = ("origin", "outcome", "http_status", "error", "group", "rules", "crawl_delay_s", "truncated")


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
    article = catalog.get(paths, "articles", article_id)
    if article is None:
        return None
    crawled = catalog.get(paths, "crawl", article_id)
    blocks = disclosure.read_blocks(paths, article_id)
    keywords = catalog.get(paths, "keywords", article_id)
    host = catalog.get(paths, "hosts", snapshot.origin(article["url"]))
    return {
        "feeds": {key: article[key] for key in ("id", "source", "title", "summary", "published_at", "url", "feeds")},
        # What the host's robots.txt answered the crawler, and whether it holds this article back.
        "robots": host and {**{key: host[key] for key in ROBOTS_FIELDS}, "reason": host["not_requested"].get(article_id)},
        # Only for an article harvested from an archive: its language and where its page came from.
        "meta": catalog.get(paths, "meta", article_id),
        "crawl": crawled and {key: crawled[key] for key in ("status", "http_status", "bytes")},
        "prune": crawled and {"layer": crawled["layer"], "words": crawled["words"], "truncated": crawled["truncated"],
                              "paragraphs": len(blocks) if blocks else 0, "lead": blocks[0]["text"] if blocks else None, "cached": blocks is not None},
        "enrich": keywords and {key: keywords.get(key, []) for key in ("keywords", "aliases", "questions", "basis", "model", "prompt_version", "error")},
        "index": {variant_id: list(config.VARIANTS[variant_id].columns) for variant_id in config.EXPERIMENT},
    }


def stats(paths: Paths) -> dict:
    """What the corpus holds, counted from the files the stages wrote: articles, how many have
    text, what the crawl answered per publisher and what each host's robots.txt said.
    Read from the snapshot, never from the manifest, which is documentation."""
    snapshot_id, articles = snapshot.load(paths.articles)
    crawled = snapshot.load_by_id(paths.crawl)
    hosts = snapshot.load_hosts(paths.robots)
    publishers: dict[tuple[str, str], dict] = {}
    for article in articles:
        origin = snapshot.origin(article["url"])
        row = publishers.setdefault((article["source"], origin), {"source": article["source"], "origin": origin, "articles": 0, "with_text": 0, "statuses": {}})
        answer = crawled.get(article["id"], {})
        status = answer.get("status", "not_crawled")
        row["articles"] += 1
        row["with_text"] += answer.get("body_sha") is not None
        row["statuses"][status] = row["statuses"].get(status, 0) + 1
    for (_, origin), row in publishers.items():
        host = hosts.get(origin)
        row["robots"] = host and {**{key: host[key] for key in ROBOTS_FIELDS}, "not_requested": len(host["not_requested"])}
    statuses: dict[str, int] = {}
    for row in publishers.values():
        for status, count in row["statuses"].items():
            statuses[status] = statuses.get(status, 0) + count
    dates = sorted(article["published_at"] for article in articles if article["published_at"])
    languages: dict[str, int] = {}
    for row in snapshot.load_by_id(paths.article_meta).values():
        languages[row["language"]] = languages.get(row["language"], 0) + 1
    harvested = json.loads(paths.harvest_state.read_text(encoding="utf-8")) if paths.harvest_state.exists() else None
    listed = sorted(publishers.values(), key=lambda row: (-row["articles"], row["source"], row["origin"]))
    return {
        "snapshot_id": snapshot_id,
        "articles": len(articles),
        "with_text": sum(row["with_text"] for row in publishers.values()),
        "crawled": bool(crawled),  # false after a clone of a corpus nobody crawled: every status is `not_crawled`
        "robots_read": bool(hosts),
        "statuses": dict(sorted(statuses.items())),
        "published": {"first": dates[0], "last": dates[-1]} if dates else None,
        "publishers": listed[: config.STATS_MAX_PUBLISHERS], "publishers_total": len(listed),
        # Only for a corpus harvested from an archive: its languages, and every page that did not become an article, by reason.
        "languages": dict(sorted(languages.items(), key=lambda found: (-found[1], found[0]))) or None,
        "harvest": harvested and {"files_read": sum(1 for entry in harvested["files"].values() if entry["error"] is None), "pages_seen": harvested["responses"], "refused": harvested["refused"]},
    }
