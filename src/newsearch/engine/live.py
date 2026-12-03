"""A corpus that refreshes itself, at two speeds.

    every tick   feeds -> snapshot -> indexes -> topic map (new articles placed)
    slow ticks   + crawl of the new articles -> their text in the prose index, topics remade

A feed gives a title and a summary at once; the article's text needs a polite crawl. So the
corpus is searchable and mapped within one tick of an article appearing, and its text follows.

It runs on a root of its own (`NEWSEARCH_ROOT=live`). The repository's corpus is a benchmark:
its snapshot is what the relevance judgments, the golden ranks and the paid agent runs were
made on, and `tick` refuses to touch it.

What a tick guarantees:
- A server sees the old index files or the new ones, never a mix: the pointer
  (`data/index/current.json`) is written last, after every index it names exists.
- A stage that fails is recorded in the tick's line and the pointer is left as it was.
- Nothing grows without bound: articles by a retention rule, the caches by what the snapshot
  still holds, index files to the last generations, the log of ticks to a number of lines.
"""

import fcntl
import json
import time
from contextlib import contextmanager
from pathlib import Path

from newsearch import config
from newsearch.config import Paths
from newsearch.engine import index, indexer, ingest, snapshot

RETENTION = ingest.Retention(days=30, max_articles=20_000)
RUNS_MAX_LINES = 2_000  # about three weeks of ticks at one every 15 minutes
GENERATIONS_KEPT = 2  # index files of the current pointer and of the one before: a server mid-switch still finds its files
# A crawler that comes back every hour owes a host more room than one that passes once: this
# pause between two requests to a host, instead of the indexer's default. A slow tick only
# fetches what is new, so the longer pause costs little after the first one.
CRAWL_PAUSE_MS = 1000
WATCH_MIN_INTERVAL_S = 60  # feeds are not asked more often than this, whatever is passed
WATCH_MAX_TICKS = 10_000
WATCH_MAX_CONSECUTIVE_FAILURES = 3  # then the loop stops: a broken stage is not retried for ever


class LiveRootRefused(ValueError):
    """`tick` was pointed at a corpus whose snapshot must not move."""


def guard(paths: Paths) -> None:
    root = paths.root.resolve()
    if root == config.ROOT.resolve() or (config.ROOT / "followup").resolve() in (root, *root.parents) or paths.judgments.exists():
        raise LiveRootRefused(f"{root} is a benchmark corpus: its snapshot is what the judgments and the recorded runs were made on. "
                              "Use a root of its own, for example NEWSEARCH_ROOT=live.")


@contextmanager
def _one_at_a_time(paths: Paths):
    """Two ticks on one root would each rewrite the snapshot under the other. Yields False,
    without waiting, when another holds the lock."""
    paths.index.mkdir(parents=True, exist_ok=True)
    with open(paths.index / ".tick.lock", "w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True


def read_pointer(paths: Paths) -> dict | None:
    try:
        return json.loads(paths.current.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def runs(paths: Paths, last: int = RUNS_MAX_LINES) -> list[dict]:
    """The most recent ticks, oldest first."""
    if not paths.runs.exists():
        return []
    return [json.loads(line) for line in paths.runs.read_text(encoding="utf-8").splitlines()[-last:]]


def _record(paths: Paths, line: dict) -> None:
    kept = [*runs(paths, RUNS_MAX_LINES - 1), line]
    snapshot.write_atomic(paths.runs, "".join(json.dumps(row, sort_keys=True) + "\n" for row in kept).encode("utf-8"))


def _forget(paths: Paths, article_ids: set[str]) -> int:
    """Drops from the local caches what the snapshot no longer holds: pages, bodies, crawl log rows."""
    dropped = 0
    for directory, suffix in ((paths.pages, ".html.gz"), (paths.bodies, ".json")):
        for file in directory.glob(f"*{suffix}") if directory.exists() else ():
            if file.name.removesuffix(suffix) not in article_ids and not file.name.startswith("_"):
                file.unlink()
                dropped += 1
    log = paths.pages / "_fetch.json"
    if log.exists():
        rows = json.loads(log.read_text(encoding="utf-8"))
        kept = {article_id: row for article_id, row in rows.items() if article_id in article_ids}
        if len(kept) != len(rows):
            snapshot.write_atomic(log, json.dumps(kept, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return dropped


def _map(paths: Paths, remake: bool) -> dict:
    """New articles get a vector and a place. On a slow tick, or when there is no map yet, the
    topics are made again from the whole corpus."""
    embedded = indexer.embed(paths, config.MAP_SOURCE, refit=remake)
    placed = indexer.topic_map(paths, config.MAP_SOURCE, assign=not remake)
    return {"source": config.MAP_SOURCE, "remade": remake, "embedded": embedded["embedded_this_run"], "failed": embedded["failed"],
            "assigned": placed.get("assigned"), "clusters": placed.get("clusters"), "without_vector": placed["without_vector"]}


def tick(paths: Paths, *, slow: bool, feeds: tuple[ingest.Feed, ...] | None = None, retention: ingest.Retention = RETENTION,
         crawl_options: dict | None = None, now: float | None = None) -> dict:
    """One refresh. NETWORK. Returns the line it appended to the log of ticks; `error` is set
    when a stage failed, and the pointer then still names the previous index files."""
    guard(paths)
    with _one_at_a_time(paths) as alone:
        if not alone:
            return {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "skipped": "another tick is running on this root"}
        started = time.perf_counter()
        line: dict = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "slow": slow, "error": None}
        previous = read_pointer(paths)
        try:
            if feeds is None:
                feeds = ingest.corpus_feeds(paths.root)
            fed = ingest.refresh(paths.articles, paths.manifest, feeds, state_path=paths.feed_state, retention=retention, now=now)
            line |= {"snapshot_id": fed["snapshot_id"], "articles": fed["article_count"], "added": fed["added"], "removed": fed["removed"], "left_out": fed["left_out"],
                     "feeds": {"read": sum(1 for feed in fed["feeds"] if not feed["error"] and not feed.get("not_modified")),
                               "not_modified": sum(1 for feed in fed["feeds"] if feed.get("not_modified")), "failed": [feed["key"] for feed in fed["feeds"] if feed["error"]]}}
            if fed["unchanged"] and not slow and previous is not None:
                line["unchanged"] = True  # nothing new, nothing forgotten: what is served stands
            else:
                if slow:
                    crawled = indexer.crawl(paths, **(crawl_options or {"delay_ms": CRAWL_PAUSE_MS}))
                    line["crawl"] = {"statuses": crawled["statuses"], "requested": crawled["requested_this_run"], "wall_s": round(crawled["wall_s"], 2)}
                # Every tick: prune gives each new article its line in crawl.jsonl, which the prose index needs to be whole.
                pruned = indexer.prune(paths)
                line["with_text"] = pruned["with_body"]
                arms, unavailable = index.resolve(paths)
                assert config.EXPERIMENT[0] in arms, "the control arm needs only the snapshot and must always build"
                try:  # the map is drawn from the corpus; it does not decide what a search returns
                    line["map"] = _map(paths, remake=slow or not paths.map_points.exists())
                except (indexer.ArmUnavailable, RuntimeError) as failure:
                    line["map"] = {"error": str(failure)[:300]}
                # Last: only now does a server learn there is something newer.
                pointer = {"generation": (previous or {}).get("generation", 0) + 1, "snapshot_id": fed["snapshot_id"], "arms": arms, "unavailable": unavailable, "written_at": line["at"]}
                snapshot.write_atomic(paths.current, (json.dumps(pointer, indent=1, sort_keys=True) + "\n").encode("utf-8"))
                index.remove_stale(paths, set(arms.values()) | set((previous or {}).get("arms", {}).values()))
                line["generation"] = pointer["generation"]
                line["arms"] = sorted(arms)
                if fed["removed"]:
                    line["cache_files_dropped"] = _forget(paths, {article["id"] for article in snapshot.load(paths.articles)[1]})
        except Exception as failure:  # recorded with the tick, and returned: the loop decides whether to go on
            line["error"] = f"{type(failure).__name__}: {str(failure)[:300]}"
        line["wall_s"] = round(time.perf_counter() - started, 2)
        _record(paths, line)
        return line


def watch(paths: Paths, *, ticks: int, interval_s: float, slow_every: int, sleep=time.sleep, on_tick=None, **options) -> list[dict]:
    """`ticks` refreshes, `interval_s` apart, every `slow_every`-th one slow (the first always is).
    Bounded on purpose: it ends, and it stops early after too many failures in a row.
    `on_tick` is called with each tick's line as soon as it is written."""
    if not 1 <= ticks <= WATCH_MAX_TICKS:
        raise ValueError(f"ticks must be between 1 and {WATCH_MAX_TICKS}")
    if interval_s < WATCH_MIN_INTERVAL_S:
        raise ValueError(f"interval must be at least {WATCH_MIN_INTERVAL_S} s: feeds are not asked more often")
    if slow_every < 1:
        raise ValueError("slow-every must be at least 1")
    guard(paths)
    lines, failures = [], 0
    for number in range(ticks):
        if number:
            sleep(interval_s)
        line = tick(paths, slow=number % slow_every == 0, **options)
        lines.append(line)
        if on_tick:
            on_tick(line)
        failures = failures + 1 if line.get("error") else 0
        if failures >= WATCH_MAX_CONSECUTIVE_FAILURES:
            break
    return lines
