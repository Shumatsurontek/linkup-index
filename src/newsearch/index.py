"""Snapshot -> SQLite FTS5 index.

Index files are immutable and named after the snapshot they were built from
(`news-<snapshot_id>.sqlite`). A build writes a temp file and renames it, so an interrupted
build leaves every existing index untouched, and one process never serves two corpus versions.
"""

import os
import sqlite3
import time
from pathlib import Path
from typing import NamedTuple

from newsearch import snapshot
from newsearch.config import TOKENIZER

# Column order is part of the ranking contract: bm25(articles, title_weight, summary_weight)
# assigns weights positionally, so title and summary must stay first.
SCHEMA = f"""
CREATE VIRTUAL TABLE articles USING fts5(
    title, summary,
    id UNINDEXED, source UNINDEXED, published_at UNINDEXED, url UNINDEXED,
    tokenize = '{TOKENIZER}'
);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class Index(NamedTuple):
    """A read-only connection together with the corpus version it serves."""

    conn: sqlite3.Connection
    snapshot_id: str
    article_count: int


class BuildInfo(NamedTuple):
    snapshot_id: str
    path: Path
    article_count: int
    build_seconds: float
    size_bytes: int


def index_path(index_dir: Path, snapshot_id: str) -> Path:
    return index_dir / f"news-{snapshot_id}.sqlite"


def build(articles_path: Path, index_dir: Path) -> BuildInfo:
    """Builds the index for the snapshot at `articles_path`. Timed from reading the local
    snapshot to the renamed, queryable file; no network is involved."""
    started = time.perf_counter()
    snapshot_id, articles = snapshot.load(articles_path)
    index_dir.mkdir(parents=True, exist_ok=True)
    final = index_path(index_dir, snapshot_id)
    tmp = final.with_name(final.name + ".tmp")
    tmp.unlink(missing_ok=True)

    conn = sqlite3.connect(tmp)
    try:
        conn.executescript(SCHEMA)
        # Articles arrive sorted by id; inserting in that order keeps builds byte-comparable.
        conn.executemany(
            "INSERT INTO articles (title, summary, id, source, published_at, url) VALUES (?, ?, ?, ?, ?, ?)",
            [(a["title"], a["summary"], a["id"], a["source"], a["published_at"], a["url"]) for a in articles],
        )
        conn.executemany(
            "INSERT INTO meta (key, value) VALUES (?, ?)",
            [("snapshot_id", snapshot_id), ("article_count", str(len(articles))), ("tokenizer", TOKENIZER)],
        )
        conn.execute("INSERT INTO articles (articles) VALUES ('optimize')")
        conn.commit()
    finally:
        conn.close()
    os.replace(tmp, final)
    return BuildInfo(snapshot_id, final, len(articles), time.perf_counter() - started, final.stat().st_size)


def ensure(articles_path: Path, index_dir: Path) -> str:
    """Returns the snapshot id, building its index if missing. Superseded index files are
    removed afterwards (a server still holding one open keeps reading it until it restarts)."""
    snapshot_id = snapshot.content_id(articles_path.read_bytes())
    current = index_path(index_dir, snapshot_id)
    if not current.exists():
        build(articles_path, index_dir)
    for stale in index_dir.glob("news-*.sqlite*"):
        if stale != current:
            stale.unlink()
    return snapshot_id


def open_index(index_dir: Path, snapshot_id: str) -> Index:
    conn = sqlite3.connect(f"file:{index_path(index_dir, snapshot_id)}?mode=ro", uri=True)
    meta = dict(conn.execute("SELECT key, value FROM meta"))
    assert meta["snapshot_id"] == snapshot_id, "index file does not match its name"
    assert meta["tokenizer"] == TOKENIZER, "index built with a different tokenizer; rebuild it"
    return Index(conn, snapshot_id, int(meta["article_count"]))
