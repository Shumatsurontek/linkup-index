"""Looking one article up without reading the corpus: a read model of the snapshot files.

The stages exchange JSONL files (articles, crawl, keywords, robots, map), and those are what is
committed. A server answering "show me this article" must not parse 100,000 lines to find one:
the same rows are put in one SQLite file, keyed, and read from there.

Nothing is decided here. A row is stored as the JSON line it came from and returned as is. The
file is named after a hash of every input, written whole to a temp file and renamed, and never
modified: the same rule as an index file. It is a local cache (data/index/), rebuilt when an
input changes.
"""

import hashlib
import json
import os
import sqlite3
import threading
from pathlib import Path

from newsearch.config import Paths

# table -> (the JSONL file it mirrors, the field its rows are keyed by)
TABLES = {
    "articles": (lambda paths: paths.articles, "id"),
    "crawl": (lambda paths: paths.crawl, "id"),
    "keywords": (lambda paths: paths.keywords, "id"),
    "points": (lambda paths: paths.map_points, "id"),
    "meta": (lambda paths: paths.article_meta, "id"),
    "hosts": (lambda paths: paths.robots, "origin"),
}
INSERT_BATCH = 5_000  # rows per executemany: bounds what is held in memory while building

_lock = threading.Lock()
_resolved: dict[Path, tuple[tuple, Path]] = {}  # root -> (what the inputs looked like, the catalog made from them)


def _signature(paths: Paths) -> tuple:
    """What the input files look like on disk, without reading them. A stage replaces a file by
    renaming a new one over it, so a changed file has another inode or another time."""
    found = []
    for name, (path, _) in TABLES.items():
        try:
            stat = path(paths).stat()
            found.append((name, stat.st_ino, stat.st_size, stat.st_mtime_ns))
        except FileNotFoundError:
            found.append((name, None))
    return tuple(found)


def _build(paths: Paths, target: Path) -> None:
    tmp = target.with_name(f"{target.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    tmp.unlink(missing_ok=True)
    conn = sqlite3.connect(tmp)
    try:
        for name, (path, key) in TABLES.items():
            conn.execute(f"CREATE TABLE {name} (key TEXT PRIMARY KEY, row TEXT NOT NULL) WITHOUT ROWID")
            source = path(paths)
            if not source.exists():
                continue
            batch: list[tuple[str, str]] = []
            with open(source, encoding="utf-8") as lines:
                for line in lines:
                    line = line.rstrip("\n")
                    if line:
                        batch.append((json.loads(line)[key], line))
                    if len(batch) >= INSERT_BATCH:
                        conn.executemany(f"INSERT INTO {name} VALUES (?, ?)", batch)
                        batch.clear()
            conn.executemany(f"INSERT INTO {name} VALUES (?, ?)", batch)
        # Which host holds an article back, and why: the one lookup that would otherwise scan every host.
        conn.execute("CREATE TABLE not_requested (key TEXT PRIMARY KEY, row TEXT NOT NULL) WITHOUT ROWID")
        for (row,) in conn.execute("SELECT row FROM hosts").fetchall():
            host = json.loads(row)
            conn.executemany("INSERT OR IGNORE INTO not_requested VALUES (?, ?)", [(article_id, json.dumps(reason)) for article_id, reason in host["not_requested"].items()])
        conn.commit()
    finally:
        conn.close()
    os.replace(tmp, target)


def current(paths: Paths) -> Path:
    """The catalog of the corpus as it is now, built if an input changed since the last one.
    Costs a few `stat` calls when nothing changed."""
    signature = _signature(paths)
    with _lock:
        known = _resolved.get(paths.root)
        if known and known[0] == signature and known[1].exists():
            return known[1]
        digest = hashlib.sha256()
        for _, (path, _) in TABLES.items():
            source = path(paths)
            digest.update(b"\x00")
            if source.exists():
                with open(source, "rb") as data:
                    for chunk in iter(lambda: data.read(1 << 20), b""):
                        digest.update(chunk)
        target = paths.index / f"catalog-{digest.hexdigest()[:12]}.sqlite"
        if not target.exists():
            paths.index.mkdir(parents=True, exist_ok=True)
            _build(paths, target)
        for other in paths.index.glob("catalog-*.sqlite"):  # one corpus state, one catalog: the previous one is of no use
            if other != target:
                other.unlink(missing_ok=True)
        _resolved[paths.root] = (signature, target)
        return target


def get(paths: Paths, table: str, key: str) -> dict | str | None:
    """One row by its key, as the stage wrote it. None if there is none."""
    assert table in TABLES or table == "not_requested", table
    conn = sqlite3.connect(f"file:{current(paths)}?mode=ro", uri=True)
    try:
        found = conn.execute(f"SELECT row FROM {table} WHERE key = ?", (key,)).fetchone()
    finally:
        conn.close()
    return json.loads(found[0]) if found else None
