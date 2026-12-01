"""The read side of stage 5: opening the FTS5 index of an arm.

Index files are built by the Rust indexer (`indexer/src/index.rs`), one per set of indexed
columns, and named `news-<index_id>.sqlite` after a hash of everything they contain. They are
immutable: this module only finds, opens and garbage-collects them.
"""

import sqlite3
from pathlib import Path
from typing import NamedTuple

from newsearch import indexer
from newsearch.config import TOKENIZER, Paths
from newsearch.indexer import ArmUnavailable

__all__ = ["ArmUnavailable", "BuildInfo", "Index", "KEYWORD_SEPARATOR", "build", "ensure", "index_path", "open_arm", "open_index", "remove_stale"]

# How the indexer joins an article's keywords in the `keywords` column.
KEYWORD_SEPARATOR = "\n"


class Index(NamedTuple):
    conn: sqlite3.Connection
    snapshot_id: str
    index_id: str
    article_count: int
    columns: tuple[str, ...]


class BuildInfo(NamedTuple):
    index_id: str
    path: Path
    article_count: int
    build_seconds: float
    cpu_seconds: float
    size_bytes: int
    indexed_words: int


def index_path(paths: Paths, index_id: str) -> Path:
    return paths.index / f"news-{index_id}.sqlite"


def build(paths: Paths, columns: tuple[str, ...], directory: Path | None = None) -> BuildInfo:
    """Builds the index for these columns. Timed by the indexer from reading its inputs to the
    renamed, queryable file. Raises ArmUnavailable if an input is missing."""
    report = indexer.index(paths, columns, out=directory)
    return BuildInfo(report["index_id"], Path(report["path"]), report["article_count"], report["build_seconds"], report["cpu_s"], report["size_bytes"], report["indexed_words"])


def ensure(paths: Paths, columns: tuple[str, ...]) -> str:
    """Returns the index id for these columns, building the file only if it is missing."""
    return indexer.index(paths, columns, if_missing=True)["index_id"]


def remove_stale(paths: Paths, keep: set[str]) -> None:
    """Deletes index files no current arm uses. A server still holding one keeps reading it."""
    for file in paths.index.glob("news-*.sqlite*"):
        if file.name.removeprefix("news-").split(".")[0] not in keep:
            file.unlink()


def open_index(paths: Paths, index_id: str) -> Index:
    conn = sqlite3.connect(f"file:{index_path(paths, index_id)}?mode=ro", uri=True)
    meta = dict(conn.execute("SELECT key, value FROM meta"))
    assert meta["index_id"] == index_id, "index file does not match its name"
    assert meta["tokenizer"] == TOKENIZER, "index built with a different tokenizer; rebuild it"
    return Index(conn, meta["snapshot_id"], index_id, int(meta["article_count"]), tuple(meta["columns"].split(",")))


def open_arm(paths: Paths, columns: tuple[str, ...]) -> Index:
    return open_index(paths, ensure(paths, columns))
