"""The read side of stage 5: opening the FTS5 index of an arm.

Index files are built by the Rust indexer (`indexer/src/index.rs`), one per set of indexed
columns, and named `news-<index_id>.sqlite` after a hash of everything they contain. They are
immutable: this module only finds, opens and garbage-collects them.
"""

import sqlite3
import time
import warnings
from pathlib import Path
from typing import NamedTuple

from newsearch.engine import indexer
from newsearch.config import TOKENIZER, VARIANTS, Paths
from newsearch.engine.indexer import ArmUnavailable

__all__ = ["ArmUnavailable", "BuildInfo", "Index", "KEYWORD_SEPARATOR", "build", "ensure", "index_path", "open_arm", "open_index", "remove_stale", "resolve"]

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


def resolve(paths: Paths) -> tuple[dict[str, str], dict[str, str]]:
    """Every registered arm: `{variant_id: index_id}` for those whose inputs are on this machine
    (built if missing), and `{variant_id: reason}`, with the command that fixes it, for the others."""
    arms: dict[str, str] = {}
    unavailable: dict[str, str] = {}
    for variant in VARIANTS.values():
        try:
            arms[variant.id] = ensure(paths, variant.columns)
        except ArmUnavailable as reason:
            unavailable[variant.id] = str(reason)
    return arms, unavailable


def remove_stale(paths: Paths, keep: set[str]) -> None:
    """Deletes index files no current arm uses. A server still holding one keeps reading it.
    Also deletes the temp file of a build that was killed: no build outlives the stage timeout."""
    for file in paths.index.glob("news-*.sqlite*"):
        abandoned = file.suffix == ".tmp" and time.time() - file.stat().st_mtime > indexer.STAGE_TIMEOUT_S
        if abandoned or file.name.removeprefix("news-").split(".")[0] not in keep:
            file.unlink()


def open_index(paths: Paths, index_id: str, tokenizer: str = TOKENIZER) -> Index:
    """`tokenizer` is what the caller expects the file to be built with: only an experiment
    (`tuning.py`) passes anything but the served one."""
    path = index_path(paths, index_id)
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    # The whole file is mapped into memory. A connection's own page cache (2 MB by default) is
    # smaller than the prose index: every matched row re-read its pages with read(), and under
    # concurrent clients that was most of a request (measured: see perf.json). Safe because an
    # index file is never modified after it is renamed into place.
    size = path.stat().st_size
    mapped = conn.execute(f"PRAGMA mmap_size = {size}").fetchone()
    if mapped is None or mapped[0] < size:  # an operating condition, not a bug: results are identical, only slower
        warnings.warn(f"this SQLite build cannot map {path.name} ({size} bytes) into memory; searches fall back to read()", RuntimeWarning, stacklevel=2)
    meta = dict(conn.execute("SELECT key, value FROM meta"))
    assert meta["index_id"] == index_id, "index file does not match its name"
    assert meta["tokenizer"] == tokenizer, "index built with a different tokenizer; rebuild it"
    return Index(conn, meta["snapshot_id"], index_id, int(meta["article_count"]), tuple(meta["columns"].split(",")))


def open_arm(paths: Paths, columns: tuple[str, ...]) -> Index:
    return open_index(paths, ensure(paths, columns))
