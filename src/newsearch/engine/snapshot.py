"""The frozen corpus: one canonical JSONL file whose hash is the corpus version.

The snapshot id is derived from the bytes of articles.jsonl and nothing else, so two
machines holding the same file agree on the version without trusting a manifest.
"""

import hashlib
import json
import os
from pathlib import Path

ARTICLE_FIELDS = ("id", "url", "source", "feeds", "title", "summary", "published_at")


def serialize(articles: list[dict]) -> bytes:
    """Canonical bytes: sorted by id, sorted keys, no timestamps. Same articles => same bytes."""
    ids = [a["id"] for a in articles]
    assert len(ids) == len(set(ids)), "duplicate article id in snapshot"
    for a in articles:
        assert tuple(sorted(a)) == tuple(sorted(ARTICLE_FIELDS)), f"unexpected fields: {sorted(a)}"
    lines = (
        json.dumps(a, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        for a in sorted(articles, key=lambda a: a["id"])
    )
    return "".join(line + "\n" for line in lines).encode("utf-8")


def content_id(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:12]


def write_atomic(path: Path, data: bytes) -> None:
    """Readers see the old file or the new one, never a partial write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def load(articles_path: Path) -> tuple[str, list[dict]]:
    """Returns (snapshot_id, articles sorted by id)."""
    data = articles_path.read_bytes()
    articles = [json.loads(line) for line in data.decode("utf-8").splitlines()]
    return content_id(data), articles


def load_by_id(path: Path) -> dict[str, dict]:
    """Reads a JSONL file of rows carrying an `id` (crawl.jsonl, keywords.jsonl). Empty if absent."""
    if not path.exists():
        return {}
    return {row["id"]: row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def origin(url: str) -> str:
    """`scheme://host[:port]` of a URL: the unit robots.txt applies to, and the key of robots.jsonl.
    Cut exactly where the crawler cuts it (`crawl.rs` `split_url`), so both name a host the same way."""
    scheme, separator, rest = url.partition("://")
    return scheme + separator + rest.split("/", 1)[0] if separator else ""


def load_hosts(path: Path) -> dict[str, dict]:
    """Reads robots.jsonl: one row per host, keyed by its origin (`scheme://host`). Empty if absent."""
    if not path.exists():
        return {}
    return {row["origin"]: row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def save(articles: list[dict], articles_path: Path, manifest_path: Path, manifest: dict) -> str:
    """Writes the snapshot, then its descriptive manifest. Returns the snapshot id.

    The manifest is documentation (provenance, counts); correctness never reads it.
    """
    data = serialize(articles)
    snapshot_id = content_id(data)
    write_atomic(articles_path, data)
    body = {"snapshot_id": snapshot_id, **manifest}
    write_atomic(manifest_path, (json.dumps(body, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return snapshot_id
