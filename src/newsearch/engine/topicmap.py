"""The topic map, as a surface reads it: the positions, topics and per-topic details the indexer
wrote (`indexer/src/map.rs`), joined with what a point needs to be recognised.

Nothing about the map is computed here: this module selects and counts. A map made for another
state of the corpus is not shown: its points would be other articles.

Two views, both bounded:
- `overview`: every topic, and a sample of the points (a large corpus cannot be drawn whole);
- `topic`: one topic opened, with its articles closest to the centre, those at its edge, and
  its sub-topics.
"""

import json

from newsearch.config import MAP_COVERAGE_PUBLISHERS, MAP_MAX_POINTS, MAP_TOPIC_MAX_POINTS, Paths
from newsearch.engine import snapshot

SHOWN = ("title", "source", "published_at")


class MapUnavailable(Exception):
    """No map for this corpus on this machine. The message says what to run."""


def load(paths: Paths) -> dict:
    """The whole map: `meta` (map.json) and every point, sorted by id. Read once per generation."""
    if not (paths.map_points.exists() and paths.map_meta.exists()):
        raise MapUnavailable("no topic map for this corpus: run `newsearch embed`, then `newsearch map`")
    snapshot_id, articles = snapshot.load(paths.articles)
    meta = json.loads(paths.map_meta.read_text(encoding="utf-8"))
    if meta["snapshot_id"] != snapshot_id:
        raise MapUnavailable(f"the topic map was made for snapshot {meta['snapshot_id']}, not {snapshot_id}: run `newsearch embed`, then `newsearch map`")
    by_id = {article["id"]: article for article in articles}
    placed = snapshot.load_by_id(paths.map_points)
    points = [{**placed[article_id], **{key: by_id[article_id][key] for key in SHOWN}} for article_id in sorted(placed)]
    return {"meta": meta, "points": points}


def _spread(items: list, most: int) -> list:
    """At most `most` items, taken at regular steps: the same ones every time, from the whole
    range and not from one end of it."""
    if len(items) <= most:
        return items
    return [items[(position * len(items)) // most] for position in range(most)]


def overview(loaded: dict, max_points: int = MAP_MAX_POINTS, max_publishers: int = MAP_COVERAGE_PUBLISHERS) -> dict:
    """Every topic, a sample of the points, and who covers what: for the publishers with the
    most articles, how many they have on each topic. Counted on every point, not on the sample."""
    meta, points = loaded["meta"], loaded["points"]
    # Article ids are hashes: stepping through them in order is a sample that favours nothing.
    drawn = _spread(points, max_points)
    totals: dict[str, int] = {}
    cells: dict[tuple[str, int], int] = {}
    for point in points:
        totals[point["source"]] = totals.get(point["source"], 0) + 1
        cells[(point["source"], point["cluster"])] = cells.get((point["source"], point["cluster"]), 0) + 1
    largest = sorted(totals, key=lambda source: (-totals[source], source))[:max_publishers]
    summary = [{key: cluster[key] for key in ("id", "size", "label", "x", "y", "r", "cohesion")} for cluster in meta["clusters"]]
    return {
        **{key: value for key, value in meta.items() if key != "clusters"},
        "clusters": summary,
        "points": drawn, "points_total": len(points), "truncated": len(drawn) < len(points),
        "coverage": {"publishers": [{"source": source, "articles": totals[source], "by_topic": [cells.get((source, cluster["id"]), 0) for cluster in meta["clusters"]]} for source in largest],
                     "publishers_total": len(totals)},
    }


def topic(loaded: dict, topic_id: int, max_points: int = MAP_TOPIC_MAX_POINTS) -> dict | None:
    """One topic opened: what the indexer recorded about it, its points (a sample that keeps the
    whole range of similarity when there are too many), and the articles it names, with their titles."""
    meta = loaded["meta"]
    if not 0 <= topic_id < len(meta["clusters"]):
        return None
    cluster = meta["clusters"][topic_id]
    members = sorted((point for point in loaded["points"] if point["cluster"] == topic_id), key=lambda point: (-point["similarity"], point["id"]))
    by_id = {point["id"]: point for point in members}
    named = lambda ids: [by_id[article_id] for article_id in ids if article_id in by_id]  # an article placed after the map was made is not among those it names
    labels = {other["id"]: other["label"] for other in meta["clusters"]}
    return {
        "snapshot_id": meta["snapshot_id"], "source": meta["source"],
        **cluster,
        "central": named(cluster["central"]), "edge": named(cluster["edge"]),
        "nearest": [{**other, "label": labels[other["id"]]} for other in cluster["nearest"]],
        "points": _spread(members, max_points), "points_total": len(members), "truncated": len(members) > max_points,
    }
