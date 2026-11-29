"""Relevance benchmark: blind pooling, judgments with provenance, and three metrics.

Scope, stated once: only articles returned in the top 5 of at least one variant are judged.
The benchmark can say which variant ranks a relevant article higher; it cannot say how many
relevant articles the corpus holds, so there is no recall here.
"""

import hashlib
import json
import time
from pathlib import Path

from newsearch import config, index as index_module, retrieval, snapshot
from newsearch.index import Index

LABELS = ("relevant", "not_relevant")
ABSENT, INCOMPLETE = "absent", "incomplete"


def load_queries(path: Path) -> list[dict]:
    queries = json.loads(path.read_text(encoding="utf-8"))
    assert len({q["id"] for q in queries}) == len(queries), "duplicate query id"
    return queries


def load_judgments(path: Path) -> dict[tuple[str, str], dict]:
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {(row["query_id"], row["article_id"]): row for row in rows}


def merge_judgments(judgments: dict, rows: list[dict], judge: str) -> tuple[int, int]:
    """Applies `rows` in place. An agent row never replaces a human one, so a human
    correction survives any later agent pass. Returns (written, human rows kept)."""
    assert judge in ("agent", "human")
    written = kept = 0
    for row in rows:
        assert row["label"] in LABELS, f"unknown label {row['label']!r}"
        key = (row["query_id"], row["article_id"])
        if judge == "agent" and judgments.get(key, {}).get("judge") == "human":
            kept += 1
            continue
        judgments[key] = {
            "query_id": row["query_id"],
            "article_id": row["article_id"],
            "label": row["label"],
            "judge": judge,
            "note": row.get("note", ""),
        }
        written += 1
    return written, kept


def record(rows: list[dict], judge: str, path: Path = config.JUDGMENTS_PATH) -> tuple[int, int]:
    judgments = load_judgments(path)
    counts = merge_judgments(judgments, rows, judge)
    lines = (json.dumps(judgments[key], ensure_ascii=False) for key in sorted(judgments))
    snapshot.write_atomic(path, "".join(line + "\n" for line in lines).encode("utf-8"))
    return counts


def _open_current() -> Index:
    snapshot_id = index_module.ensure(config.ARTICLES_PATH, config.INDEX_DIR)
    return index_module.open_index(config.INDEX_DIR, snapshot_id)


def _top(index: Index, query: dict, variant_id: str) -> list[retrieval.Hit]:
    return retrieval.search(index, query["query"], config.VARIANTS[variant_id], config.EVAL_DEPTH).hits


def blind_pool(index: Index, query: dict, variant_ids: tuple[str, ...]) -> list[retrieval.Hit]:
    """Union of every variant's top results, deduplicated by article id, in an order derived
    from a hash: deterministic, and uncorrelated with variant, rank or score."""
    by_id = {hit.id: hit for variant_id in variant_ids for hit in _top(index, query, variant_id)}
    return sorted(by_id.values(), key=lambda hit: hashlib.sha256(f"{query['id']}:{hit.id}".encode()).hexdigest())


def pending() -> list[dict]:
    """Unjudged pairs with only what a judge may see: intent, title, summary, source."""
    index = _open_current()
    judgments = load_judgments(config.JUDGMENTS_PATH)
    return [
        {
            "query_id": query["id"],
            "split": query["split"],
            "query": query["query"],
            "intent": query["intent"],
            "article_id": hit.id,
            "source": hit.source,
            "title": hit.title,
            "summary": hit.summary,
        }
        for query in load_queries(config.QUERIES_PATH)
        for hit in blind_pool(index, query, config.EXPERIMENT)
        if (query["id"], hit.id) not in judgments
    ]


# --- metrics: pure functions over a ranked list of labels (None = not judged) ---------------


def first_relevant_rank(labels: list[str | None]) -> int | str:
    """1-based rank of the first relevant result. An unjudged result ahead of it could itself
    be relevant, so the rank is then unknown: `incomplete`, never an assumed miss."""
    for rank, label in enumerate(labels, start=1):
        if label is None:
            return INCOMPLETE
        if label == "relevant":
            return rank
    return ABSENT


def hit_at(labels: list[str | None], k: int) -> bool | None:
    """True if a relevant result is in the top k, False if all k are judged not relevant,
    None (undetermined) if no relevant is known and something in the top k is unjudged."""
    top = labels[:k]
    if "relevant" in top:
        return True
    return None if None in top else False


def relevant_count(labels: list[str | None]) -> int | None:
    """Relevant results in the list, or None if any is unjudged. Added because Hit@3 and the
    first relevant rank both hit their ceiling on easy queries: this is the only one of the
    three that still moves when a variant reorders ranks 2 to 5."""
    return None if None in labels else labels.count("relevant")


def outcome(control: int | str, candidate: int | str) -> str:
    """Candidate versus control on the rank of the first relevant result."""
    if INCOMPLETE in (control, candidate):
        return INCOMPLETE
    depth_plus_one = config.EVAL_DEPTH + 1
    a = depth_plus_one if control == ABSENT else control
    b = depth_plus_one if candidate == ABSENT else candidate
    return "gain" if b < a else "regression" if b > a else "tie"


def summarize(rows: list[dict], variant_ids: tuple[str, ...]) -> dict:
    """Hit@3 over the queries whose Hit@3 is determined for every variant, so all variants are
    scored on the same set. Outcomes are counted over the same rows."""
    eligible = [row for row in rows if all(row["variants"][v]["hit_at_3"] is not None for v in variant_ids)]
    complete = [row for row in rows if all(row["variants"][v]["relevant_in_top"] is not None for v in variant_ids)]
    return {
        "queries": len(rows),
        "eligible": len(eligible),
        "hit_at_3": {v: sum(1 for row in eligible if row["variants"][v]["hit_at_3"]) for v in variant_ids},
        "fully_judged": len(complete),
        "relevant_in_top": {v: sum(row["variants"][v]["relevant_in_top"] for row in complete) for v in variant_ids},
        "results_in_top": {v: sum(len(row["variants"][v]["results"]) for row in complete) for v in variant_ids},
        "outcomes": {name: sum(1 for row in rows if row["outcome"] == name) for name in ("gain", "tie", "regression", INCOMPLETE)},
    }


def evaluate(index: Index, queries: list[dict], judgments: dict, variant_ids: tuple[str, ...]) -> dict:
    control, candidate = variant_ids
    rows = []
    for query in queries:
        variants = {}
        for variant_id in variant_ids:
            results = []
            for hit in _top(index, query, variant_id):
                judgment = judgments.get((query["id"], hit.id), {})  # absent = not judged
                results.append(
                    {
                        "rank": hit.rank,
                        "id": hit.id,
                        "title": hit.title,
                        "source": hit.source,
                        "label": judgment.get("label"),
                        "judge": judgment.get("judge"),
                        "note": judgment.get("note", ""),
                    }
                )
            labels = [result["label"] for result in results]
            variants[variant_id] = {
                "first_relevant_rank": first_relevant_rank(labels),
                "hit_at_3": hit_at(labels, 3),
                "relevant_in_top": relevant_count(labels),
                "results": results,
            }
        control_ranks = {result["id"]: result["rank"] for result in variants[control]["results"]}
        candidate_results = variants[candidate]["results"]
        rows.append(
            {
                **query,
                "outcome": outcome(variants[control]["first_relevant_rank"], variants[candidate]["first_relevant_rank"]),
                # How much the candidate's top results differ from the control's, judged or not.
                "moved": sum(1 for r in candidate_results if control_ranks.get(r["id"], r["rank"]) != r["rank"]),
                "entered": sum(1 for r in candidate_results if r["id"] not in control_ranks),
                "variants": variants,
            }
        )

    in_corpus = [row for row in rows if row["split"] != "out_of_corpus"]
    pooled = {(row["id"], result["id"]): result for row in rows for v in variant_ids for result in row["variants"][v]["results"]}
    return {
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "snapshot_id": index.snapshot_id,
        "article_count": index.article_count,
        "tokenizer": config.TOKENIZER,
        "depth": config.EVAL_DEPTH,
        "control": control,
        "candidate": candidate,
        "variants": {v: {"label": config.VARIANTS[v].label, "weights": [config.VARIANTS[v].title_weight, config.VARIANTS[v].summary_weight]} for v in variant_ids},
        "judgments": {
            "pooled_pairs": len(pooled),
            "agent": sum(1 for r in pooled.values() if r["judge"] == "agent"),
            "human": sum(1 for r in pooled.values() if r["judge"] == "human"),
            "unjudged": sum(1 for r in pooled.values() if r["judge"] is None),
        },
        "summary": {
            "in_corpus": summarize(in_corpus, variant_ids),
            **{split: summarize([row for row in rows if row["split"] == split], variant_ids) for split in ("dev", "holdout")},
        },
        "queries": rows,
    }


def run() -> dict:
    """Evaluates config.EXPERIMENT on the current snapshot and writes eval/results/quality.json."""
    result = evaluate(_open_current(), load_queries(config.QUERIES_PATH), load_judgments(config.JUDGMENTS_PATH), config.EXPERIMENT)
    snapshot.write_atomic(config.QUALITY_PATH, (json.dumps(result, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    return result
