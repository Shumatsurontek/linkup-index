"""Relevance benchmark for N arms: blind pooling, judgments with provenance, metrics with
bootstrap intervals, and the decision rule.

Two things are kept apart. A *run* is what each arm returned for each query: plain data, which
can be frozen in a file. *Scoring* turns a run and the current judgments into metrics. So a
past system can be re-scored against today's judgments, and "before / after" compares like with like.

Scope, stated once: an article is judged only if it reached the top 5 of some arm. Recall@10
is therefore recall of the articles *judged* relevant, a lower bound: it says how much of what
is known to be relevant an agent would be shown in ten cards, not how much the corpus holds.
"""

import hashlib
import json
import random
import time
from pathlib import Path

from newsearch import config
from newsearch.engine import disclosure, index as index_module, retrieval, snapshot
from newsearch.config import DECISION, Paths
from newsearch.engine.index import Index

LABELS = ("relevant", "not_relevant")
ABSENT, INCOMPLETE = "absent", "incomplete"
HIT_DEPTHS = (1, 3, 5)
LEAD_WORDS = 80  # how much of the crawled prose a judge sees, when there is any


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
        judgments[key] = {"query_id": row["query_id"], "article_id": row["article_id"], "label": row["label"], "judge": judge, "note": row.get("note", "")}
        written += 1
    return written, kept


def record(rows: list[dict], judge: str, path: Path) -> tuple[int, int]:
    judgments = load_judgments(path)
    counts = merge_judgments(judgments, rows, judge)
    lines = (json.dumps(judgments[key], ensure_ascii=False) for key in sorted(judgments))
    snapshot.write_atomic(path, "".join(line + "\n" for line in lines).encode("utf-8"))
    return counts


def open_arms(paths: Paths, variant_ids: tuple[str, ...]) -> dict[str, Index]:
    """Every arm of the experiment, or ArmUnavailable: comparing fewer arms than declared
    would overwrite a complete result with a partial one."""
    return {v: index_module.open_arm(paths, config.VARIANTS[v].columns) for v in variant_ids}


# --- runs: what each arm returned, as data ---------------------------------------------------


def make_run(indexes: dict[str, Index], queries: list[dict], note: str = "") -> dict:
    """The top RECALL_DEPTH of every arm for every query, with enough to show a result later."""
    rankings = {
        variant_id: {
            query["id"]: [{"rank": hit.rank, "id": hit.id, "title": hit.title, "source": hit.source}
                          for hit in retrieval.search(index, query["query"], config.VARIANTS[variant_id], config.RECALL_DEPTH).hits]
            for query in queries
        }
        for variant_id, index in indexes.items()
    }
    any_index = next(iter(indexes.values()))
    return {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": note,
        "snapshot_id": any_index.snapshot_id,
        "article_count": any_index.article_count,
        "variants": {
            v: {"label": config.VARIANTS[v].label, "role": config.VARIANTS[v].role, "columns": list(config.VARIANTS[v].columns),
                "weights": list(config.VARIANTS[v].weights), "index_id": indexes[v].index_id}
            for v in indexes
        },
        "rankings": rankings,
    }


def freeze_run(paths: Paths, note: str) -> dict:
    """Saves the current system's run as `previous`: the "before" of the next comparison."""
    run = make_run(open_arms(paths, config.EXPERIMENT), load_queries(paths.queries), note)
    snapshot.write_atomic(paths.previous_run, (json.dumps(run, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    return run


def blind_pool(run: dict, query: dict, articles: dict[str, dict]) -> list[dict]:
    """Union of every arm's top EVAL_DEPTH results, deduplicated by article id, in an order
    derived from a hash: deterministic, and uncorrelated with arm, rank or score."""
    ids = {result["id"] for ranking in run["rankings"].values() for result in ranking[query["id"]][: config.EVAL_DEPTH]}
    return [articles[article_id] for article_id in sorted(ids, key=lambda i: hashlib.sha256(f"{query['id']}:{i}".encode()).hexdigest())]


def pending(paths: Paths) -> list[dict]:
    """Unjudged pairs with only what a judge may see: intent, source, title, summary and the
    lead of the prose when it was crawled. Never the arm, the rank, the score or the keywords."""
    queries = load_queries(paths.queries)
    run = make_run(open_arms(paths, config.EXPERIMENT), queries)
    judgments = load_judgments(paths.judgments)
    articles = {article["id"]: article for article in snapshot.load(paths.articles)[1]}
    rows = []
    for query in queries:
        for article in blind_pool(run, query, articles):
            if (query["id"], article["id"]) in judgments:
                continue
            blocks = disclosure.read_blocks(paths, article["id"]) or []
            lead = " ".join(" ".join(block["text"] for block in blocks).split()[:LEAD_WORDS])
            rows.append({"query_id": query["id"], "split": query["split"], "query": query["query"], "intent": query["intent"],
                         "article_id": article["id"], "source": article["source"], "title": article["title"], "summary": article["summary"], "lead": lead})
    return rows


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
    """Relevant results in the list, or None if any is unjudged."""
    return None if None in labels else labels.count("relevant")


def recall(returned: list[str], relevant: set[str]) -> float | None:
    """Share of the articles judged relevant that are among `returned`. None when the query
    has no article judged relevant: there is nothing to recall, so it is left out of the mean."""
    return len(relevant & set(returned)) / len(relevant) if relevant else None


def outcome(control: int | str, candidate: int | str) -> str:
    """Candidate versus control on the rank of the first relevant result."""
    if INCOMPLETE in (control, candidate):
        return INCOMPLETE
    depth_plus_one = config.EVAL_DEPTH + 1
    a = depth_plus_one if control == ABSENT else control
    b = depth_plus_one if candidate == ABSENT else candidate
    return "gain" if b < a else "regression" if b > a else "tie"


def bootstrap_interval(values: list[float], seed: int = DECISION.bootstrap_seed) -> list[float] | None:
    """Percentile interval of the mean, resampling queries with replacement. For a difference
    between two arms, pass the per-query differences: the resampling is then paired."""
    if not values:
        return None
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(DECISION.bootstrap_draws))
    tail = (1 - DECISION.confidence) / 2
    return [means[int(tail * DECISION.bootstrap_draws)], means[min(DECISION.bootstrap_draws - 1, int((1 - tail) * DECISION.bootstrap_draws))]]


def _delta(differences: list[float]) -> dict:
    interval = bootstrap_interval(differences)
    return {"points": 100 * sum(differences) / len(differences) if differences else None,
            "interval_points": [100 * bound for bound in interval] if interval else None}


def summarize(rows: list[dict], variant_ids: tuple[str, ...]) -> dict:
    """Every rate is computed on the queries determined for *all* arms, so the arms are
    always scored on the same set."""
    control, candidates = variant_ids[0], variant_ids[1:]
    hit = {}
    for k in HIT_DEPTHS:
        eligible = [row for row in rows if all(row["variants"][v]["hit_at"][str(k)] is not None for v in variant_ids)]
        hit[str(k)] = {
            "eligible": len(eligible),
            "arms": {
                v: {
                    "hits": sum(row["variants"][v]["hit_at"][str(k)] for row in eligible),
                    "rate": sum(row["variants"][v]["hit_at"][str(k)] for row in eligible) / len(eligible) if eligible else None,
                    "interval": bootstrap_interval([float(row["variants"][v]["hit_at"][str(k)]) for row in eligible]),
                }
                for v in variant_ids
            },
        }
    eligible = [row for row in rows if all(row["variants"][v]["hit_at"]["3"] is not None for v in variant_ids)]
    with_relevant = [row for row in rows if row["relevant_known"]]
    complete = [row for row in rows if all(row["variants"][v]["relevant_in_top"] is not None for v in variant_ids)]
    return {
        "queries": len(rows),
        "hit_at": hit,
        "delta_hit": {c: _delta([float(row["variants"][c]["hit_at"]["3"]) - float(row["variants"][control]["hit_at"]["3"]) for row in eligible]) for c in candidates},
        "recall": {
            "depth": config.RECALL_DEPTH,
            "eligible": len(with_relevant),
            "relevant_known": sum(row["relevant_known"] for row in with_relevant),
            "arms": {v: {"mean": sum(row["variants"][v]["recall"] for row in with_relevant) / len(with_relevant) if with_relevant else None,
                         "found": sum(row["variants"][v]["relevant_found"] for row in with_relevant),
                         "interval": bootstrap_interval([row["variants"][v]["recall"] for row in with_relevant])}
                     for v in variant_ids},
        },
        "delta_recall": {c: _delta([row["variants"][c]["recall"] - row["variants"][control]["recall"] for row in with_relevant]) for c in candidates},
        "fully_judged": len(complete),
        "relevant_in_top": {v: sum(row["variants"][v]["relevant_in_top"] for row in complete) for v in variant_ids},
        "results_in_top": {v: sum(min(len(row["variants"][v]["results"]), config.EVAL_DEPTH) for row in complete) for v in variant_ids},
        "outcomes": {c: {name: sum(1 for row in rows if row["comparisons"][c]["outcome"] == name) for name in ("gain", "tie", "regression", INCOMPLETE)} for c in candidates},
    }


def _share_without_prose(results: list[dict]) -> float | None:
    return sum(1 for result in results if not result["has_prose"]) / len(results) if results else None


def score(run: dict, queries: list[dict], judgments: dict, crawled: dict[str, dict]) -> dict:
    """Scores a run against the judgments. Pure: the same run and judgments give the same result."""
    variant_ids = tuple(run["variants"])
    control, candidates = variant_ids[0], variant_ids[1:]
    relevant_by_query: dict[str, set[str]] = {}
    for (query_id, article_id), judgment in judgments.items():
        if judgment["label"] == "relevant":
            relevant_by_query.setdefault(query_id, set()).add(article_id)

    rows = []
    for query in queries:
        relevant = relevant_by_query.get(query["id"], set())
        variants = {}
        for variant_id in variant_ids:
            results = []
            for result in run["rankings"][variant_id].get(query["id"], []):
                judgment = judgments.get((query["id"], result["id"]), {})  # absent = not judged
                results.append({**result, "label": judgment.get("label"), "judge": judgment.get("judge"), "note": judgment.get("note", ""),
                                "has_prose": bool(crawled.get(result["id"], {}).get("body_sha"))})
            judged = [result["label"] for result in results[: config.EVAL_DEPTH]]  # the depth every arm is judged to
            returned = [result["id"] for result in results]
            variants[variant_id] = {
                "first_relevant_rank": first_relevant_rank(judged),
                "hit_at": {str(k): hit_at(judged, k) for k in HIT_DEPTHS},
                "relevant_in_top": relevant_count(judged),
                "recall": recall(returned, relevant),
                "relevant_found": len(relevant & set(returned)),
                "results": results,
            }
        control_ranks = {result["id"]: result["rank"] for result in variants[control]["results"][: config.EVAL_DEPTH]}
        comparisons = {}
        for candidate in candidates:
            theirs = variants[candidate]["results"][: config.EVAL_DEPTH]
            comparisons[candidate] = {
                "outcome": outcome(variants[control]["first_relevant_rank"], variants[candidate]["first_relevant_rank"]),
                "recall_change": None if not relevant else variants[candidate]["recall"] - variants[control]["recall"],
                # How much the candidate's top results differ from the control's, judged or not.
                "moved": sum(1 for r in theirs if control_ranks.get(r["id"], r["rank"]) != r["rank"]),
                "entered": sum(1 for r in theirs if r["id"] not in control_ranks),
            }
        rows.append({**query, "words": len(retrieval.words(query["query"])), "relevant_known": len(relevant), "comparisons": comparisons, "variants": variants})

    in_corpus = [row for row in rows if row["split"] != "out_of_corpus"]
    judged_pool = {(row["id"], result["id"]): result for row in rows for v in variant_ids for result in row["variants"][v]["results"][: config.EVAL_DEPTH]}
    return {
        "run_at": run["created_at"],
        "note": run.get("note", ""),
        "snapshot_id": run["snapshot_id"],
        "article_count": run["article_count"],
        "articles_with_prose": sum(1 for row in crawled.values() if row["body_sha"]),
        "tokenizer": config.TOKENIZER,
        "depth": config.EVAL_DEPTH,
        "recall_depth": config.RECALL_DEPTH,
        "control": control,
        "candidates": list(candidates),
        "variants": run["variants"],
        "judgments": {
            "pooled_pairs": len(judged_pool),
            "agent": sum(1 for r in judged_pool.values() if r["judge"] == "agent"),
            "human": sum(1 for r in judged_pool.values() if r["judge"] == "human"),
            "unjudged": sum(1 for r in judged_pool.values() if r["judge"] is None),
        },
        "summary": {
            "in_corpus": summarize(in_corpus, variant_ids),
            **{split: summarize([row for row in rows if row["split"] == split], variant_ids) for split in ("dev", "holdout")},
        },
        "by_kind": {kind: summarize([row for row in in_corpus if row["kind"] == kind], variant_ids) for kind in sorted({row["kind"] for row in in_corpus})},
        # A bias check, not a metric: does an arm fill its top 5 with the publishers it has prose for?
        "share_without_prose": {v: _share_without_prose([result for row in in_corpus for result in row["variants"][v]["results"][: config.EVAL_DEPTH]]) for v in variant_ids},
        "queries": rows,
    }


def _before(scored: dict) -> dict:
    """The few numbers of a past run that the before / after view needs."""
    in_corpus = scored["summary"]["in_corpus"]
    return {
        "run_at": scored["run_at"],
        "note": scored["note"],
        "variants": scored["variants"],
        "arms": {
            v: {"recall": in_corpus["recall"]["arms"][v]["mean"], "hit_at_3": in_corpus["hit_at"]["3"]["arms"][v]["rate"],
                "by_kind": {kind: summary["recall"]["arms"][v]["mean"] for kind, summary in scored["by_kind"].items()}}
            for v in scored["variants"]
        },
    }


def decide(quality: dict | None, perf: dict | None, reindex: dict | None) -> dict:
    """Applies config.DECISION. Pure: reads the three result files, returns the verdict and the
    checks that produced it. Any missing measurement fails its check: no data, no change."""
    rule = DECISION.describe()
    if quality is None:
        return {"winner": None, "rule": rule, "arms": {}, "reason": "no relevance run recorded"}
    control = quality["control"]
    arms = {}
    for candidate in quality["candidates"]:
        delta = quality["summary"]["in_corpus"]["delta_recall"][candidate]
        interval = delta["interval_points"]
        held = quality["summary"]["holdout"]["recall"]
        engine = (perf or {}).get("variants", {}).get(candidate, {}).get("engine", {}).get("p95_ms")
        checks = [
            {"name": f"{DECISION.metric} gain, all in-corpus queries",
             "passed": bool(interval) and interval[0] > 0,
             "detail": f"{delta['points']:+.1f} pt, interval [{interval[0]:+.1f}, {interval[1]:+.1f}]" if interval else "no query with a known relevant article"},
            {"name": f"{DECISION.metric} on held-out queries",
             "passed": bool(held["eligible"]) and held["arms"][candidate]["mean"] >= held["arms"][control]["mean"],
             "detail": f"{100 * held['arms'][candidate]['mean']:.0f}% vs {100 * held['arms'][control]['mean']:.0f}% on {held['eligible']} queries" if held["eligible"] else "no held-out query"},
            {"name": "Engine p95 under the ceiling",
             "passed": engine is not None and engine <= DECISION.engine_p95_ceiling_ms,
             "detail": f"{engine:.2f} ms, ceiling {DECISION.engine_p95_ceiling_ms:g} ms" if engine is not None else "no performance run recorded"},
        ]
        cost = (reindex or {}).get("arms", {}).get(candidate, {}).get("indexing_s")
        arms[candidate] = {"passes": all(check["passed"] for check in checks), "checks": checks, "indexing_s": cost}

    passing = [c for c in quality["candidates"] if arms[c]["passes"]]
    # Cheapest to index first; without a cost measurement, the order declared in EXPERIMENT.
    passing.sort(key=lambda c: (arms[c]["indexing_s"] is None, arms[c]["indexing_s"] or 0, quality["candidates"].index(c)))
    winner = passing[0] if passing else control
    return {
        "winner": winner,
        "kept_control": winner == control,
        "rule": rule,
        "arms": arms,
        "reason": f"{winner} passes every check" + (" and is the cheapest to index of those that do" if len(passing) > 1 else "")
        if passing else "no candidate passes every check, so the control stays",
    }


def typing(indexes: dict[str, Index], queries: list[dict]) -> dict:
    """Search as you type, measured on the benchmark queries typed letter by letter (those short
    enough to be typed: a written request is sent whole). Per arm:

    - `keystrokes`: searches a box would send, from the second letter on;
    - `empty`: how many of them return nothing (a word half typed, between a stem and its end);
    - `same_top_5`, `same_first`: when a word is finished and its space not yet typed, how much
      of the list the query gets as written is already on screen, and whether its first result is.

    It says how steady the list is while typing, not whether it is relevant: no judgment is used."""
    typed = [query["query"] for query in queries if len(retrieval.words(query["query"])) < config.REQUEST_MIN_WORDS]
    out = {}
    for variant_id, index in indexes.items():
        variant = config.VARIANTS[variant_id]
        ids = lambda text, live: [hit.id for hit in retrieval.search(index, text, variant, config.EVAL_DEPTH, live=live).hits]
        keystrokes = empty = 0
        overlaps, firsts = [], []
        for query in typed:
            for end in range(config.LIVE_PREFIX_MIN_CHARS, len(query) + 1):
                text = query[:end]
                shown = ids(text, True)
                keystrokes += 1
                empty += not shown
                finished_word = retrieval.live_prefix(text) is not None and (end == len(query) or not query[end].isalnum())
                written = ids(text, False) if finished_word else []
                if written:
                    overlaps.append(len(set(shown) & set(written)) / len(written))
                    firsts.append(shown[:1] == written[:1])
        out[variant_id] = {"keystrokes": keystrokes, "empty": empty, "finished_words": len(overlaps),
                           "same_top_5": sum(overlaps) / len(overlaps) if overlaps else None, "same_first": sum(firsts) / len(firsts) if firsts else None}
    return {"queries": len(typed), "depth": config.EVAL_DEPTH, "arms": out}


def run(paths: Paths) -> dict:
    """Evaluates config.EXPERIMENT on the current snapshot and writes eval/results/quality.json.
    If a previous run is frozen, it is re-scored against today's judgments for the before / after."""
    queries, judgments, crawled = load_queries(paths.queries), load_judgments(paths.judgments), snapshot.load_by_id(paths.crawl)
    indexes = open_arms(paths, config.EXPERIMENT)
    result = score(make_run(indexes, queries), queries, judgments, crawled)
    result["typing"] = typing(indexes, queries)
    previous = json.loads(paths.previous_run.read_text(encoding="utf-8")) if paths.previous_run.exists() else None
    result["before"] = _before(score(previous, queries, judgments, crawled)) if previous else None
    snapshot.write_atomic(paths.quality, (json.dumps(result, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    return result
