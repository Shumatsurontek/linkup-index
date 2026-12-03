"""Which vectors should the topic map be built on? `config.MAP_RULE`, fixed before any run.

The map groups articles by topic. The benchmark already knows some articles that belong
together: those judged relevant to the same query. A good vector puts them near each other.

    for each query with several relevant articles, and each of those articles:
        of its K nearest articles, how many are relevant to the same query?

Limits, written in the result file:
- This scores the vectors, not the clusters or the drawing made from them.
- Relevance judgments were pooled from the top 5 of BM25 indexes. Articles that share words
  were more likely to be judged at all, which favours the lexical control: the rule is
  conservative towards adding a model.
- Queries with fewer than two relevant articles say nothing here and are left out.

Vectors and nearest neighbours are computed by the indexer (`embed.rs`, `map.rs`): there is one
definition of the text, of the hash that pins it and of the similarity.
"""

import json
import struct
import time

from newsearch import config
from newsearch.benchmarks import evaluation
from newsearch.config import MAP_RULE, Paths
from newsearch.engine import indexer, snapshot

LIMITS = [
    "This scores the vectors, not the clusters or the two-dimensional drawing made from them.",
    "Relevance judgments were pooled from the top 5 of BM25 indexes, so articles sharing words were more likely to be judged: this favours the lexical control.",
    f"Only queries with at least {MAP_RULE.min_relevant} articles judged relevant are scored.",
]

# The reference model, pinned: the repository and the exact revision the vectors come from.
CLIPSTRAL_SOURCE = "external:clipstral"
CLIPSTRAL_REPO = "mistralai/Mistral-Multimodal-Embed-1B"
CLIPSTRAL_REVISION = "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff"
CLIPSTRAL_BATCH = 16
CLIPSTRAL_DEPENDENCIES = "uv run --with torch --with transformers newsearch map-bench --embed clipstral"


def relevant_sets(paths: Paths) -> dict[str, dict]:
    """In-corpus queries with enough relevant articles: `{query_id: {"split", "relevant": [ids]}}`."""
    judged: dict[str, set[str]] = {}
    for (query_id, article_id), judgment in evaluation.load_judgments(paths.judgments).items():
        if judgment["label"] == "relevant":
            judged.setdefault(query_id, set()).add(article_id)
    return {
        query["id"]: {"split": query["split"], "relevant": sorted(judged[query["id"]])}
        for query in evaluation.load_queries(paths.queries)
        if query["split"] != "out_of_corpus" and len(judged.get(query["id"], ())) >= MAP_RULE.min_relevant
    }


def agreement(relevant: list[str], nearest: dict[str, list[str]], k: int) -> float | None:
    """Mean, over the relevant articles of one query, of the share of an article's `k` nearest
    articles that are relevant to the same query, out of the most it could have. None if an
    article has no neighbours recorded (it has no vector): the query is then not scored."""
    shares = []
    for article in relevant:
        if article not in nearest:
            return None
        others = set(relevant) - {article}
        shares.append(len(others.intersection(nearest[article][:k])) / min(k, len(others)))
    return sum(shares) / len(shares)


def score(sets: dict[str, dict], nearest_by_source: dict[str, dict[str, list[str]]]) -> dict:
    """Pure: per-source scores on the queries every available source can be scored on, and the
    paired gain of each over the control."""
    k = MAP_RULE.neighbours
    per_query = {source: {query_id: agreement(found["relevant"], nearest, k) for query_id, found in sets.items()} for source, nearest in nearest_by_source.items()}
    scored = [query_id for query_id in sets if all(per_query[source][query_id] is not None for source in per_query)]
    control = per_query[MAP_RULE.control]
    out = {}
    for source, values in per_query.items():
        differences = [values[query_id] - control[query_id] for query_id in scored]
        interval = evaluation.bootstrap_interval(differences)
        out[source] = {
            "mean": sum(values[query_id] for query_id in scored) / len(scored) if scored else None,
            "by_split": {split: _mean([values[q] for q in scored if sets[q]["split"] == split]) for split in sorted({found["split"] for found in sets.values()})},
            "gain": None if source == MAP_RULE.control else {"points": 100 * sum(differences) / len(differences) if differences else None,
                                                                  "interval_points": [100 * bound for bound in interval] if interval else None},
            "per_query": {query_id: values[query_id] for query_id in scored},
        }
    return {"queries_scored": scored, "sources": out}


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def decide(scored: dict) -> dict:
    """Applies `config.MAP_RULE`. A source without a measured interval cannot pass."""
    passing = []
    for source in MAP_RULE.candidates:
        gain = (scored["sources"].get(source) or {}).get("gain")
        if gain and gain["interval_points"] and gain["interval_points"][0] > 0:
            passing.append((source, gain["points"]))
    winner = max(passing, key=lambda found: found[1])[0] if passing else MAP_RULE.control  # max keeps the first listed on a tie
    return {"source": winner, "passing": [source for source, _ in passing], "rule": MAP_RULE.describe()}


def run(paths: Paths) -> dict:
    """Scores every source of the rule whose vectors are on this machine, and writes the verdict.
    The control must be there; a candidate or the reference that is not is recorded as missing."""
    snapshot_id, _ = snapshot.load(paths.articles)
    sets = relevant_sets(paths)
    roles = {MAP_RULE.control: "control", **{source: "candidate" for source in MAP_RULE.candidates}, **{source: "reference" for source in MAP_RULE.reference}}
    nearest: dict[str, dict[str, list[str]]] = {}
    described: dict[str, dict] = {}
    for source, role in roles.items():
        try:
            report = indexer.neighbours(paths, source, MAP_RULE.neighbours)
        except indexer.ArmUnavailable as reason:
            if role == "control":
                raise
            described[source] = {"role": role, "available": False, "reason": str(reason)}
            continue
        nearest[source] = {row["id"]: row["neighbours"] for row in map(json.loads, open(report["path"], encoding="utf-8"))}
        described[source] = {"role": role, "available": True, "source_digest": report["source_digest"], "articles": report["articles"], "without_vector": report["without_vector"]}
        if _external_meta(paths, source).exists():  # how vectors made outside the pipeline were made
            described[source]["made_with"] = json.loads(_external_meta(paths, source).read_text(encoding="utf-8"))
    scored = score(sets, nearest)
    for source, result in scored["sources"].items():
        described[source].update(result)
    result = {
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "snapshot_id": snapshot_id,
        "neighbours": MAP_RULE.neighbours,
        "queries_with_enough_relevant": len(sets),
        "queries_scored": len(scored["queries_scored"]),
        "bootstrap": {"draws": config.DECISION.bootstrap_draws, "seed": config.DECISION.bootstrap_seed, "confidence": config.DECISION.confidence},
        "sources": described,
        "verdict": decide(scored),
        "limits": LIMITS,
    }
    snapshot.write_atomic(paths.map_quality, (json.dumps(result, indent=1) + "\n").encode("utf-8"))
    return result


def write_vectors(path, rows: list[dict], vectors: list[list[float]]) -> None:
    """Vectors made outside the pipeline, in the file format of the indexer's `embed` stage
    (`embed.rs`: a magic, two lengths, a line per text in id order, then 32-bit floats)."""
    ordered = sorted(zip(rows, vectors), key=lambda pair: pair[0]["id"])
    dims = len(ordered[0][1]) if ordered else 0
    index = "".join(json.dumps({**row, "dims": dims, "row": position, "error": None}, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n" for position, (row, _) in enumerate(ordered)).encode("utf-8")
    floats = b"".join(struct.pack(f"<{dims}f", *vector) for _, vector in ordered)
    snapshot.write_atomic(path, b"NSVEC001" + struct.pack("<QQ", len(index), dims) + index + floats)


def _external_meta(paths: Paths, source: str):
    return paths.embeddings / f"{source.replace(':', '-')}.meta.json"


def embed_clipstral(paths: Paths) -> dict:
    """Embeds the corpus with the reference model, outside the pipeline, into the stage's cache
    format. NETWORK on first use (the weights), then CPU. PyTorch and transformers are not
    dependencies of this project: they are brought in for this one command (CLIPSTRAL_DEPENDENCIES).
    The texts and the hashes that pin them come from the indexer (`embed --inputs`)."""
    try:
        import torch
        import transformers
    except ImportError as missing:
        raise RuntimeError(f"the reference model needs PyTorch and transformers, for this command only: {CLIPSTRAL_DEPENDENCIES}") from missing

    inputs = [json.loads(line) for line in open(indexer.embed_inputs(paths)["inputs"], encoding="utf-8")]
    started = time.perf_counter()
    # trust_remote_code: the model ships its own encoder code, at a pinned revision. It runs
    # here, in a benchmark, and nowhere in the indexing path.
    load = {"trust_remote_code": True, "revision": CLIPSTRAL_REVISION}
    tokenizer = transformers.AutoTokenizer.from_pretrained(CLIPSTRAL_REPO, **load)
    model = transformers.AutoModel.from_pretrained(CLIPSTRAL_REPO, dtype=torch.float32, **load).eval()
    rows, kept = [], []
    for start in range(0, len(inputs), CLIPSTRAL_BATCH):
        batch = inputs[start:start + CLIPSTRAL_BATCH]
        tokens = tokenizer([item["text"] for item in batch], padding=True, return_tensors="pt")  # no truncation: the model has no fixed context limit
        with torch.inference_mode():
            vectors = model.get_text_features(tokens.input_ids, tokens.attention_mask)
        for item, vector in zip(batch, vectors.tolist()):
            rows.append({"id": item["id"], "text_sha": item["text_sha"], "source": CLIPSTRAL_SOURCE, "source_digest": CLIPSTRAL_REVISION[:16]})
            kept.append(vector)
    target = paths.embeddings / f"{CLIPSTRAL_SOURCE.replace(':', '-')}.vec"
    write_vectors(target, rows, kept)
    meta = {"source": CLIPSTRAL_SOURCE, "repo": CLIPSTRAL_REPO, "revision": CLIPSTRAL_REVISION, "torch": torch.__version__, "transformers": transformers.__version__,
            "dtype": "float32", "device": "cpu", "batch": CLIPSTRAL_BATCH, "articles": len(rows), "dims": len(kept[0]) if kept else None, "wall_s": round(time.perf_counter() - started, 1)}
    snapshot.write_atomic(_external_meta(paths, CLIPSTRAL_SOURCE), (json.dumps(meta, indent=1) + "\n").encode("utf-8"))
    return {**meta, "path": str(target)}
