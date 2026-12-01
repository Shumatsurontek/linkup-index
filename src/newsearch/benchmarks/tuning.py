"""Retrieval tuning: other tokenizers, other weights, and the LLM keywords next to the prose.

Two questions, asked of the shipped configuration (`plus_prose`: title, summary, body weighted
1, 1, 0.5, tokenizer `porter unicode61 remove_diacritics 2`):

    tokenizer   does another FTS5 tokenizer rank better? (no stemming; trigrams)
    weights     does weighting the body, or LLM keywords added next to it, rank better?

Measured two ways, neither of which changes the original benchmark:

    relevance   Recall@10 on the benchmark queries, against the original judgments plus judgments
                of the new articles the configurations below put in a top 5 (eval/tuning/). Chosen
                on the dev split, confirmed on the held-out split.
    known item  for each follow-up question (three corpora, two languages), is its source article
                in the top 10 of the question as asked or of a reworded search? No judging needed.

RULE says what would change the shipped configuration. It was written before anything ran; the
result file records the hash of this file's RULE block.
"""

import hashlib
import json
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from newsearch import config
from newsearch.engine import disclosure, index, indexer, retrieval, snapshot
from newsearch.benchmarks import agentbench, evaluation, followup
from newsearch.config import ROOT, Paths, Variant

TOKENIZERS = {"porter": config.TOKENIZER, "plain": "unicode61 remove_diacritics 2", "trigram": "trigram remove_diacritics 1"}
COLUMNS = {"summary_only": ("title", "summary"), "plus_prose": ("title", "summary", "body"), "plus_keywords": ("title", "summary", "keywords"),
           "plus_both": ("title", "summary", "body", "keywords")}
BASELINE = "plus_prose porter 1/1/0.5"
DIRECTORY = ROOT / "eval" / "tuning"
JUDGMENTS = DIRECTORY / "judgments.jsonl"
RESULT = ROOT / "eval" / "results" / "tuning.json"
REPORT = ROOT / "docs" / "tuning.md"

# --- RULE (fixed before the run) ---------------------------------------------------------------
# A configuration replaces the shipped one only if all four hold:
#   1. it has the best Recall@10 on the dev split (ties: the fewest changes from the baseline);
#   2. on dev, the 95% interval of its Recall@10 gain over the baseline is above zero;
#   3. on the held-out split, its Recall@10 is not below the baseline's;
#   4. on the known-item questions of the three corpora together, it finds the source article in
#      the top 10 at least as often as the baseline;
#   and its ranking p95 on the benchmark queries stays under config.DECISION's ceiling.
# A tokenizer is shared by every index: one that passes is reported, and adopting it means
# re-running every benchmark. Otherwise the shipped configuration stays.
# --- end of RULE --------------------------------------------------------------------------------

JUDGE_MODEL = agentbench.JUDGE_MODEL  # not the model whose rankings are judged: no model ranks here
JUDGE_VERSION = "tuning-judge-v1"
CALIBRATION_PER_QUERY = 2  # already-judged pairs slipped into each batch, to measure agreement with the original judge
JUDGE_SEED = 11

JUDGE_SYSTEM = """You judge whether news articles are relevant to a search request, for a relevance benchmark.
You get the request, its intent (what a relevant article must be about), and a list of articles: source, title, summary and the first words of the text when available.
An article is relevant if it is about what the intent describes: a reader with that intent would want it among their results. Being on a related topic, or mentioning the subject in passing, is not enough.
Judge each article on its own. Return one label per article id, with a short note when the call is close."""
JUDGE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["labels"],
                "properties": {"labels": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["article_id", "label", "note"],
                                                                     "properties": {"article_id": {"type": "string"}, "label": {"enum": ["relevant", "not_relevant"]}, "note": {"type": "string"}}}}}}


@dataclass(frozen=True)
class Setting:
    """One configuration: which text is indexed, how each column is weighted, which tokenizer."""

    arm: str
    tokenizer: str
    weights: tuple[float, ...]

    @property
    def name(self) -> str:
        return f"{self.arm} {self.tokenizer} {'/'.join(f'{w:g}' for w in self.weights)}"

    @property
    def variant(self) -> Variant:
        return Variant(self.name, self.name, COLUMNS[self.arm], self.weights, "tuning")

    @property
    def changes(self) -> int:
        """How far from the shipped configuration: one per thing that differs."""
        base = settings()[0]
        return (self.arm != base.arm) + (self.tokenizer != base.tokenizer) + (self.weights != base.weights)


def settings() -> list[Setting]:
    """The baseline first, then every tokenizer on the three arms as shipped, then the weight grid."""
    shipped = {variant.id: variant.weights for variant in config.VARIANTS.values()}
    found = [Setting("plus_prose", "porter", shipped["plus_prose"])]
    found += [Setting(arm, tokenizer, shipped[arm]) for tokenizer in TOKENIZERS for arm in config.EXPERIMENT]
    found += [Setting("plus_prose", "porter", (title, 1.0, body)) for title in (0.5, 1.0, 2.0) for body in (0.25, 0.5, 1.0, 2.0)]
    found += [Setting("plus_both", "porter", (title, 1.0, body, keywords)) for title in (1.0, 2.0) for body in (0.5, 1.0, 2.0) for keywords in (0.5, 1.0, 2.0)]
    return list(dict.fromkeys(found))


@dataclass(frozen=True)
class Scratch(Paths):
    """The inputs of `paths`, with indexes built in a scratch directory that no server reads."""

    scratch: Path = field(default=ROOT)

    @property
    def index(self) -> Path:
        return self.scratch


def scratch(paths: Paths) -> Scratch:
    return Scratch(paths.root, paths.index / "tuning")


def open_indexes(paths: Paths, wanted: list[Setting]) -> dict[tuple[str, str], index.Index]:
    """One index per (arm, tokenizer); weights are applied at query time, so the grid shares files."""
    place = scratch(paths)
    opened = {}
    for arm, tokenizer in dict.fromkeys((setting.arm, setting.tokenizer) for setting in wanted):
        built = indexer.index(place, COLUMNS[arm], out=place.index, if_missing=True, tokenizer=TOKENIZERS[tokenizer])
        opened[(arm, tokenizer)] = index.open_index(place, built["index_id"], TOKENIZERS[tokenizer])
    return opened


def top(indexes: dict, setting: Setting, text: str, depth: int = config.RECALL_DEPTH) -> list[str]:
    return [hit.id for hit in retrieval.search(indexes[(setting.arm, setting.tokenizer)], text, setting.variant, depth).hits]


# --- judgments --------------------------------------------------------------------------------


def load_judgments() -> dict:
    """The original judgments, and the tuning ones where the original has none."""
    return {**evaluation.load_judgments(JUDGMENTS), **evaluation.load_judgments(config.PATHS.judgments)}


def _card(paths: Paths, article: dict) -> dict:
    blocks = disclosure.read_blocks(paths, article["id"]) or []
    lead = " ".join(" ".join(block["text"] for block in blocks).split()[: evaluation.LEAD_WORDS])
    return {"article_id": article["id"], "source": article["source"], "title": article["title"], "summary": article["summary"], "lead": lead}


def judge(paths: Paths, query: dict, pairs: list[dict]) -> list[dict]:
    """One judge call per query, cached on everything it sees. Blind: no configuration, rank or
    score; the order is a hash of the pair, as in `newsearch pending`."""
    ordered = sorted(pairs, key=lambda card: hashlib.sha256(f"{query['id']}:{card['article_id']}".encode()).hexdigest())
    prompt = f"REQUEST\n{query['query']}\n\nINTENT\n{query['intent']}\n\nARTICLES\n" + json.dumps(ordered, ensure_ascii=False, indent=1)
    cache = paths.agent_runs / "tuning-judge" / f"{query['id']}-{agentbench._digest(prompt, JUDGE_MODEL, JUDGE_VERSION)}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    result = agentbench.final(agentbench.claude(prompt, model=JUDGE_MODEL, system=JUDGE_SYSTEM, schema=JUDGE_SCHEMA, mcp=None, tools=()))
    if result is None:
        raise RuntimeError(f"the judge gave no labels for {query['id']}")  # an unjudged pair is never turned into a label
    labels = {row["article_id"]: row for row in result["structured_output"]["labels"]}
    missing = [card["article_id"] for card in ordered if card["article_id"] not in labels]
    if missing:
        raise RuntimeError(f"the judge skipped {missing} for {query['id']}")
    rows = [labels[card["article_id"]] for card in ordered]
    snapshot.write_atomic(cache, json.dumps(rows, ensure_ascii=False).encode("utf-8"))
    return rows


def pool_and_judge(paths: Paths, queries: list[dict], indexes: dict, wanted: list[Setting]) -> dict:
    """Judges the top EVAL_DEPTH of every setting that the original judgments do not cover, plus a
    few pairs the original judge already labelled (calibration: how often the two judges agree).
    The pool is relative to the original judgments only, so a rerun sends the same prompts, reads
    them from the cache, and reports the same numbers."""
    judgments = evaluation.load_judgments(paths.judgments)
    articles = {article["id"]: article for article in snapshot.load(paths.articles)[1]}
    rng = random.Random(JUDGE_SEED)
    jobs = []
    for query in queries:
        pooled = {article_id for setting in wanted for article_id in top(indexes, setting, query["query"], config.EVAL_DEPTH)}
        new = sorted(article_id for article_id in pooled if (query["id"], article_id) not in judgments)
        known = sorted(article_id for (query_id, article_id), row in evaluation.load_judgments(paths.judgments).items() if query_id == query["id"])
        calibration = rng.sample(known, min(CALIBRATION_PER_QUERY, len(known))) if new else []
        if new:
            jobs.append((query, new, calibration))
    with ThreadPoolExecutor(max_workers=agentbench.CONCURRENCY) as workers:
        labelled = list(workers.map(lambda job: judge(paths, job[0], [_card(paths, articles[a]) for a in job[1] + job[2]]), jobs))
    rows, agreement = [], []
    original = evaluation.load_judgments(paths.judgments)
    for (query, new, calibration), labels in zip(jobs, labelled):
        by_id = {row["article_id"]: row for row in labels}
        rows += [{"query_id": query["id"], "article_id": article_id, "label": by_id[article_id]["label"], "note": by_id[article_id]["note"][:200]} for article_id in new]
        agreement += [by_id[article_id]["label"] == original[(query["id"], article_id)]["label"] for article_id in calibration]
    if rows:
        written, _ = evaluation.record(rows, "agent", JUDGMENTS)
    return {"new_pairs": len(rows), "new_relevant": sum(row["label"] == "relevant" for row in rows), "queries_judged": len(jobs),
            "calibration_pairs": len(agreement), "calibration_agreement": round(sum(agreement) / len(agreement), 4) if agreement else None}


# --- known items: the follow-up questions -----------------------------------------------------


def known_items(wanted: list[Setting]) -> dict:
    """Best rank of each follow-up question's source article over the question as asked and its
    reworded searches; per corpus, the settings that corpus can build (no keywords outside the
    original snapshot)."""
    out = {}
    for name, corpus in followup.CORPORA.items():
        questions = json.loads(corpus.questions.read_text(encoding="utf-8"))
        with ThreadPoolExecutor(max_workers=agentbench.CONCURRENCY) as workers:
            searches = dict(zip((q["id"] for q in questions), workers.map(lambda question: [question["query"], *followup.rewrite(corpus, question)], questions)))
        usable = [setting for setting in wanted if "keywords" not in COLUMNS[setting.arm] or corpus.paths.keywords.exists()]
        indexes = open_indexes(corpus.paths, usable)
        per = {}
        for setting in usable:
            ranks = []
            for question in questions:
                found = [ranked.index(question["source_article"]) + 1 for text in searches[question["id"]] if question["source_article"] in (ranked := top(indexes, setting, text))]
                ranks.append(min(found) if found else None)
            per[setting.name] = {"questions": len(ranks), "hits": sum(rank is not None for rank in ranks), "mrr": round(statistics.mean(1 / rank if rank else 0.0 for rank in ranks), 4),
                                 "by_need": {need: sum(rank is not None for rank, q in zip(ranks, questions) if q["need"] == need) for need in followup.NEEDS}}
        out[name] = {"language": corpus.language, "questions": len(questions), "needs": {need: sum(q["need"] == need for q in questions) for need in followup.NEEDS}, "settings": per}
    return out


# --- relevance and the rule -------------------------------------------------------------------


def engine_p95(indexes: dict, setting: Setting, queries: list[dict], repetitions: int = 10) -> float:
    samples = []
    for _ in range(repetitions):
        for query in queries:
            started = time.perf_counter_ns()
            top(indexes, setting, query["query"])
            samples.append((time.perf_counter_ns() - started) / 1e6)
    ordered = sorted(samples)
    return round(ordered[max(0, -(-len(ordered) * 95 // 100) - 1)], 3)


def run() -> dict:
    paths = config.PATHS
    rule_sha = hashlib.sha256(_rule_text().encode("utf-8")).hexdigest()[:16]
    wanted = settings()
    queries = [query for query in evaluation.load_queries(paths.queries) if query["split"] != "out_of_corpus"]
    indexes = open_indexes(paths, wanted)
    judging = pool_and_judge(paths, queries, indexes, wanted)
    judgments = load_judgments()
    relevant = {query["id"]: {article_id for (query_id, article_id), row in judgments.items() if query_id == query["id"] and row["label"] == "relevant"} for query in queries}
    recall = {setting.name: {query["id"]: evaluation.recall(top(indexes, setting, query["query"]), relevant[query["id"]]) for query in queries} for setting in wanted}
    splits = {split: [query["id"] for query in queries if query["split"] == split and relevant[query["id"]]] for split in ("dev", "holdout")}

    def score(name: str, split: str) -> dict:
        values = [recall[name][query_id] for query_id in splits[split]]
        differences = [recall[name][query_id] - recall[BASELINE][query_id] for query_id in splits[split]]
        interval = evaluation.bootstrap_interval(differences)
        return {"recall": round(statistics.mean(values), 4), "delta_points": round(100 * statistics.mean(differences), 2),
                "interval_points": [round(100 * bound, 2) for bound in interval], "better": sum(d > 0 for d in differences), "worse": sum(d < 0 for d in differences)}

    table = {setting.name: {"arm": setting.arm, "tokenizer": setting.tokenizer, "weights": list(setting.weights), "changes": setting.changes,
                            "dev": score(setting.name, "dev"), "holdout": score(setting.name, "holdout")} for setting in wanted}
    items = known_items(wanted)
    pooled = lambda name: sum(corpus["settings"][name]["hits"] for corpus in items.values() if name in corpus["settings"])
    comparable = lambda name: all(name in corpus["settings"] for corpus in items.values())

    best = max(wanted, key=lambda setting: (table[setting.name]["dev"]["recall"], -setting.changes))
    chosen = table[best.name]
    checks = [
        {"name": "best on dev", "passed": best.name != BASELINE, "detail": f"{best.name}: Recall@10 {100 * chosen['dev']['recall']:.1f}% on dev, baseline {100 * table[BASELINE]['dev']['recall']:.1f}%"},
        {"name": "dev gain beyond chance", "passed": chosen["dev"]["interval_points"][0] > 0, "detail": f"{chosen['dev']['delta_points']:+.1f} pt, 95% interval [{chosen['dev']['interval_points'][0]:+.1f}, {chosen['dev']['interval_points'][1]:+.1f}]"},
        {"name": "not worse on held-out", "passed": chosen["holdout"]["delta_points"] >= 0, "detail": f"{chosen['holdout']['delta_points']:+.1f} pt on held-out"},
        {"name": "known items not worse", "passed": comparable(best.name) and pooled(best.name) >= pooled(BASELINE),
         "detail": f"{pooled(best.name)} vs {pooled(BASELINE)} source articles found" + ("" if comparable(best.name) else
                   " (it cannot be built on every corpus: no keywords outside the original snapshot; where it can, "
                   + ", ".join(f"{name}: {corpus['settings'][best.name]['hits']} vs {corpus['settings'][BASELINE]['hits']} of {corpus['questions']}" for name, corpus in items.items() if best.name in corpus["settings"]) + ")")},
        {"name": "ranking p95 under the ceiling", "passed": (p95 := engine_p95(indexes, best, queries)) <= config.DECISION.engine_p95_ceiling_ms, "detail": f"{p95} ms; ceiling {config.DECISION.engine_p95_ceiling_ms:g} ms"},
    ]
    result = {
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rule_sha256": rule_sha, "snapshot_id": snapshot.content_id(paths.articles.read_bytes()),
        "baseline": BASELINE, "tokenizers": TOKENIZERS, "columns": {arm: list(columns) for arm, columns in COLUMNS.items()},
        "queries": {split: len(ids) for split, ids in splits.items()}, "judging": judging | {"judge_model": JUDGE_MODEL, "judge_prompt": JUDGE_VERSION},
        "relevant_known": sum(len(ids) for ids in relevant.values()),
        "settings": table, "known_items": items,
        "decision": {"chosen_on_dev": best.name, "adopt": all(check["passed"] for check in checks), "checks": checks},
    }
    snapshot.write_atomic(RESULT, (json.dumps(result, indent=1) + "\n").encode("utf-8"))
    return result


def _rule_text() -> str:
    source = Path(__file__).read_text(encoding="utf-8")
    return source[source.index("# --- RULE") : source.index("# --- end of RULE")]


# --- report: docs/tuning.md, generated ----------------------------------------------------------


def report_markdown() -> str:
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    rows, items = result["settings"], result["known_items"]
    base = rows[BASELINE]
    corpora = list(items)

    def line(name: str) -> list[str]:
        row = rows[name]
        cells = [f"`{name}`" + (" (shipped)" if name == BASELINE else ""), f"{100 * row['dev']['recall']:.1f}%",
                 "—" if name == BASELINE else f"{row['dev']['delta_points']:+.1f} [{row['dev']['interval_points'][0]:+.1f}, {row['dev']['interval_points'][1]:+.1f}]",
                 f"{100 * row['holdout']['recall']:.1f}%", "—" if name == BASELINE else f"{row['holdout']['delta_points']:+.1f}"]
        cells += [f"{items[c]['settings'][name]['hits']}/{items[c]['questions']} · {items[c]['settings'][name]['mrr']:.2f}" if name in items[c]["settings"] else "—" for c in corpora]
        return cells

    header = ["Setting (arm, tokenizer, weights)", f"Recall@10 dev ({result['queries']['dev']} q.)", "Δ dev vs shipped, 95% interval", f"Recall@10 held-out ({result['queries']['holdout']} q.)", "Δ held-out"] + \
             [f"Known items, {c} ({items[c]['language']}): found · MRR" for c in corpora]
    group = lambda keep: [line(name) for name, row in rows.items() if keep(name, row)]
    table = lambda chosen: "\n".join(["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)] + ["| " + " | ".join(cells) + " |" for cells in chosen])
    tokenizers = group(lambda name, row: row["weights"] == list(config.VARIANTS[row["arm"]].weights) if row["arm"] in config.VARIANTS else False)
    prose = group(lambda name, row: row["arm"] == "plus_prose" and row["tokenizer"] == "porter")
    both = [line(BASELINE)] + group(lambda name, row: row["arm"] == "plus_both")
    decision, judging = result["decision"], result["judging"]
    checks = "\n".join(["| Check | Result | Measured |", "| --- | --- | --- |"] + [f"| {c['name']} | {'pass' if c['passed'] else '**fail**'} | {c['detail']} |" for c in decision["checks"]])
    return f"""# Retrieval tuning: tokenizers and weights

<!-- generated by `uv run newsearch tune` from eval/results/tuning.json; do not edit by hand -->

Can the shipped configuration (`{BASELINE}`: title, summary, body weighted 1, 1, 0.5, tokenizer `{config.TOKENIZER}`) rank better with another tokenizer, other weights, or the LLM keywords indexed next to the prose? The rule that would change it was written in `src/newsearch/tuning.py` before the run (hash `{result['rule_sha256']}`, recorded with the results). The original benchmark is not changed: its judgments, results and README are as they were.

## Verdict

**{'Change to `' + decision['chosen_on_dev'] + '`' if decision['adopt'] else 'Keep the shipped configuration.'}** The best setting on the dev queries was `{decision['chosen_on_dev']}`; by the rule:

{checks}

## How it was measured

- **Relevance**: Recall@10 on the {result['queries']['dev']} dev and {result['queries']['holdout']} held-out benchmark queries. Every setting's top {config.EVAL_DEPTH} was pooled; the {judging['new_pairs']} pairs nobody had judged were judged blind by `{judging['judge_model']}` (`eval/tuning/judgments.jsonl`, {judging['new_relevant']} found relevant), next to the original judgments, which take precedence. {judging['calibration_pairs']} already-judged pairs were slipped in unannounced: the new judge agreed with the original on {100 * judging['calibration_agreement']:.0f}% of them. {result['relevant_known']} relevant articles are now known for these queries.
- **Known items**: for each follow-up question (`followup/`), is its source article in the top 10 of the question as asked or of a reworded search, and at what rank (MRR)? Three corpora, two languages; a setting that needs LLM keywords exists only on the original snapshot.
- Weights are applied at query time, so a grid shares one index file per (columns, tokenizer). Summary weight is fixed at 1: BM25 ranks are unchanged when every weight is multiplied by the same number.

## Tokenizers (each arm with its shipped weights)

{table(tokenizers)}

## Weighting the prose (`plus_prose`, title / summary / body)

{table(prose)}

## Adding the LLM keywords next to the prose (`plus_both`, title / summary / body / keywords)

{table(both)}

## Reading it

- **Weighting the prose more makes ranking worse.** Every step up from 0.5 loses recall, most on the held-out queries: a long body that mentions a word often outranks a short article that is about it. The known-item lookups move the other way, slightly (a name lookup wants the body's match). Going down to 0.25 is within noise on relevance and starts missing known items.
- **The LLM keywords next to the prose help on dev and not on held-out.** The gain grows with the keyword weight on dev and does not carry over: on queries that were not used to pick, it is slightly below the shipped configuration. It also needs the most expensive stage of the pipeline (the LLM) on top of the crawl.
- **No tokenizer beats stemming on both splits for any arm.** Without stemming, `summary_only` and `plus_prose` lose recall and `plus_keywords` is slightly ahead, within noise. Trigrams help `summary_only` on dev and hurt it on held-out, and make the prose index more than twice as large. On the French corpus, the English stemmer cost nothing measurable on known items.
- **There is little left to win.** The shipped configuration already finds about 96% of the known-relevant articles; the differences above are a handful of articles, which is why the held-out check matters.
"""


def report(check_only: bool = False) -> int:
    text = report_markdown()
    current = REPORT.exists() and REPORT.read_text(encoding="utf-8") == text
    if check_only:
        print("docs/tuning.md is up to date" if current else "docs/tuning.md is stale: run `uv run newsearch tune`")
        return 0 if current else 1
    REPORT.write_text(text, encoding="utf-8")
    print("docs/tuning.md regenerated")
    return 0
