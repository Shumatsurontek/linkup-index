"""The benchmark at scale: on a corpus a hundred times larger, does an index still put the right
article in the ten cards, and how fast? `config.SCALE_RULE`, fixed before any run.

Sixty hand-read queries cannot be judged against 100,000 articles. This benchmark turns the
question round: take an article, have a model write the question a reader would ask that this
article answers, and see whether each index returns that article for it. The answer is known
by construction, so nothing has to be judged.

    sample   articles of the corpus, spread over its languages, fixed seed
    draft    a paid model writes one question per article, with the passage that answers it
    check    a question is kept only if that passage is in the article, word for word
    score    Hit@10 and reciprocal rank of the source article, per index and per language

Limits, written in the result file:
- The writer reads the article's text, so its question tends to use the text's words: this
  favours the index that holds the text. It measures "can the article be found again", not
  "is this what a user would have typed".
- Another article may answer the question as well; only the source counts, so Hit@10 is a
  lower bound.
- The tokenizer stems English. Results are given per language; a language written without
  spaces is not searchable by word at all with this tokenizer, and its row shows it.

It never touches eval/queries.json, eval/judgments.jsonl, config.DECISION or the README verdict.
"""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from newsearch import config
from newsearch.benchmarks import agentbench, evaluation, followup
from newsearch.config import SCALE_RULE, Paths
from newsearch.engine import index, indexer, retrieval, snapshot

WRITER_MODEL = followup.WRITER_MODEL  # not a model that indexes or ranks anything here
WRITER_VERSION = "scale-writer-v1"
ARTICLES_PER_CALL = 5  # one session writes this many questions: a session's start-up is most of a short call
BODY_CHARS = 4_000  # of an article's text shown to the writer; the passage it cites must be in that part
CONCURRENCY = 4
MIN_PER_LANGUAGE = 20  # a language of the corpus gets at least this many articles in the sample, if it has them
MIN_LANGUAGE_ROW = 30  # questions a language needs for its own row in the result
ENGLISH = "en"

WRITER_SYSTEM = """You write search questions for a news search benchmark. You receive several articles, each with a number, its language, its title, its summary and the start of its text.

For each article, write ONE question that a reader would ask a search engine BEFORE reading it, and that this article answers.
- Write it in the article's language, in one sentence, as that reader would type it.
- It must be about this story specifically: name who or what or where, so that this article is the answer and not any article on the topic.
- Do not copy the title, and do not quote the article's sentences.
- evidence: the passage of the text that answers the question, copied EXACTLY, character for character, 200 characters at most.
- usable: false when the article states no specific fact a question could be about (a listing, a horoscope, a page of links); then leave the rest empty.
- question_en: only when the article says `also in English: yes`: the same question in English. Otherwise leave it empty.

Return one entry per article, with its number."""

WRITER_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["questions"], "properties": {"questions": {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["n", "usable", "question", "question_en", "evidence"],
    "properties": {"n": {"type": "integer"}, "usable": {"type": "boolean"}, "question": {"type": "string"}, "question_en": {"type": "string"}, "evidence": {"type": "string"}}}}}}

LIMITS = [
    "The writer reads the article's text, so a question tends to use the text's words: this favours the index that holds the text.",
    "Only the source article counts as found; another article may answer the question too, so Hit@10 is a lower bound.",
    "The tokenizer stems English; a language written without spaces is not searchable by word with it. Read the per-language rows.",
    "Latency is measured in process, on one machine, on the questions of this benchmark.",
]


class OverBudget(RuntimeError):
    """Writing the questions asked for would cost more than `SCALE_RULE.budget_usd`."""


def directory(paths: Paths) -> Path:
    return paths.root / "eval" / "scale"


def sample(paths: Paths, size: int | None = None) -> list[dict]:
    """`size` articles with text, spread over the corpus's languages: each language its share,
    and at least MIN_PER_LANGUAGE when it has them. The order is a fixed shuffle (a hash of the
    seed and the id), so the first N of it are themselves a sample: the pilot is its first hundred."""
    size = SCALE_RULE.questions if size is None else size
    meta = snapshot.load_by_id(paths.article_meta)
    assert meta, "this benchmark runs on a corpus made by `newsearch harvest`: it reads each article's language from meta.jsonl"
    with_text = {row["id"] for row in snapshot.load_by_id(paths.crawl).values() if row["body_sha"]}
    order = lambda article_id: hashlib.sha256(f"{SCALE_RULE.seed}:{article_id}".encode()).hexdigest()
    by_language: dict[str, list[str]] = {}
    for article_id in sorted(with_text & set(meta), key=order):
        by_language.setdefault(meta[article_id]["language"], []).append(article_id)
    total = sum(len(ids) for ids in by_language.values())
    quota = {language: min(len(ids), max(MIN_PER_LANGUAGE, round(size * len(ids) / total))) for language, ids in by_language.items()}
    chosen = [article_id for language, ids in by_language.items() for article_id in ids[: quota[language]]]
    chosen = sorted(chosen, key=order)[:size]
    cross = 0
    out = []
    for article_id in chosen:
        language = meta[article_id]["language"]
        wants_english = language not in (ENGLISH, "und") and cross < SCALE_RULE.cross_language_questions
        cross += wants_english
        out.append({"article_id": article_id, "language": language, "also_english": wants_english})
    return out


def _shown(paths: Paths, article: dict) -> str:
    return (followup.body_text(paths, article["id"]) or "")[:BODY_CHARS]


def _prompt(paths: Paths, batch: list[dict], articles: dict[str, dict]) -> str:
    parts = []
    for number, item in enumerate(batch, 1):
        article = articles[item["article_id"]]
        parts.append(f"### Article {number}\nlanguage: {item['language']}\nalso in English: {'yes' if item['also_english'] else 'no'}\ntitle: {article['title']}\nsummary: {article['summary']}\ntext:\n{_shown(paths, article)}")
    return "\n\n".join(parts)


def _write(paths: Paths, batch: list[dict], articles: dict[str, dict]) -> dict:
    """One session of the writer for one batch, cached by exactly what it was shown."""
    prompt = _prompt(paths, batch, articles)
    key = hashlib.sha256(json.dumps([WRITER_VERSION, WRITER_MODEL, prompt], ensure_ascii=False).encode()).hexdigest()[:16]
    cached = directory(paths) / "calls" / f"{key}.json"
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    started = time.perf_counter()
    try:
        events = agentbench.claude(prompt, model=WRITER_MODEL, system=WRITER_SYSTEM, schema=WRITER_SCHEMA, mcp=None, tools=())
        result = agentbench.final(events)
        last = next((event for event in reversed(events) if event.get("type") == "result"), {})
        error = None if result else str(last.get("result") or last.get("subtype") or "the session ended without a structured answer")[:300]
    except Exception as failure:  # a session that fails is a batch without questions, recorded as such and not cached
        result, error = None, f"{type(failure).__name__}: {str(failure)[:200]}"
    call = {"articles": [item["article_id"] for item in batch], "questions": result["structured_output"]["questions"] if result else [],
            "cost_usd": (result or {}).get("total_cost_usd") or 0.0, "error": error, "wall_s": round(time.perf_counter() - started, 1)}
    if error is None:
        snapshot.write_atomic(cached, (json.dumps(call, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
    return call


def check(draft: dict, article: dict, shown: str) -> str | None:
    """None when the draft can be kept; otherwise why not. The passage it cites must be in the
    part of the article the writer was shown, word for word: a question whose answer cannot be
    pointed at is not a question about this article."""
    if not draft.get("usable"):
        return "the writer found nothing to ask"
    question, evidence = draft.get("question", "").strip(), " ".join(draft.get("evidence", "").split())
    if not retrieval.words(question):
        return "no question"
    if not evidence or not (followup._flat(evidence) in followup._flat(shown) or evidence in " ".join(shown.split())):
        return "the passage cited is not in the article"
    if followup._flat(question) == followup._flat(article["title"]):
        return "the question is the title"
    return None


def draft(paths: Paths, count: int) -> dict:
    """CLAUDE (paid). Writes the questions of the first `count` articles of the sample and
    returns what it cost. Refuses to start when what is left to write, at the cost per article
    measured so far, would pass `SCALE_RULE.budget_usd`; stops if the money spent does."""
    chosen = sample(paths)[:count]
    articles = {article["id"]: article for article in snapshot.load(paths.articles)[1]}
    batches = [chosen[at:at + ARTICLES_PER_CALL] for at in range(0, len(chosen), ARTICLES_PER_CALL)]
    spent_before = spent(paths)
    if spent_before["articles"]:
        per_article = spent_before["cost_usd"] / spent_before["articles"]
        ahead = per_article * max(len(chosen) - spent_before["articles"], 0)
        if spent_before["cost_usd"] + ahead > SCALE_RULE.budget_usd:
            raise OverBudget(f"{len(chosen)} questions would cost about ${spent_before['cost_usd'] + ahead:.2f} (${per_article:.4f} per article so far), over the ${SCALE_RULE.budget_usd:.0f} budget")
    elif count > SCALE_RULE.pilot_questions:
        raise OverBudget(f"no cost has been measured yet: write the first {SCALE_RULE.pilot_questions} questions first (`scale-bench pilot`)")

    calls = []
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as workers:
        for at in range(0, len(batches), CONCURRENCY):  # a few sessions at a time, and the budget read between them
            group = list(workers.map(lambda batch: _write(paths, batch, articles), batches[at:at + CONCURRENCY]))
            if all(call["error"] for call in group):
                raise RuntimeError(f"all writer sessions in this group failed: {group[0]['error']}")
            calls.extend(group)
            if spent(paths)["cost_usd"] > SCALE_RULE.budget_usd:
                raise OverBudget(f"stopped: ${spent(paths)['cost_usd']:.2f} spent, over the ${SCALE_RULE.budget_usd:.0f} budget")

    kept, refused = [], {}
    for batch, call in zip(batches, calls):
        by_number = {entry["n"]: entry for entry in call["questions"]}
        for number, item in enumerate(batch, 1):
            article = articles[item["article_id"]]
            reason = call["error"] and "the writer's session failed" or check(by_number.get(number, {}), article, _shown(paths, article))
            if reason:
                refused[reason] = refused.get(reason, 0) + 1
                continue
            entry = by_number[number]
            kept.append({"id": f"{item['article_id']}:own", "article_id": item["article_id"], "language": item["language"], "split": "own_language", "question": entry["question"].strip()})
            if item["also_english"] and retrieval.words(entry.get("question_en", "")):
                kept.append({"id": f"{item['article_id']}:en", "article_id": item["article_id"], "language": item["language"], "split": "in_english", "question": entry["question_en"].strip()})
    snapshot.write_atomic(directory(paths) / "questions.jsonl", "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in kept).encode("utf-8"))
    now = spent(paths)
    return {"articles": len(chosen), "questions_kept": len(kept), "refused": dict(sorted(refused.items())), "cost_usd": round(now["cost_usd"], 4), "cost_this_run_usd": round(now["cost_usd"] - spent_before["cost_usd"], 4),
            "cost_per_article_usd": round(now["cost_usd"] / now["articles"], 5) if now["articles"] else None, "budget_usd": SCALE_RULE.budget_usd,
            "full_run_would_cost_usd": round(now["cost_usd"] / now["articles"] * SCALE_RULE.questions, 2) if now["articles"] else None}


def spent(paths: Paths) -> dict:
    """What the writer has cost on this corpus so far, from the sessions kept on disk."""
    calls = [json.loads(file.read_text(encoding="utf-8")) for file in sorted((directory(paths) / "calls").glob("*.json"))]
    return {"calls": len(calls), "articles": sum(len(call["articles"]) for call in calls), "cost_usd": sum(call["cost_usd"] for call in calls)}


# --- scoring: pure functions of what each index returned ------------------------------------------


def rank_of(source: str, returned: list[str]) -> int | None:
    return returned.index(source) + 1 if source in returned else None


def summarize(rows: list[dict], arms: tuple[str, ...]) -> dict:
    """Hit@10 and mean reciprocal rank per arm, and the gain of each arm over the first, paired by question."""
    control = arms[0]
    out = {"questions": len(rows), "arms": {}}
    for arm in arms:
        hits = [1.0 if row["ranks"][arm] else 0.0 for row in rows]
        out["arms"][arm] = {"hit_at_10": sum(hits) / len(hits) if hits else None, "mrr": sum(1 / row["ranks"][arm] if row["ranks"][arm] else 0.0 for row in rows) / len(rows) if rows else None}
        if arm != control:
            differences = [(1.0 if row["ranks"][arm] else 0.0) - (1.0 if row["ranks"][control] else 0.0) for row in rows]
            interval = evaluation.bootstrap_interval(differences)
            out["arms"][arm]["gain"] = {"points": 100 * sum(differences) / len(differences) if differences else None, "interval_points": [100 * bound for bound in interval] if interval else None}
    return out


def percentile(values: list[float], share: float) -> float | None:
    return sorted(values)[min(len(values) - 1, int(share * len(values)))] if values else None


def decide(summary: dict, latency: dict) -> dict:
    """Applies `config.SCALE_RULE`: the candidate replaces the control at scale only if its gain
    is beyond chance and it answers under the ceiling. A missing measurement fails its check."""
    control, candidate = SCALE_RULE.arms
    gain = summary["arms"][candidate].get("gain") or {}
    checks = {
        "gain_beyond_chance": bool(gain.get("interval_points")) and gain["interval_points"][0] > 0,
        "candidate_under_ceiling": latency.get(candidate, {}).get("p95_ms") is not None and latency[candidate]["p95_ms"] <= SCALE_RULE.p95_ceiling_ms,
        "control_under_ceiling": latency.get(control, {}).get("p95_ms") is not None and latency[control]["p95_ms"] <= SCALE_RULE.p95_ceiling_ms,
    }
    return {"index": candidate if checks["gain_beyond_chance"] and checks["candidate_under_ceiling"] else control, "checks": checks, "rule": SCALE_RULE.describe()}


def score(paths: Paths, map_sources: tuple[str, ...] = (), publish: Path | None = None) -> dict:
    """Runs every kept question through each index (free: no model) and writes the result.
    `map_sources`: also embed the questions with these vector sources and see which puts a
    question next to its article (OLLAMA when a source is a model).
    `publish`: a second place to write the result, which holds numbers and no article text: the
    copy the repository commits, the corpus itself being too large to."""
    questions = [json.loads(line) for line in (directory(paths) / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert questions, "no question to score: run `scale-bench pilot` first"
    snapshot_id, articles = snapshot.load(paths.articles)
    opened = {arm: index.open_arm(paths, config.VARIANTS[arm].columns) for arm in SCALE_RULE.arms}
    rows, times = [], {arm: [] for arm in SCALE_RULE.arms}
    for question in questions:
        ranks = {}
        for arm, idx in opened.items():
            found = retrieval.search(idx, question["question"], config.VARIANTS[arm], config.RECALL_DEPTH)
            ranks[arm] = rank_of(question["article_id"], [hit.id for hit in found.hits])
            times[arm].append(found.retrieval_ms)
        rows.append({**{key: question[key] for key in ("id", "language", "split")}, "ranks": ranks})
    latency = {arm: {"p50_ms": percentile(values, 0.5), "p95_ms": percentile(values, 0.95), "max_ms": max(values), "searches": len(values)} for arm, values in times.items()}
    own = [row for row in rows if row["split"] == "own_language"]
    languages = sorted({row["language"] for row in own}, key=lambda language: -sum(1 for row in own if row["language"] == language))
    result = {
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "snapshot_id": snapshot_id, "articles": len(articles),
        "index_ids": {arm: idx.index_id for arm, idx in opened.items()}, "index_bytes": {arm: index.index_path(paths, idx.index_id).stat().st_size for arm, idx in opened.items()},
        "writer": {"model": WRITER_MODEL, "version": WRITER_VERSION, "articles_per_call": ARTICLES_PER_CALL, "body_chars": BODY_CHARS, **spent(paths)},
        "bootstrap": {"draws": config.DECISION.bootstrap_draws, "seed": config.DECISION.bootstrap_seed, "confidence": config.DECISION.confidence},
        "summary": {"own_language": summarize(own, SCALE_RULE.arms), "in_english": summarize([row for row in rows if row["split"] == "in_english"], SCALE_RULE.arms)},
        "by_language": {language: summarize(found, SCALE_RULE.arms) for language in languages if len(found := [row for row in own if row["language"] == language]) >= MIN_LANGUAGE_ROW},
        "latency": latency,
        "limits": LIMITS,
    }
    result["verdict"] = decide(result["summary"]["own_language"], latency)
    if map_sources:
        result["map"] = _map_sources(paths, questions, map_sources)
    for target in filter(None, (paths.scale_quality, publish)):
        snapshot.write_atomic(target, (json.dumps(result, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    return result


def _map_sources(paths: Paths, questions: list[dict], sources: tuple[str, ...]) -> dict:
    """Which vectors put a question next to its article: Hit@10 of the source article among the
    question's nearest articles, each source against the first. Same shape as `config.MAP_RULE`."""
    texts = directory(paths) / "question-texts.jsonl"
    snapshot.write_atomic(texts, "".join(json.dumps({"id": question["id"], "text": question["question"]}, ensure_ascii=False) + "\n" for question in questions).encode("utf-8"))
    by_id = {question["id"]: question for question in questions}
    rows: dict[str, dict] = {question["id"]: {**{key: question[key] for key in ("id", "language", "split")}, "ranks": {}} for question in questions}
    for source in sources:
        indexer.embed(paths, source, texts=texts)
        report = indexer.neighbours(paths, source, config.MAP_RULE.neighbours, of_queries=True)
        with open(report["path"], encoding="utf-8") as neighbours:
            for line in neighbours:
                found = json.loads(line)
                rows[found["id"]]["ranks"][source] = rank_of(by_id[found["id"]]["article_id"], found["neighbours"])
    scored = [row for row in rows.values() if set(row["ranks"]) == set(sources)]
    out = {split: summarize([row for row in scored if row["split"] == split], sources) for split in ("own_language", "in_english")}
    gain = (out["own_language"]["arms"][sources[-1]].get("gain") or {}) if len(sources) > 1 else {}
    out["questions_without_all_sources"] = len(rows) - len(scored)
    out["verdict"] = {"source": sources[-1] if gain.get("interval_points") and gain["interval_points"][0] > 0 else sources[0],
                      "rule": "the model replaces the vectors that need no model only if the interval of its gain, on questions in the article's own language, is entirely above zero"}
    return out
