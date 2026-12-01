"""Follow-up benchmark: is there a use case where indexing the article body pays for itself?

The original benchmark (eval/, `agentbench.py`) found that an agent answers as well on
title + summary as on the full text: it rewords its searches. This module looks for the case
where rewording cannot help, on other articles, and keeps everything apart from the original:
each corpus has its own root under `followup/`, with the layout of `config.Paths`.

    corpora     French news (questions asked in English), technical notices, and the original
                English snapshot as the same-language control
    questions   three kinds of need, fixed before any article was read (NEEDS below); a writer
                model instantiates them on sampled articles, and code checks where the decisive
                passage is: in the body and not in the title or summary, or the reverse
    pilot       retrieval only, on every corpus, to pick the strongest case
    benchmark   the agent benchmark of `agentbench.py` on the chosen corpus, fresh questions,
                against the criteria in WIN, which were written before it ran

Only two arms: `summary_only` and `plus_prose`. Both get the same agent, the same instruction
to translate and reword, the same tool budget, and the same `disclose` on any article found.
"""

import json
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from newsearch import config
from newsearch.engine import index, indexer, ingest, retrieval, snapshot
from newsearch.benchmarks import agentbench, evaluation
from newsearch.config import ROOT, Paths
from newsearch.engine.ingest import Feed

ARMS = ("summary_only", "plus_prose")  # the control first


@dataclass(frozen=True)
class CorpusPaths(Paths):
    """The layout of `config.Paths`, with the agent transcripts under the follow-up's own
    directory: the control corpus reads the original snapshot and writes nothing next to it."""

    home: Path = ROOT

    @property
    def agent_runs(self) -> Path: return self.home / "data" / "agent"


@dataclass(frozen=True)
class Corpus:
    name: str
    language: str
    reader: str  # who asks, for the question writer
    feeds: tuple[Feed, ...] = ()  # none: the original snapshot, read in place

    @property
    def home(self) -> Path: return ROOT / "followup" / self.name
    @property
    def paths(self) -> CorpusPaths: return CorpusPaths(self.home if self.feeds else ROOT, self.home)
    @property
    def questions(self) -> Path: return self.home / "eval" / "followup-questions.json"
    @property
    def results(self) -> Path: return self.home / "eval" / "results"
    @property
    def evidence(self) -> Path: return self.home / "local" / "evidence.json"  # publishers' sentences: never committed


def _feeds(source: str, *urls: str) -> tuple[Feed, ...]:
    return tuple(Feed(f"{source.lower().replace(' ', '_').replace('-', '_')}_{number}", source, url) for number, url in enumerate(urls))


# Feeds whose summary is a few dozen words. A feed that carries the whole article (TV5MONDE,
# CISA, Kubernetes, GitLab...) is left out: there, title + summary already is the full text.
FRENCH = (
    *_feeds("France 24", "https://www.france24.com/fr/rss", "https://www.france24.com/fr/afrique/rss", "https://www.france24.com/fr/europe/rss", "https://www.france24.com/fr/france/rss"),
    *_feeds("RFI", "https://www.rfi.fr/fr/rss", "https://www.rfi.fr/fr/afrique/rss", "https://www.rfi.fr/fr/europe/rss", "https://www.rfi.fr/fr/france/rss"),
    *_feeds("franceinfo", "https://www.francetvinfo.fr/titres.rss", "https://www.francetvinfo.fr/monde.rss", "https://www.francetvinfo.fr/politique.rss", "https://www.francetvinfo.fr/economie.rss", "https://www.francetvinfo.fr/societe.rss"),
    *_feeds("Radio-Canada", "https://ici.radio-canada.ca/rss/4159"),
    *_feeds("RTS", "https://www.rts.ch/info/?format=rss/news"),
    *_feeds("RTBF", "https://rss.rtbf.be/article/rss/highlight_rtbf_info.xml"),
    *_feeds("Euronews", "https://fr.euronews.com/rss"),
    *_feeds("Le Monde", "https://www.lemonde.fr/rss/une.xml", "https://www.lemonde.fr/international/rss_full.xml", "https://www.lemonde.fr/economie/rss_full.xml"),
    *_feeds("20 Minutes", "https://www.20minutes.fr/feeds/rss-une.xml"),
    *_feeds("Ouest-France", "https://www.ouest-france.fr/rss/une"),
    *_feeds("La Presse", "https://www.lapresse.ca/actualites/rss"),
    *_feeds("Le Devoir", "https://www.ledevoir.com/rss/manchettes.xml"),
    *_feeds("BBC Afrique", "https://feeds.bbci.co.uk/afrique/rss.xml"),
    *_feeds("Libération", "https://www.liberation.fr/arc/outboundfeeds/rss-all/?outputType=xml"),
    *_feeds("HuffPost", "https://www.huffingtonpost.fr/feeds/index.xml"),
)
TECHNICAL = (
    *_feeds("Debian Security", "https://www.debian.org/security/dsa"),
    *_feeds("Ubuntu Security", "https://ubuntu.com/security/notices/rss.xml"),
    *_feeds("GitHub", "https://github.blog/feed/", "https://github.blog/changelog/feed/"),
    *_feeds("Cloudflare", "https://blog.cloudflare.com/rss/"),
    *_feeds("Mozilla Security", "https://blog.mozilla.org/security/feed/"),
    *_feeds("Docker", "https://www.docker.com/blog/feed/"),
    *_feeds("HashiCorp", "https://www.hashicorp.com/blog/feed.xml"),
    *_feeds("curl", "https://daniel.haxx.se/blog/feed/"),
    *_feeds("Go", "https://go.dev/blog/feed.atom"),
    *_feeds("Python", "https://blog.python.org/feeds/posts/default"),
    *_feeds("LWN", "https://lwn.net/headlines/rss"),
    *_feeds("OpenSSL", "https://openssl-library.org/post/index.xml"),
)

CORPORA = {
    "crosslang": Corpus("crosslang", "French",
                        "an English-speaking analyst who monitors the French-language press: due diligence on people and companies, tracking a story abroad, checking a figure", FRENCH),
    "technical": Corpus("technical", "English",
                        "an engineer or security analyst who searches vendor notices, release notes and engineering posts: is this CVE, package, flag or version mentioned, and what is said", TECHNICAL),
    # The original snapshot, questions in the language of the articles: what the body is worth without a language gap.
    "news": Corpus("news", "English", "an analyst who monitors the English-language press: due diligence on people and companies, tracking a story, checking a figure"),
}

MIN_BODY_WORDS = 150  # an article shorter than this has little that its summary lacks


# --- corpora ----------------------------------------------------------------------------------


def build(corpus: Corpus) -> dict:
    """Feeds -> crawl -> prune -> the two indexes, with what each stage cost. NETWORK on the
    first run for a corpus with feeds; the snapshot is then frozen and the crawl is cached."""
    paths = corpus.paths
    report: dict = {"corpus": corpus.name, "language": corpus.language}
    if corpus.feeds and not paths.articles.exists():
        fetched = ingest.refresh(paths.articles, paths.manifest, corpus.feeds)
        report["feeds_failed"] = [feed["key"] for feed in fetched["feeds"] if feed["error"]]
    if corpus.feeds:
        started = time.perf_counter()
        crawl = indexer.crawl(paths)
        prune = indexer.prune(paths)
        report["crawl"] = {key: crawl[key] for key in ("statuses", "requested_this_run", "bytes_ok", "cpu_s")} | {"wall_s": round(time.perf_counter() - started, 1)}
        report["prune"] = {key: prune[key] for key in ("articles", "with_body", "words_total", "words_median", "cpu_s")}
    report["indexes"] = {}
    for variant_id in ARMS:
        built = index.build(paths, config.VARIANTS[variant_id].columns)
        report["indexes"][variant_id] = {"index_id": built.index_id, "articles": built.article_count, "indexed_words": built.indexed_words, "size_bytes": built.size_bytes,
                                         "build_ms": round(1000 * built.build_seconds, 1), "build_cpu_ms": round(1000 * built.cpu_seconds, 1)}
    return report


# --- questions --------------------------------------------------------------------------------

# What a reader of this kind actually needs, written before any article was read. The writer
# model instantiates a need on an article; it does not choose the need.
NEEDS = {
    "screening": "You track one specific person, organisation, company, place, product or identifier. This article mentions it in its body, not in its title or summary. "
                 "You do not know what the article is about. Ask what is reported about it. Name it exactly as the body writes it and say nothing about the article's main story.",
    "fact_check": "You follow the story this article covers and you need one specific fact that only its body gives: a figure, a date, an amount, a name, a cause. "
                  "Refer to the story the way an outsider would, then ask for that fact.",
    "gist": "You want to know what happened. The title and the summary are enough to answer.",
}
BODY_NEEDS = ("screening", "fact_check")  # the decisive passage is in the body only
WRITER_MODEL = "claude-haiku-5-5"  # not the model that answers, not the model that grades
WRITER_VERSION = "followup-writer-v1"
BODY_CHARS = 12_000  # of the body shown to the writer; its evidence must come from that part
ANCHOR_MAX_ARTICLES = 2  # a tracked name found in more articles than this is not one question with one answer
DRAFT_OVERSAMPLE = 3.0  # articles tried per question wanted: many articles have no usable body-only detail
DRAFT_ROUNDS = 4

WRITER_SYSTEM = """You write one search question that a real reader would ask, from one article. The question is asked BEFORE reading the article, by someone who cannot see it.
Write the question and the answer in English, whatever the language of the article.

Return:
- usable: false if this article has nothing that fits the need; then say why in `reason` and leave the rest empty.
- question: one sentence, natural, as that reader would type it to a research assistant. Do not quote or paraphrase the article's sentences.
- answer: the fact a correct answer must state, 25 words at most.
- evidence: the passage of the article that gives the answer, copied EXACTLY, character for character, 240 characters at most.
- anchor: copied EXACTLY from the article. For a tracked entity: its name as written. For a specific fact: the decisive term of the answer as written (the number, the name, the date). Empty when the need says title and summary are enough.
- reason: one short sentence."""

WRITER_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["usable", "question", "answer", "evidence", "anchor", "reason"],
                 "properties": {"usable": {"type": "boolean"}, "question": {"type": "string"}, "answer": {"type": "string"}, "evidence": {"type": "string"}, "anchor": {"type": "string"}, "reason": {"type": "string"}}}


def _flat(text: str) -> str:
    """Words only, lower-cased, single-spaced, padded: `_flat(a) in _flat(b)` is "a appears in b, word for word"."""
    return " " + " ".join(retrieval.words(text)) + " "


QUESTION_WORDS = retrieval.REQUEST_WORDS | frozenset(
    "what which who whom whose when where why how does did do done said say says saying reported reports according mentioned mention role there been being have has had any its his her "
    "they them than then also more most some such will would could should between during after before over under not but can may known tell described stated including include".split())
CONTENT_WORD_CHARS = 4


def story_words(question: str, anchor: str, article: dict) -> list[str]:
    """Content words a question shares with the article's title or summary, the tracked name apart."""
    head, tracked = set(retrieval.words(article["title"] + " " + article["summary"])), set(retrieval.words(anchor))
    return sorted({word for word in retrieval.words(question) if len(word) >= CONTENT_WORD_CHARS and word not in QUESTION_WORDS and word not in tracked and word in head})


def body_text(paths: Paths, article_id: str) -> str | None:
    file = paths.bodies / f"{article_id}.json"
    return "\n".join(block["text"] for block in json.loads(file.read_text(encoding="utf-8"))["blocks"]) if file.exists() else None


def check(need: str, draft: dict, article: dict, body: str, bodies: dict[str, str]) -> str | None:
    """None when the draft is what the need says it is; otherwise the reason it is rejected.
    This is the definition of "the decisive detail is in the body and not in the title or summary"."""
    if not draft["usable"]:
        return "writer: nothing fits"
    head, text, evidence, anchor = _flat(article["title"] + " " + article["summary"]), _flat(body[:BODY_CHARS]), _flat(draft["evidence"]), _flat(draft["anchor"])
    if len(evidence) < 4 or not draft["question"].strip() or not draft["answer"].strip():
        return "empty field"
    if need == "gist":
        return None if evidence in head else "evidence is not in the title or summary"
    if evidence not in text:
        return "evidence is not in the body, word for word"
    if evidence in head:
        return "evidence is also in the title or summary"
    if len(anchor) < 4 or anchor not in text:
        return "anchor is not in the body, word for word"
    if anchor in head:
        return "anchor is also in the title or summary"
    if need == "screening":
        if anchor not in _flat(draft["question"]):
            return "the question does not name the tracked entity"
        # The need says the reader does not know what the article is about. A content word shared
        # with the title or summary tells the index which article it is, with or without the body.
        # (Across languages this only catches names and cognates: what is left favours title + summary.)
        if story_words(draft["question"], draft["anchor"], article):
            return "the question names the story"
        if sum(1 for other in bodies.values() if anchor in other) > ANCHOR_MAX_ARTICLES:
            return "the tracked entity is in too many articles"
    return None


def _write(corpus: Corpus, article: dict, body: str, need: str) -> dict:
    """One writer call, cached on everything that defines it."""
    prompt = (f"READER\n{corpus.reader}\n\nNEED\n{NEEDS[need]}\n\nARTICLE ({corpus.language})\nTITLE: {article['title']}\nSUMMARY: {article['summary']}\nBODY:\n{body[:BODY_CHARS]}")
    cache = corpus.paths.agent_runs / "writer" / f"{article['id']}-{need}-{agentbench._digest(prompt, WRITER_MODEL, WRITER_VERSION)}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    result = agentbench.final(agentbench.claude(prompt, model=WRITER_MODEL, system=WRITER_SYSTEM, schema=WRITER_SCHEMA, mcp=None, tools=()))
    draft = result["structured_output"] if result else {"usable": False, "question": "", "answer": "", "evidence": "", "anchor": "", "reason": "the writer gave no structured answer"}
    snapshot.write_atomic(cache, json.dumps(draft, ensure_ascii=False).encode("utf-8"))
    return draft


def draft(corpus: Corpus, split: str, wanted: dict[str, int], seed: int, exclude: set[str] = frozenset()) -> tuple[list[dict], dict]:
    """`wanted[need]` questions per need, each from a different article, none from `exclude`.
    Returns the questions and how many drafts were rejected for which reason: the rejection
    rate of the body needs says how common a usable body-only detail is."""
    from concurrent.futures import ThreadPoolExecutor

    paths = corpus.paths
    articles = {article["id"]: article for article in snapshot.load(paths.articles)[1]}
    bodies = {article_id: text for article_id in articles if (text := body_text(paths, article_id)) and len(text.split()) >= MIN_BODY_WORDS}
    flat = {article_id: _flat(text) for article_id, text in bodies.items()}
    pool = sorted(set(bodies) - set(exclude))
    random.Random(seed).shuffle(pool)
    kept: dict[str, list[dict]] = {need: [] for need in wanted}
    rejected: dict[str, dict[str, int]] = {need: {} for need in wanted}
    evidence: dict[str, str] = {}
    for _ in range(DRAFT_ROUNDS):
        jobs = []
        for need, target in wanted.items():
            for _ in range(int((target - len(kept[need])) * DRAFT_OVERSAMPLE + 0.999)):
                if pool:
                    jobs.append((need, pool.pop()))
        if not jobs:
            break
        with ThreadPoolExecutor(max_workers=agentbench.CONCURRENCY) as workers:
            drafts = list(workers.map(lambda job: _write(corpus, articles[job[1]], bodies[job[1]], job[0]), jobs))
        for (need, article_id), written in zip(jobs, drafts):
            reason = check(need, written, articles[article_id], bodies[article_id], flat)
            if reason:
                rejected[need][reason] = rejected[need].get(reason, 0) + 1
            elif len(kept[need]) < wanted[need]:
                number = len(kept[need]) + 1
                question_id = f"{corpus.name[:2]}-{split[0]}{need[0]}{number:02d}"
                kept[need].append({"id": question_id, "split": split, "need": need, "query": written["question"].strip(), "answer": written["answer"].strip(), "anchor": written["anchor"].strip(),
                                   "source_article": article_id, "written_by": f"{WRITER_MODEL} ({WRITER_VERSION})"})
                evidence[question_id] = written["evidence"]
    return [question for need in wanted for question in kept[need]], {"rejected": rejected, "kept": {need: len(rows) for need, rows in kept.items()}, "evidence": evidence}


def save_questions(corpus: Corpus, questions: list[dict], evidence: dict[str, str]) -> None:
    """Questions and reference answers are committed; the copied passages are publishers' text and stay local."""
    existing = json.loads(corpus.questions.read_text(encoding="utf-8")) if corpus.questions.exists() else []
    replaced = {question["id"] for question in questions}
    snapshot.write_atomic(corpus.questions, (json.dumps([q for q in existing if q["id"] not in replaced] + questions, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    known = json.loads(corpus.evidence.read_text(encoding="utf-8")) if corpus.evidence.exists() else {}
    snapshot.write_atomic(corpus.evidence, json.dumps({**known, **evidence}, indent=1, ensure_ascii=False).encode("utf-8"))


# --- pilot: retrieval only, to choose the case --------------------------------------------------

REWRITES = 3  # searches a caller is given per question in the pilot, in the language of the corpus
REWRITE_VERSION = "followup-rewrite-v1"
REWRITE_SYSTEM = """You turn a request into search queries for a keyword search engine (BM25, no semantic matching) over {language} articles.
Give up to {count} short queries in {language}, with different wordings, the most promising first. Translate what needs translating; keep names as they are.
You cannot see the index."""
REWRITE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["queries"], "properties": {"queries": {"type": "array", "items": {"type": "string"}, "maxItems": REWRITES}}}


def rewrite(corpus: Corpus, question: dict) -> list[str]:
    """The searches a capable caller would type for this question: written by the agent's own
    model, once, and given to both indexes. This is the fair shot for title + summary."""
    system = REWRITE_SYSTEM.format(language=corpus.language, count=REWRITES)
    cache = corpus.paths.agent_runs / "rewrites" / f"{question['id']}-{agentbench._digest(question['query'], system, agentbench.AGENT_MODEL, REWRITE_VERSION)}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    result = agentbench.final(agentbench.claude(f"Request: {question['query']}", model=agentbench.AGENT_MODEL, system=system, schema=REWRITE_SCHEMA, mcp=None, tools=()))
    if result is None:
        raise RuntimeError(f"no rewrite for {question['id']}")  # a missing rewrite is not an empty one
    queries = [query for query in result["structured_output"]["queries"] if query.strip()][:REWRITES]
    snapshot.write_atomic(cache, json.dumps(queries, ensure_ascii=False).encode("utf-8"))
    return queries


def pilot(corpus: Corpus, split: str = "pilot") -> dict:
    """For each question: is its source article in the ten cards, for the question as asked and
    for the rewritten searches (any of them), on each index. No agent, no judge."""
    from concurrent.futures import ThreadPoolExecutor

    questions = [question for question in json.loads(corpus.questions.read_text(encoding="utf-8")) if question["split"] == split]
    with ThreadPoolExecutor(max_workers=agentbench.CONCURRENCY) as workers:
        searches = dict(zip((q["id"] for q in questions), workers.map(lambda question: rewrite(corpus, question), questions)))
    indexes = {variant_id: index.open_arm(corpus.paths, config.VARIANTS[variant_id].columns) for variant_id in ARMS}
    found = lambda variant_id, text, article_id: article_id in [hit.id for hit in retrieval.search(indexes[variant_id], text, config.VARIANTS[variant_id], config.RECALL_DEPTH).hits]
    rows = []
    for question in questions:
        row = {"id": question["id"], "need": question["need"], "searches": searches[question["id"]]}
        for variant_id in ARMS:
            row[variant_id] = {"as_asked": found(variant_id, question["query"], question["source_article"]),
                               "rewritten": any(found(variant_id, text, question["source_article"]) for text in searches[question["id"]])}
        rows.append(row)
    summary = {}
    for need in [*NEEDS, "body"]:
        chosen = [row for row in rows if row["need"] == need or (need == "body" and row["need"] in BODY_NEEDS)]
        summary[need] = {"questions": len(chosen), **{variant_id: {mode: sum(row[variant_id][mode] for row in chosen) for mode in ("as_asked", "rewritten")} for variant_id in ARMS}}
    return {"corpus": corpus.name, "language": corpus.language, "split": split, "depth": config.RECALL_DEPTH, "rewrites": REWRITES, "rewriter": agentbench.AGENT_MODEL, "summary": summary, "questions": rows}


# --- the benchmark ----------------------------------------------------------------------------

PROTOCOL = ROOT / "followup" / "PROTOCOL.md"
RESULT = ROOT / "eval" / "results" / "followup.json"
PLAN = {"crosslang": {"screening": 30, "fact_check": 10}, "news": {"screening": 20}}  # questions per corpus and need
BENCH_SEED = 3
PROMPT_VERSION = "followup-answer-v1"
LABELS = (ARMS[0], ARMS[1], agentbench.NOISE_ARM)
CELLS = ((ARMS[0], ARMS[0]), (ARMS[1], ARMS[1]), (agentbench.NOISE_ARM, ARMS[0]))  # (label, index)
ENGINE_REPETITIONS = 20

AGENT_SYSTEM = f"""You answer a request from a collection of {{language}} news articles, through two tools: `search` (ten result cards) and `disclose` (passages or the full text of one article).
The search engine matches words, not meaning, and the articles are in {{language}}. Write your searches in {{language}}. When a search does not surface what you need, reword it (other terms, a translation, who or what the subject is) before you conclude.
You have at most {agentbench.TOOL_BUDGET} tool calls in total. Use only what the tools return, never outside knowledge. If the collection has nothing that answers the request, say so instead of guessing.
Final answer: in English, at most {agentbench.ANSWER_WORDS} words, the ids of the articles it relies on (none if nothing answered), and whether the collection answered the request."""


@dataclass(frozen=True)
class Win:
    """What counts as a meaningful win. Fixed in followup/PROTOCOL.md before the benchmark ran."""

    corpus: str = "crosslang"
    need: str = "screening"
    control_need: str = "fact_check"
    min_gain_points: float = 20.0
    min_unreachable_share: float = 0.20
    control_need_floor_points: float = -10.0
    engine_p95_ceiling_ms: float = config.DECISION.engine_p95_ceiling_ms


WIN = Win()


def intent(question: dict) -> str:
    """What the judge grades against: the reference fact."""
    return (f"The reader needs this fact, which one article of the collection reports: {question['answer']} A correct answer states it. "
            "An answer that says nothing was found, or that only reports other things, does not address the intent.")


def cell(corpus: Corpus, question: dict, label: str, variant_id: str, index_id: str) -> dict:
    """One agent run, graded, with the code evaluators: did the agent reach the source article."""
    events = agentbench.answer(corpus.paths, question, label, variant_id, index_id, AGENT_SYSTEM.format(language=corpus.language), PROMPT_VERSION)
    run = agentbench.read_run(events)
    run["grade"] = agentbench.judge(corpus.paths, {"id": question["id"], "query": question["query"], "intent": intent(question)}, run)
    source = question["source_article"]
    run["retrieved"] = source in run["searched_ids"]  # among the cards of any of its searches
    run["opened"] = source in run["disclosed_ids"]
    run["cited"] = source in run["sources"]
    for key in ("evidence", "first_search_ids", "searched_ids", "disclosed_ids", "first_search"):
        del run[key]  # publishers' text and ids of no further use; the searches typed are kept
    return run


def summarize(rows: list[dict]) -> dict:
    """Per arm, over the same questions; and each arm against the control, paired."""
    control = LABELS[0]
    score = lambda run: agentbench.GRADES[run["grade"]["answers_request"]]
    arms = {}
    for label in LABELS:
        runs = [row["arms"][label] for row in rows]
        answered = [run for run in runs if run["answered"]]
        arms[label] = {
            "answer_score": agentbench._mean([score(run) for run in runs]),
            "answers": {grade: sum(1 for run in runs if run["grade"]["answers_request"] == grade) for grade in agentbench.GRADES},
            "retrieved": sum(run["retrieved"] for run in runs),
            "cited": sum(run["cited"] for run in runs),
            "said_not_found": sum(1 for run in runs if run["found"] is False),
            "unsupported": sum(1 for run in runs if run["grade"]["supported"] in ("partly", "no")),
            "failed_runs": len(runs) - len(answered),
            "tool_calls": agentbench._mean([run["tool_calls"] for run in runs]),
            "searches": agentbench._mean([run["searches"] for run in runs]),
            "input_tokens": agentbench._mean([run["input_tokens"] for run in answered]),
            "cost_usd": agentbench._mean([run["cost_usd"] for run in answered]),
            "latency_p50_s": statistics.median(run["latency_s"] for run in answered) if answered else None,
        }
    # Reached with full text and answered, never reached without it in either run: what rewording could not do.
    unreachable = [row["id"] for row in rows if not row["arms"][control]["retrieved"] and not row["arms"][agentbench.NOISE_ARM]["retrieved"]
                   and row["arms"][ARMS[1]]["retrieved"] and row["arms"][ARMS[1]]["grade"]["answers_request"] == "yes"]
    reverse = [row["id"] for row in rows if (row["arms"][control]["retrieved"] or row["arms"][agentbench.NOISE_ARM]["retrieved"]) and not row["arms"][ARMS[1]]["retrieved"]]
    return {"questions": len(rows), "arms": arms,
            "delta_answer_score": {label: agentbench._delta(rows, label, control, score) for label in LABELS[1:]},
            "delta_retrieved": {label: agentbench._delta(rows, label, control, lambda run: float(run["retrieved"])) for label in LABELS[1:]},
            "only_with_full_text": unreachable, "only_without_full_text": reverse}


def engine(corpus: Corpus, searches: list[str]) -> dict:
    """Ranking time of each index on the searches the agents typed, in-process, arms alternated."""
    indexes = {variant_id: index.open_arm(corpus.paths, config.VARIANTS[variant_id].columns) for variant_id in ARMS}
    samples: dict[str, list[float]] = {variant_id: [] for variant_id in ARMS}
    for repetition in range(ENGINE_REPETITIONS + 1):
        for text in searches:
            for variant_id in (ARMS if repetition % 2 else ARMS[::-1]):
                started = time.perf_counter_ns()
                retrieval.search(indexes[variant_id], text, config.VARIANTS[variant_id], config.RECALL_DEPTH)
                if repetition:  # the first pass is the warm-up
                    samples[variant_id].append((time.perf_counter_ns() - started) / 1e6)
    rank = lambda values, p: sorted(values)[max(0, -(-len(values) * p // 100) - 1)]
    return {"searches": len(searches), "repetitions": ENGINE_REPETITIONS, **{variant_id: {"p50_ms": round(rank(values, 50), 3), "p95_ms": round(rank(values, 95), 3)} for variant_id, values in samples.items()}}


def verdict(strata: dict, engines: dict, win: Win = WIN) -> dict:
    """Applies the criteria of the protocol. A missing measurement fails its check."""
    primary, control_need = strata.get(f"{win.corpus}/{win.need}"), strata.get(f"{win.corpus}/{win.control_need}")
    checks = []
    def check(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})
    if primary is None:
        return {"holds": False, "checks": [{"name": "run", "passed": False, "detail": "the primary stratum was not run"}]}
    gain, noise = primary["delta_answer_score"][ARMS[1]], primary["delta_answer_score"][agentbench.NOISE_ARM]
    low, high = gain["interval_points"]
    check("size", gain["points"] >= win.min_gain_points and low > 0, f"{gain['points']:+.1f} pt, 95% interval [{low:+.1f}, {high:+.1f}]; needs at least {win.min_gain_points:+.0f} pt and an interval above zero")
    check("beyond chance", low > abs(noise["points"]), f"lower bound {low:+.1f} pt against {abs(noise['points']):.1f} pt between the two control runs")
    share = len(primary["only_with_full_text"]) / primary["questions"]
    check("unreachable otherwise", share >= win.min_unreachable_share, f"{len(primary['only_with_full_text'])} of {primary['questions']} questions ({100 * share:.0f}%); needs {100 * win.min_unreachable_share:.0f}%")
    if control_need is None:
        check("no harm on the control need", False, "not run")
    else:
        harm = control_need["delta_answer_score"][ARMS[1]]["points"]
        check("no harm on the control need", harm >= win.control_need_floor_points, f"{harm:+.1f} pt on {win.control_need} ({control_need['questions']} questions); floor {win.control_need_floor_points:+.0f} pt")
    p95 = engines.get(win.corpus, {}).get(ARMS[1], {}).get("p95_ms")
    check("affordable at query time", p95 is not None and p95 <= win.engine_p95_ceiling_ms, f"ranking p95 {p95} ms on full text; ceiling {win.engine_p95_ceiling_ms:.0f} ms")
    return {"holds": all(item["passed"] for item in checks), "checks": checks}


def prepare(corpus: Corpus, wanted: dict[str, int]) -> list[dict]:
    """The benchmark questions of a corpus, drafted once, from articles no pilot question used."""
    existing = json.loads(corpus.questions.read_text(encoding="utf-8")) if corpus.questions.exists() else []
    bench = [question for question in existing if question["split"] == "bench"]
    if not bench:
        bench, info = draft(corpus, "bench", wanted, BENCH_SEED, exclude={question["source_article"] for question in existing})
        save_questions(corpus, bench, info.pop("evidence"))
        snapshot.write_atomic(corpus.results / "drafting-bench.json", (json.dumps(info, indent=1) + "\n").encode("utf-8"))
    short = {need: count for need, count in wanted.items() if sum(1 for question in bench if question["need"] == need) < count}
    if short:
        raise RuntimeError(f"{corpus.name}: not enough questions passed the checks for {short}")  # a smaller benchmark is not run silently
    return bench


def bench(only: int | None = None) -> dict:
    """Runs every cell not already cached and writes eval/results/followup.json.
    `only` keeps the first N questions of each need: a smoke test, marked partial."""
    import hashlib
    from concurrent.futures import ThreadPoolExecutor

    protocol_sha = hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()[:16]
    strata, engines, queries, corpora = {}, {}, [], {}
    for name, wanted in PLAN.items():
        corpus = CORPORA[name]
        questions = prepare(corpus, wanted)
        if only is not None:
            questions = [question for need in wanted for question in [q for q in questions if q["need"] == need][:only]]
        index_ids = {variant_id: index.ensure(corpus.paths, config.VARIANTS[variant_id].columns) for variant_id in ARMS}
        jobs = [(question, *CELLS[(step + shift) % len(CELLS)]) for step, question in enumerate(questions) for shift in range(len(CELLS))]  # no arm always first
        with ThreadPoolExecutor(max_workers=agentbench.CONCURRENCY) as workers:
            runs = list(workers.map(lambda job: cell(corpus, job[0], job[1], job[2], index_ids[job[2]]), jobs))
        by_question: dict[str, dict] = {question["id"]: {} for question in questions}
        for (question, label, _), run in zip(jobs, runs):
            by_question[question["id"]][label] = run
        rows = [{"id": q["id"], "corpus": name, "need": q["need"], "query": q["query"], "answer": q["answer"], "anchor": q["anchor"], "source_article": q["source_article"], "arms": by_question[q["id"]]} for q in questions]
        for need in wanted:
            strata[f"{name}/{need}"] = summarize([row for row in rows if row["need"] == need])
        engines[name] = engine(corpus, sorted({text for row in rows for run in row["arms"].values() for text in run["search_queries"]}))
        queries += rows
        corpora[name] = {"language": corpus.language, "index_ids": index_ids, "snapshot_id": snapshot.content_id(corpus.paths.articles.read_bytes())}
    result = {
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "partial": only, "protocol_sha256": protocol_sha,
        "protocol": {"agent_model": agentbench.AGENT_MODEL, "judge_model": agentbench.JUDGE_MODEL, "writer_model": WRITER_MODEL, "effort": agentbench.EFFORT, "agent_prompt": PROMPT_VERSION,
                     "judge_prompt": agentbench.JUDGE_PROMPT_VERSION, "writer_prompt": WRITER_VERSION, "tool_budget": agentbench.TOOL_BUDGET, "answer_words": agentbench.ANSWER_WORDS,
                     "labels": list(LABELS), "plan": PLAN, "win": WIN.__dict__,
                     "harness": agentbench.subprocess.run([agentbench.shutil.which("claude") or "claude", "--version"], capture_output=True, text=True, check=False).stdout.strip()},
        "corpora": corpora, "strata": strata, "engine": engines, "verdict": verdict(strata, engines),
        "cost_usd": {"agent": round(sum(run["cost_usd"] or 0 for row in queries for run in row["arms"].values()), 2),
                     "judge": round(sum(run["grade"].get("cost_usd") or 0 for row in queries for run in row["arms"].values()), 2)},
        "queries": queries,
    }
    target = RESULT if only is None else RESULT.with_name("followup-smoke.json")
    snapshot.write_atomic(target, (json.dumps(result, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    return result


# --- report: followup/README.md, generated ------------------------------------------------------

REPORT = ROOT / "followup" / "README.md"
EXAMPLES = 4


def _table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |" for row in rows])


def _read(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _points(delta: dict) -> str:
    return f"{delta['points']:+.1f} pt [{delta['interval_points'][0]:+.1f}, {delta['interval_points'][1]:+.1f}]"


def loose(rows: list[dict]) -> tuple[int, int]:
    """Questions answered correctly with full text and in neither control run, and the reverse.
    Looser than the protocol's criterion, which also requires that the control never saw the article."""
    grade = lambda row, label: row["arms"][label]["grade"]["answers_request"]
    gained = sum(1 for row in rows if grade(row, ARMS[1]) == "yes" and grade(row, ARMS[0]) != "yes" and grade(row, agentbench.NOISE_ARM) != "yes")
    lost = sum(1 for row in rows if grade(row, ARMS[1]) != "yes" and grade(row, ARMS[0]) == "yes" and grade(row, agentbench.NOISE_ARM) == "yes")
    return gained, lost


def report_markdown() -> str:
    result = _read(RESULT)
    assert result is not None, "no follow-up run recorded: uv run newsearch followup bench"
    protocol, win, decided = result["protocol"], result["protocol"]["win"], result["verdict"]
    control, full, again = LABELS
    primary_key = f"{win['corpus']}/{win['need']}"
    parts = [
        "# Follow-up: where a full-text index pays for itself\n\n<!-- generated by `uv run newsearch followup report` from eval/results/followup.json and followup/*/eval/results/; do not edit by hand -->\n\n"
        "Separate from the original benchmark: other articles, other questions, its own result files. What was asked, how the case was chosen and what counts as a win were written "
        f"before the run, in [`PROTOCOL.md`](PROTOCOL.md) (hash `{result['protocol_sha256']}`, recorded with the results).",
        f"## Verdict\n\n**The case {'holds' if decided['holds'] else 'does not hold'}** for entity screening on the cross-language corpus, by the criteria fixed before the run.\n\n"
        + _table(["Criterion", "Result", "Measured"], [[item["name"], "pass" if item["passed"] else "**fail**", item["detail"]] for item in decided["checks"]]),
    ]

    names = {"crosslang/screening": "Screening, questions in English over French articles", "crosslang/fact_check": "Fact check, questions in English over French articles (story known)",
             "news/screening": "Screening, same language (English over English)"}
    rows, effort = [], []
    for key, stratum in result["strata"].items():
        arms, n = stratum["arms"], stratum["questions"]
        gained, lost = loose([row for row in result["queries"] if f"{row['corpus']}/{row['need']}" == key])
        three = lambda value: " / ".join(str(value(arms[label])) for label in LABELS)
        rows.append([names.get(key, key), n, three(lambda arm: f"{100 * arm['answer_score']:.1f}"), _points(stratum["delta_answer_score"][full]), f"{stratum['delta_answer_score'][again]['points']:+.1f} pt",
                     three(lambda arm: arm["answers"]["yes"]), three(lambda arm: arm["said_not_found"]), three(lambda arm: arm["retrieved"]),
                     f"{len(stratum['only_with_full_text'])} / {len(stratum['only_without_full_text'])}", f"{gained} / {lost}"])
        effort.append([names.get(key, key), three(lambda arm: f"{arm['tool_calls']:.2f}"), three(lambda arm: f"{arm['searches']:.2f}"), three(lambda arm: f"{arm['input_tokens']:,.0f}"),
                       three(lambda arm: f"${arm['cost_usd']:.3f}"), three(lambda arm: f"{arm['latency_p50_s']:.1f} s"), three(lambda arm: arm["unsupported"]), three(lambda arm: arm["failed_runs"])])
    order = f"`{control}` / `{full}` / `{control}` run again"
    parts.append(
        "## What the caller could and could not answer\n\n"
        f"Same agent (`{protocol['agent_model']}`, {protocol['tool_budget']} tool calls, told to search in the articles' language and to reword), same articles, same questions, same `disclose` once an article is found. "
        f"Graded by `{protocol['judge_model']}` against a reference answer, without knowing the index. Three values per cell: {order}.\n\n"
        + _table(["Questions", "n", "Answer score, 0 to 100", "Δ full text vs control, 95% interval", "Δ between the two control runs", "Answered correctly", "Said nothing was found",
                  "Source article among the cards of a search", "Reached and answered only with / only without full text (protocol's criterion)", "Correct only with / only without full text, both control runs"], rows)
        + "\n\nA search always returns ten cards, so an article can be among them without the agent being able to tell: the card of an article that only mentions a name in its body does not show that name. "
        "\"Among the cards\" therefore overstates what title + summary gives the agent, and the protocol's criterion, which relies on it, is conservative. "
        "The same holds with full text, where it costs answers: "
        + "; ".join(f"{ {'crosslang/screening': 'screening across languages', 'news/screening': 'screening within one language'}.get(key, key)}, the source article was among the cards in {stratum['arms'][full]['retrieved']} of {stratum['questions']} runs and the answer was correct in {stratum['arms'][full]['answers']['yes']}"
                    for key, stratum in result["strata"].items() if key.endswith("screening"))
        + ". Showing on the card the passage that matched would close part of that gap; it was not tested.\n\n"
        "What it took the agent:\n\n"
        + _table(["Questions", "Tool calls", "Searches", "Tokens in", "Cost per answer", "Latency p50", "Answers with an unsupported claim", "Failed runs"], effort))

    primary_rows = {row["id"]: row for row in result["queries"]}
    chosen = result["strata"][primary_key]["only_with_full_text"][:EXAMPLES]
    if chosen:
        blocks = []
        for question_id in chosen:
            row = primary_rows[question_id]
            typed = lambda label: "; ".join(f"`{text}`" for text in row["arms"][label]["search_queries"]) or "none"
            blocks.append(f"- **{row['query']}**\n  - Reference: {row['answer']}\n  - On title + summary the agent searched {typed(control)} and concluded: *{row['arms'][control]['answer']}*\n"
                          f"  - On full text it searched {typed(full)} and was graded correct.")
        parts.append(f"## Examples: found only with full text\n\nThe first {len(chosen)} of the {len(result['strata'][primary_key]['only_with_full_text'])} questions the agent reached and answered only with full text.\n\n" + "\n".join(blocks))

    pilot_rows = []
    for name, corpus in CORPORA.items():
        first, screening = _read(corpus.results / "pilot.json"), _read(corpus.results / "pilot-screening.json")
        for label, source, need in (("fact check", first, "fact_check"), ("gist", first, "gist"), ("screening", screening, "screening")):
            if source and source["summary"][need]["questions"]:
                cell_ = source["summary"][need]
                pilot_rows.append([f"`{name}` ({corpus.language})", label, cell_["questions"], f"{cell_[control]['as_asked']} / {cell_[full]['as_asked']}", f"{cell_[control]['rewritten']} / {cell_[full]['rewritten']}"])
    parts.append("## How the case was chosen\n\nRetrieval pilot, no agent and no judge: is the source article in the ten cards? Each index gets the question as asked, then the same reworded searches "
                 f"(up to {REWRITES}, in the corpus language, written by the agent's model without seeing the index). `{control}` / `{full}`.\n\n"
                 + _table(["Corpus", "Need", "n", "Found, question as asked", f"Found, any of the reworded searches"], pilot_rows)
                 + "\n\nKnowing the story (fact check, gist) was enough for title + summary in every corpus. Tracking a name that only a body mentions was not, in every corpus, "
                 "including the one where question and article are in the same language. The need creates the gap, not the language.")

    built = _read(CORPORA[win["corpus"]].results / "build.json")
    timing = result["engine"][win["corpus"]]
    if built and "crawl" in built:
        crawl, prune, small, large = built["crawl"], built["prune"], built["indexes"][control], built["indexes"][full]
        articles = prune["articles"]
        parts.append(
            f"## What full text costs, on the same {articles} articles\n\n"
            + _table(["", f"`{control}`", f"`{full}`"], [
                ["Crawl", "none", f"{crawl['requested_this_run']} requests, {crawl['wall_s']:.0f} s wall (politeness-bound), {crawl['cpu_s']:.1f} s CPU, {crawl['bytes_ok'] / 1e6:.0f} MB of HTML"],
                ["Extraction", "none", f"{prune['cpu_s']:.1f} s CPU"],
                ["Articles the index can add anything to", "—", f"{prune['with_body']} of {articles} ({100 * prune['with_body'] / articles:.0f}%); the rest: " + ", ".join(f"{count} {status}" for status, count in crawl["statuses"].items() if status != "ok")],
                ["Index build", f"{small['build_ms']:.0f} ms", f"{large['build_ms']:.0f} ms"],
                ["Index size", f"{small['size_bytes'] / 1e6:.2f} MB", f"{large['size_bytes'] / 1e6:.2f} MB ({large['size_bytes'] / small['size_bytes']:.1f}x)"],
                [f"Ranking p50 / p95 on the {timing['searches']} searches the agents typed", f"{timing[control]['p50_ms']:.2f} / {timing[control]['p95_ms']:.2f} ms", f"{timing[full]['p50_ms']:.2f} / {timing[full]['p95_ms']:.2f} ms"]])
            + "\n\nQuestions were drawn only from articles that have a body. For a name mentioned in an article whose publisher refuses the crawler, full text changes nothing: "
            "the gain above applies to the share of articles in the third row.")

    parts.append("## Limits\n\n"
                 "- The question writer read the body, so a tracked name is spelled as the body spells it. A real watchlist has other spellings and transliterations, which a word-matching index misses.\n"
                 "- Questions, reference answers and grades are written by models; one run per cell; one agent, one prompt; a few hundred articles per corpus.\n"
                 "- A screening question carries what an analyst knows about who they track, not the story. Whatever of that is in a title helps title + summary.\n"
                 "- The corpus was chosen after a retrieval pilot on other questions from the same corpora; the benchmark questions come from articles the pilot did not use.\n"
                 f"- This run cost ${result['cost_usd']['agent']:.2f} for the agent and ${result['cost_usd']['judge']:.2f} for the judge. Harness: {protocol['harness']}.")
    parts.append("## Reproduce\n\n```sh\nuv run newsearch followup build     # NETWORK the first time: feeds, polite crawl, the two indexes, for each follow-up corpus\n"
                 "uv run newsearch followup pilot     # PAID MODEL (small): the retrieval pilot\nuv run newsearch followup bench     # PAID MODEL: the benchmark -> eval/results/followup.json\n"
                 "uv run newsearch followup report    # this file\n```\n\nSnapshots, questions and reference answers are committed under `followup/<corpus>/`; article text, transcripts and the passages the writer copied are not. "
                 "Finished agent runs are cached, so a second `bench` costs nothing.")
    return "\n\n".join(parts) + "\n"


def report(check_only: bool = False) -> int:
    text = report_markdown()
    current = REPORT.exists() and REPORT.read_text(encoding="utf-8") == text
    if check_only:
        print("followup/README.md is up to date" if current else "followup/README.md is stale: run `uv run newsearch followup report`")
        return 0 if current else 1
    REPORT.write_text(text, encoding="utf-8")
    print("followup/README.md regenerated")
    return 0
