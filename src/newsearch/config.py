"""Paths, named limits, the arms of the indexing experiment and the rule that decides it.

Everything a reviewer needs to know about *what is being compared, and how it is decided*,
lives here and is fixed before a benchmark runs.
"""

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    """Every file the pipeline reads or writes, relative to one root. Tests pass a temp root."""

    root: Path

    # Committed: the frozen corpus and what the indexing stages derived from it.
    @property
    def articles(self) -> Path: return self.root / "data" / "snapshot" / "articles.jsonl"
    @property
    def manifest(self) -> Path: return self.root / "data" / "snapshot" / "manifest.json"
    @property
    def crawl(self) -> Path: return self.root / "data" / "snapshot" / "crawl.jsonl"
    @property
    def keywords(self) -> Path: return self.root / "data" / "snapshot" / "keywords.jsonl"
    # One line per article, for a corpus harvested from an archive: its language, where the page
    # came from, the fingerprint of its text. Absent from a corpus built from feeds.
    @property
    def article_meta(self) -> Path: return self.root / "data" / "snapshot" / "meta.jsonl"
    @property
    def harvest_state(self) -> Path: return self.root / "data" / "snapshot" / "harvest.json"
    # One line per host: what its robots.txt answered, and the articles it holds back.
    @property
    def robots(self) -> Path: return self.root / "data" / "snapshot" / "robots.jsonl"

    # The topic map: one line per article (cluster, position), and how the clusters were made.
    @property
    def map_points(self) -> Path: return self.root / "data" / "snapshot" / "map.jsonl"
    @property
    def map_meta(self) -> Path: return self.root / "data" / "snapshot" / "map.json"

    # Local caches, gitignored: publishers' full text is never redistributed.
    @property
    def pages(self) -> Path: return self.root / "data" / "pages"
    @property
    def bodies(self) -> Path: return self.root / "data" / "bodies"
    @property
    def index(self) -> Path: return self.root / "data" / "index"
    # A corpus that refreshes itself (`engine/live.py`): which index files to serve now, the
    # validators of each feed, and one line per refresh. Absent from a frozen corpus.
    @property
    def current(self) -> Path: return self.root / "data" / "index" / "current.json"
    @property
    def feed_state(self) -> Path: return self.root / "data" / "snapshot" / "feeds-state.json"
    @property
    def runs(self) -> Path: return self.root / "data" / "runs.jsonl"
    # One vector per article and per source, and what is derived from them on this machine.
    @property
    def embeddings(self) -> Path: return self.root / "data" / "embeddings"
    # Transcripts of the agent benchmark: they quote the articles the agent opened.
    @property
    def agent_runs(self) -> Path: return self.root / "data" / "agent"

    @property
    def queries(self) -> Path: return self.root / "eval" / "queries.json"
    @property
    def judgments(self) -> Path: return self.root / "eval" / "judgments.jsonl"
    @property
    def quality(self) -> Path: return self.root / "eval" / "results" / "quality.json"
    @property
    def perf(self) -> Path: return self.root / "eval" / "results" / "perf.json"
    @property
    def perf_raw(self) -> Path: return self.root / "eval" / "results" / "perf-raw.json"
    @property
    def reindex(self) -> Path: return self.root / "eval" / "results" / "reindex.json"
    @property
    def previous_run(self) -> Path: return self.root / "eval" / "results" / "run-previous.json"
    @property
    def agent(self) -> Path: return self.root / "eval" / "results" / "agent.json"
    @property
    def map_quality(self) -> Path: return self.root / "eval" / "results" / "map-quality.json"
    @property
    def scale_quality(self) -> Path: return self.root / "eval" / "results" / "scale.json"
    @property
    def readme(self) -> Path: return self.root / "README.md"
    @property
    def results_doc(self) -> Path: return self.root / "docs" / "results.md"


# The corpus every command works on. NEWSEARCH_ROOT points them at another corpus with the same
# layout: a follow-up benchmark has its own snapshot, indexes and results, apart from this one.
PATHS = Paths(Path(os.environ.get("NEWSEARCH_ROOT") or ROOT).resolve())

# Shared by every arm. Changing it is a different experiment (and different indexes).
# porter: queries are natural language, so "tariffs" must reach "tariff".
TOKENIZER = "porter unicode61 remove_diacritics 2"

# Request bounds. A violation is a 422, never a silent truncation.
# Sized for the long query: a pasted paragraph or an agent's full prompt.
MAX_QUERY_CHARS = 2000
MAX_QUERY_TOKENS = 256
DEFAULT_LIMIT = 5
# From this many words on, a query is treated as a written request (an agent's prompt, a pasted
# paragraph) and reduced to what it is about before ranking. Shorter queries are used as typed.
REQUEST_MIN_WORDS = 20
MAX_LIMIT = 20
MAX_OFFSET = 100
# Search as you type (`live`): the word still being typed is also matched as the beginning of a
# word, from this many characters on. One letter matches a large share of the corpus and says
# nothing; two keeps the prefix scan small on the largest index.
LIVE_PREFIX_MIN_CHARS = 2

# Depth judged by the relevance benchmark: every article in the top 5 of an arm gets a label.
EVAL_DEPTH = 5
# What an agent is shown: ten cards at disclosure level 0. Recall is measured at this depth,
# against the articles judged relevant; unjudged results in ranks 6 to 10 count for nothing.
RECALL_DEPTH = 10

# Level 2 of progressive disclosure: how much of an article's body one request may return.
PASSAGE_BUDGET_TOKENS = 300

# A server of a corpus that refreshes itself looks, at most this often, for index files newer
# than those it serves. Between two looks it answers from what it has: a request never waits.
RELOAD_CHECK_S = 5.0

# The query inspector (`retrieval.explain`): how many results and how many terms it takes apart.
# It runs a few statements per term on top of the search itself; beyond these it says what it
# left unexplained instead of costing more.
EXPLAIN_MAX_HITS = 10
EXPLAIN_MAX_TERMS = 16

# Publishers listed one by one in the corpus statistics, those with the most articles first.
# A harvested corpus has thousands: the rest are counted.
STATS_MAX_PUBLISHERS = 50

# Points a surface draws on the topic map. A corpus with more is drawn from a sample taken at
# regular steps, and the response says how many there are in all.
MAP_MAX_POINTS = 5_000
# One topic opened: the points drawn, and the publishers listed in "who covers what".
MAP_TOPIC_MAX_POINTS = 2_000
MAP_COVERAGE_PUBLISHERS = 20

# The index graph around one article: the article, its terms and its neighbours, all counted.
# A picture with more nodes is not read; what does not fit is reported as a count.
GRAPH_MAX_NODES = 50

INDEXABLE_COLUMNS = ("title", "summary", "body", "keywords")


@dataclass(frozen=True)
class Variant:
    """One arm: which text is indexed, and the BM25 weight of each indexed column.
    Arms share the snapshot, tokenizer, query construction and tie-breaker."""

    id: str
    label: str
    columns: tuple[str, ...]
    weights: tuple[float, ...]
    role: str  # "control" | "prose" | "llm": what the arm adds, used to colour it consistently


VARIANTS = {
    v.id: v
    for v in (
        Variant("summary_only", "Title + feed summary", ("title", "summary"), (1.0, 1.0), "control"),
        # The body is long: at weight 1 it buries the articles that have none (publishers who refuse
        # the crawler). 0.5 was picked on the development queries only, among a small grid whose
        # points all sit within one document of each other; it halves that bias.
        # Re-tested with other tokenizers, a wider grid and LLM keywords next to the prose: nothing
        # beat it on both dev and held-out (docs/tuning.md).
        Variant("plus_prose", "+ crawled article prose", ("title", "summary", "body"), (1.0, 1.0, 0.5), "prose"),
        Variant("plus_keywords", "+ keywords written by a small LLM", ("title", "summary", "keywords"), (1.0, 1.0, 1.0), "llm"),
    )
}

# Control first, then the candidates. Benchmarks, the Compare view and the verdict read this.
# The only tuned number is the body weight above, tuned on the development split.
EXPERIMENT = ("summary_only", "plus_prose", "plus_keywords")

for _variant in VARIANTS.values():
    assert len(_variant.columns) == len(_variant.weights), _variant.id
    assert _variant.columns[:2] == ("title", "summary") and set(_variant.columns) <= set(INDEXABLE_COLUMNS), _variant.id
assert all(v in VARIANTS for v in EXPERIMENT), "EXPERIMENT must reference registered variants"


@dataclass(frozen=True)
class DecisionRule:
    """Written before the run. A candidate replaces the control only if every check passes;
    an underpowered benchmark therefore keeps the control."""

    # The caller is an agent harness reading ten cards, so the primary metric is recall at 10:
    # is what it needs somewhere in what it is shown? Hit@3 stays reported, for a human reader.
    metric: str = "Recall@10"
    confidence: float = 0.95  # paired bootstrap interval on the difference with the control
    bootstrap_draws: int = 2000
    bootstrap_seed: int = 20261201
    engine_p95_ceiling_ms: float = 10.0  # a candidate slower than this at p95 is not shipped

    def describe(self) -> list[str]:
        return [
            f"the {self.confidence:.0%} interval of its {self.metric} gain over the control, on all in-corpus queries, is entirely above zero",
            f"its {self.metric} on the held-out queries is not below the control's",
            f"its engine p95 stays under {self.engine_p95_ceiling_ms:g} ms",
            "if several arms pass, the one that is cheapest to index wins; if none passes, the control stays",
        ]


DECISION = DecisionRule()


@dataclass(frozen=True)
class MapRule:
    """Which vectors the topic map is built on. Written before any vector was compared.

    The control uses no model. A model replaces it only if it groups the articles that answer
    the same benchmark query better, by more than chance: a map that needs a model has to earn it."""

    control: str = "lexical"
    # Can ship: served by Ollama, through the same stage and the same cache as the control.
    candidates: tuple[str, ...] = ("ollama:bge-m3",)
    # Measured and reported, but cannot ship from this run: the model has no Ollama build, so it
    # would put PyTorch and remote code in the indexing path. A win here opens that decision.
    reference: tuple[str, ...] = ("external:clipstral",)
    neighbours: int = 10  # an article's nearest articles, by cosine
    min_relevant: int = 2  # a query with one relevant article says nothing about grouping

    def describe(self) -> list[str]:
        return [
            f"for each benchmark query with at least {self.min_relevant} articles judged relevant, and each of those articles: the share of its {self.neighbours} nearest articles "
            f"that are relevant to the same query, out of the most it could have (the smaller of {self.neighbours} and the other relevant articles)",
            f"a candidate replaces the control only if the {DECISION.confidence:.0%} interval of its gain over the control, paired by query, is entirely above zero",
            "if several candidates pass, the one with the largest mean gain wins, the first listed on a tie; if none passes, the control stays",
            "a reference source is scored the same way and reported, and is never the verdict",
        ]


MAP_RULE = MapRule()
# What `newsearch map` builds on: the verdict of `newsearch map-bench` (eval/results/map-quality.json).
# A test fails if the two disagree.
MAP_SOURCE = "lexical"


@dataclass(frozen=True)
class ScaleRule:
    """The benchmark on a corpus a hundred times larger (`benchmarks/scalebench.py`). Written
    before any question was drafted. It sits next to DECISION and never replaces it: the
    verdict of the README is about the judged benchmark."""

    arms: tuple[str, str] = ("summary_only", "plus_prose")  # control, candidate; no LLM keywords at this size
    questions: int = 6_000  # a hundred times the judged benchmark's sixty queries
    pilot_questions: int = 100  # written first, to measure what a question costs
    cross_language_questions: int = 1_000  # articles not in English that also get their question in English
    budget_usd: float = 60.0  # the writer's whole spend; a run that would pass it does not start
    seed: int = 20261203
    # A search box answers while the reader types: past a tenth of a second it lags behind the
    # keys. DECISION's 10 ms is the bar of the frozen 795-article benchmark, not of this corpus.
    p95_ceiling_ms: float = 100.0

    def describe(self) -> list[str]:
        return [
            "a question is written from one article by a model and kept only if the passage it cites is in the article, word for word",
            f"Hit@10: the article is among the ten results for its question; questions in the article's own language decide, per index, with the {DECISION.confidence:.0%} interval of the gain paired by question",
            f"`{self.arms[1]}` replaces `{self.arms[0]}` at this scale only if that interval is entirely above zero and its ranking p95 is at most {self.p95_ceiling_ms:g} ms",
            f"an index whose p95 is above {self.p95_ceiling_ms:g} ms is too slow to answer at every keystroke, whatever it finds",
        ]


SCALE_RULE = ScaleRule()
