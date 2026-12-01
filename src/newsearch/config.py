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

    # Local caches, gitignored: publishers' full text is never redistributed.
    @property
    def pages(self) -> Path: return self.root / "data" / "pages"
    @property
    def bodies(self) -> Path: return self.root / "data" / "bodies"
    @property
    def index(self) -> Path: return self.root / "data" / "index"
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

# Depth judged by the relevance benchmark: every article in the top 5 of an arm gets a label.
EVAL_DEPTH = 5
# What an agent is shown: ten cards at disclosure level 0. Recall is measured at this depth,
# against the articles judged relevant; unjudged results in ranks 6 to 10 count for nothing.
RECALL_DEPTH = 10

# Level 2 of progressive disclosure: how much of an article's body one request may return.
PASSAGE_BUDGET_TOKENS = 300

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
