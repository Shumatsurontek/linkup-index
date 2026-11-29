"""Paths, named limits and the ranking experiment definition.

Everything a reviewer needs to know about *what is being compared* lives here.
"""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARTICLES_PATH = ROOT / "data" / "snapshot" / "articles.jsonl"
MANIFEST_PATH = ROOT / "data" / "snapshot" / "manifest.json"
INDEX_DIR = ROOT / "data" / "index"
QUERIES_PATH = ROOT / "eval" / "queries.json"
JUDGMENTS_PATH = ROOT / "eval" / "judgments.jsonl"
QUALITY_PATH = ROOT / "eval" / "results" / "quality.json"
PERF_PATH = ROOT / "eval" / "results" / "perf.json"
PERF_RAW_PATH = ROOT / "eval" / "results" / "perf-raw.json"
README_PATH = ROOT / "README.md"

# Shared by every variant. Changing it is a different experiment (and a different index).
# porter: queries are natural language, so "tariffs" must reach "tariff".
TOKENIZER = "porter unicode61 remove_diacritics 2"

# Request bounds. A violation is a 422, never a silent truncation.
MAX_QUERY_CHARS = 200
MAX_QUERY_TOKENS = 32
DEFAULT_LIMIT = 5
MAX_LIMIT = 20
MAX_OFFSET = 100

# Depth judged and compared by the relevance benchmark.
EVAL_DEPTH = 5


@dataclass(frozen=True)
class Variant:
    """A ranking configuration. Variants may differ only by these weights:
    snapshot, tokenizer, query construction and tie-breaker are shared."""

    id: str
    label: str
    title_weight: float
    summary_weight: float


VARIANTS = {
    v.id: v
    for v in (
        Variant("baseline", "BM25, title = summary (1, 1)", 1.0, 1.0),
        Variant("title_boost", "BM25, title weighted 3x (3, 1)", 3.0, 1.0),
    )
}

# (control, candidate). The benchmarks and the Compare view read this pair;
# a new experiment registers its variant above and changes this line.
EXPERIMENT = ("baseline", "title_boost")

assert all(v in VARIANTS for v in EXPERIMENT), "EXPERIMENT must reference registered variants"
