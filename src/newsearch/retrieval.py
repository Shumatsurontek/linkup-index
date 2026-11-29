"""The single ranking implementation. The API, the relevance benchmark and the performance
benchmark all call `search`; nothing else builds a MATCH expression or orders results."""

import re
import time
from dataclasses import dataclass

from newsearch.config import MAX_LIMIT, MAX_OFFSET, MAX_QUERY_CHARS, MAX_QUERY_TOKENS, Variant
from newsearch.index import Index

# Letters and digits only. Whatever the user types (quotes, apostrophes, FTS5 operators,
# column filters) is reduced to bare words before it reaches the index.
_TOKEN = re.compile(r"[^\W_]+")

# Control characters cannot appear in feed text after normalization, so they are safe markers
# for highlight(): the API returns offsets, never markup.
_MARK_OPEN, _MARK_CLOSE = "\x02", "\x03"

# bm25() returns a negative number and the best match is the most negative, hence ASC.
# `id` breaks ties so the order is total and identical for every variant.
_SQL = """
SELECT id, title, summary, source, published_at, url,
       bm25(articles, ?, ?) AS score,
       highlight(articles, 0, char(2), char(3)),
       highlight(articles, 1, char(2), char(3))
FROM articles
WHERE articles MATCH ?
ORDER BY score ASC, id ASC
LIMIT ? OFFSET ?
"""


class InvalidQuery(ValueError):
    """The request violates a named bound. Surfaces as a 422."""


@dataclass(frozen=True)
class Hit:
    id: str
    rank: int
    title: str
    source: str
    published_at: str | None
    url: str
    summary: str
    score: float
    # [start, end) offsets in Unicode code points of the terms that matched the query.
    title_matches: list[tuple[int, int]]
    summary_matches: list[tuple[int, int]]


@dataclass(frozen=True)
class SearchResult:
    query: str
    variant: Variant
    corpus_version: str
    retrieval_ms: float
    limit: int
    offset: int
    hits: list[Hit]


def tokenize(query: str) -> list[str]:
    """Distinct lower-cased words in first-seen order."""
    return list(dict.fromkeys(token.lower() for token in _TOKEN.findall(query)))


def match_expression(tokens: list[str]) -> str:
    """OR of quoted terms: BM25 ranks articles matching more, and rarer, terms first.
    AND would return nothing for most natural-language queries on short documents."""
    return " OR ".join(f'"{token}"' for token in tokens)


def _offsets(marked: str) -> tuple[str, list[tuple[int, int]]]:
    plain: list[str] = []
    spans: list[tuple[int, int]] = []
    position = 0
    for index, chunk in enumerate(re.split(f"[{_MARK_OPEN}{_MARK_CLOSE}]", marked)):
        if index % 2 == 1:
            spans.append((position, position + len(chunk)))
        plain.append(chunk)
        position += len(chunk)
    return "".join(plain), spans


def search(index: Index, query: str, variant: Variant, limit: int, offset: int = 0) -> SearchResult:
    if len(query) > MAX_QUERY_CHARS:
        raise InvalidQuery(f"query longer than {MAX_QUERY_CHARS} characters")
    if not 1 <= limit <= MAX_LIMIT:
        raise InvalidQuery(f"limit must be between 1 and {MAX_LIMIT}")
    if not 0 <= offset <= MAX_OFFSET:
        raise InvalidQuery(f"offset must be between 0 and {MAX_OFFSET}")

    started = time.perf_counter_ns()
    tokens = tokenize(query)
    if len(tokens) > MAX_QUERY_TOKENS:
        raise InvalidQuery(f"query has more than {MAX_QUERY_TOKENS} distinct words")

    rows = []
    if tokens:  # punctuation-only input has no searchable word: empty result, not an error
        rows = index.conn.execute(
            _SQL, (variant.title_weight, variant.summary_weight, match_expression(tokens), limit, offset)
        ).fetchall()

    hits = []
    for position, (id_, _, _, source, published_at, url, score, title_marked, summary_marked) in enumerate(rows):
        title, title_matches = _offsets(title_marked)
        summary, summary_matches = _offsets(summary_marked)
        hits.append(
            Hit(id_, offset + position + 1, title, source, published_at, url, summary, score, title_matches, summary_matches)
        )
    retrieval_ms = (time.perf_counter_ns() - started) / 1e6
    return SearchResult(query, variant, index.snapshot_id, retrieval_ms, limit, offset, hits)
