"""Stage 6: the single ranking implementation. The API, the relevance benchmark and the
performance benchmark all call `search`; nothing else builds a MATCH expression or orders results."""

import re
import time
from dataclasses import dataclass
from functools import lru_cache

from newsearch.config import EXPLAIN_MAX_HITS, EXPLAIN_MAX_TERMS, LIVE_PREFIX_MIN_CHARS, MAX_LIMIT, MAX_OFFSET, MAX_QUERY_CHARS, MAX_QUERY_TOKENS, REQUEST_MIN_WORDS, Variant
from newsearch.engine.index import KEYWORD_SEPARATOR, Index

# Letters and digits only. Whatever the user types (quotes, apostrophes, FTS5 operators,
# column filters) is reduced to bare words before it reaches the index.
_TOKEN = re.compile(r"[^\W_]+")

# Control characters cannot appear in normalized text, so they are safe markers for
# highlight(): the API returns offsets, never markup.
_MARK_OPEN, _MARK_CLOSE = "\x02", "\x03"
_MARKS = re.compile(f"[{_MARK_OPEN}{_MARK_CLOSE}]")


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
    # What the LLM wrote for this article, and whether each keyword matched the query.
    # `matched` is always False in an arm that does not index keywords.
    keywords: list[dict]


@dataclass(frozen=True)
class SearchResult:
    query: str
    variant: Variant
    corpus_version: str
    index_id: str
    retrieval_ms: float
    # True when the query was long enough to be treated as a written request; `terms` is what was ranked on.
    focused: bool
    terms: list[str]
    limit: int
    offset: int
    hits: list[Hit]
    # Search as you type: whether the caller asked for it, and the unfinished word that was
    # matched as a beginning of word (None when the query does not end inside a word).
    live: bool = False
    prefix: str | None = None


def words(text: str) -> list[str]:
    """Lower-cased words, in order, repeats kept."""
    return [token.lower() for token in _TOKEN.findall(text)]


def tokenize(query: str) -> list[str]:
    """Distinct lower-cased words in first-seen order."""
    return list(dict.fromkeys(words(query)))


# --- written requests ---------------------------------------------------------------------------
# An agent does not type keywords: it writes what it needs, how it wants it and what it does not
# want. Ranked as a bag of words, "exclude celebrity gossip" pulls in celebrity gossip. For a
# request (REQUEST_MIN_WORDS or more), the clauses that say what to leave out are dropped, and so
# are the words of the request itself. Rules, not a model: nothing is called at query time.

_CLAUSE = re.compile(r"(?<=[.!?;])\s+")
_LEAVE_OUT = r"exclude|excluding|avoid|avoiding|ignore|ignoring|skip|omit|leave out|leaving out|do not include|don't include|no need for|not interested in"
_EXCLUSION_CLAUSE = re.compile(rf"^\W*(?:please\s+)?(?:{_LEAVE_OUT})\b|\b(?:can|should|may) be ignored\b|\b(?:is|are) not (?:needed|wanted|required)\b", re.I)
_EXCLUSION_TAIL = re.compile(rf",?\s*\b(?:and (?:please )?(?:{_LEAVE_OUT})|(?:,|\band|\bbut) not (?:in|on|about|the)|rather than|as opposed to|(?<=, )(?:{_LEAVE_OUT}))\b.*$", re.I | re.S)
REQUEST_WORDS = frozenset(
    # the vocabulary of asking
    "i need want find search looking please provide show include focus specifically strictly solely recent latest news coverage "
    "report reports reporting article articles story stories details information regarding about "
    # function words: in a 70-word request they match every article and decide nothing. Kept out of
    # this list on purpose: who, it, us, will (WHO, IT, US and Will are also names).
    "a an and are as at be by for from in into is of on or that the their this to was were with".split()
)


def focus_rules() -> dict:
    """The rules above as data, for the Rust search server: it applies them, it does not define them."""
    return {"clause": _CLAUSE.pattern, "exclusion_clause": f"(?i){_EXCLUSION_CLAUSE.pattern}", "exclusion_tail": f"(?is){_EXCLUSION_TAIL.pattern}",
            "request_words": sorted(REQUEST_WORDS)}


def focus(query: str) -> str:
    """What a written request is about: its text without the clauses that say what to exclude."""
    kept = []
    for clause in _CLAUSE.split(query):
        if not _EXCLUSION_CLAUSE.search(clause):
            kept.append(_EXCLUSION_TAIL.sub("", clause))
    return " ".join(kept)


def query_terms(query: str) -> tuple[list[str], bool]:
    """The terms to rank on, and whether the query was treated as a written request."""
    typed = tokenize(query)
    if len(words(query)) < REQUEST_MIN_WORDS:
        return typed, False
    focused = [term for term in tokenize(focus(query)) if term not in REQUEST_WORDS]
    # Focusing must never turn a request into an empty search.
    return (focused, True) if focused else (typed, False)


def live_prefix(query: str) -> str | None:
    """The word still being typed: the last word of a query that ends inside it. None once the
    caller has typed past it (a space, a full stop), when it is too short to say anything, or
    when the query is long enough to be a written request, which nobody types letter by letter."""
    typed = words(query)
    if not typed or len(typed) >= REQUEST_MIN_WORDS:
        return None
    last = typed[-1]
    return last if len(last) >= LIVE_PREFIX_MIN_CHARS and query.lower().endswith(last) else None


def match_expression(tokens: list[str], prefix: str | None = None) -> str:
    """OR of quoted terms: BM25 ranks articles matching more, and rarer, terms first.
    AND would return nothing for most natural-language queries on short documents.

    `prefix` is the word still being typed: it is matched as a beginning of word (`"ukrai"*`)
    instead of as a word. Instead of, not as well as: matching both counts the last word twice,
    and the list then jumps when the word is finished. How steady the list is while typing is
    measured at every `eval` (`typing` in eval/results/quality.json).
    The `*` is the one operator in the expression, and this function writes it: the text before
    it is a word made of letters and digits, quoted like every other."""
    return " OR ".join([*(f'"{token}"' for token in tokens if token != prefix), *([f'"{prefix}"*'] if prefix else [])])


@lru_cache(maxsize=None)
def _sql(columns: tuple[str, ...]) -> str:
    """bm25() returns a negative number and the best match is the most negative, hence ASC.
    `id` breaks ties so the order is total and identical for every arm."""
    weights = ", ".join("?" * len(columns))
    keywords = f"highlight(articles, {columns.index('keywords')}, char(2), char(3))" if "keywords" in columns else "keywords"
    return f"""
    SELECT id, source, published_at, url,
           bm25(articles, {weights}) AS score,
           highlight(articles, 0, char(2), char(3)),
           highlight(articles, 1, char(2), char(3)),
           {keywords}
    FROM articles
    WHERE articles MATCH ?
    ORDER BY score ASC, id ASC
    LIMIT ? OFFSET ?
    """


def _offsets(marked: str) -> tuple[str, list[tuple[int, int]]]:
    plain: list[str] = []
    spans: list[tuple[int, int]] = []
    position = 0
    for index, chunk in enumerate(_MARKS.split(marked)):
        if index % 2 == 1:
            spans.append((position, position + len(chunk)))
        plain.append(chunk)
        position += len(chunk)
    return "".join(plain), spans


def _keywords(marked: str) -> list[dict]:
    return [{"text": _MARKS.sub("", keyword), "matched": _MARK_OPEN in keyword} for keyword in marked.split(KEYWORD_SEPARATOR) if keyword]


def search(index: Index, query: str, variant: Variant, limit: int, offset: int = 0, live: bool = False) -> SearchResult:
    """`live` is for a caller that searches at every keystroke: the ranking of a finished query
    is the same with or without it."""
    assert index.columns == variant.columns, f"{variant.id} needs an index over {variant.columns}, got {index.columns}"
    if len(query) > MAX_QUERY_CHARS:
        raise InvalidQuery(f"query longer than {MAX_QUERY_CHARS} characters")
    if not 1 <= limit <= MAX_LIMIT:
        raise InvalidQuery(f"limit must be between 1 and {MAX_LIMIT}")
    if not 0 <= offset <= MAX_OFFSET:
        raise InvalidQuery(f"offset must be between 0 and {MAX_OFFSET}")

    started = time.perf_counter_ns()
    if len(tokenize(query)) > MAX_QUERY_TOKENS:
        raise InvalidQuery(f"query has more than {MAX_QUERY_TOKENS} distinct words")
    tokens, focused = query_terms(query)
    prefix = live_prefix(query) if live else None

    rows = []
    if tokens:  # punctuation-only input has no searchable word: empty result, not an error
        rows = index.conn.execute(_sql(variant.columns), (*variant.weights, match_expression(tokens, prefix), limit, offset)).fetchall()

    hits = []
    for position, (id_, source, published_at, url, score, title_marked, summary_marked, keywords_marked) in enumerate(rows):
        title, title_matches = _offsets(title_marked)
        summary, summary_matches = _offsets(summary_marked)
        hits.append(Hit(id_, offset + position + 1, title, source, published_at, url, summary, score, title_matches, summary_matches, _keywords(keywords_marked)))
    retrieval_ms = (time.perf_counter_ns() - started) / 1e6
    return SearchResult(query, variant, index.snapshot_id, index.index_id, retrieval_ms, focused, tokens, limit, offset, hits, live, prefix)


def explain(index: Index, query: str, variant: Variant, limit: int, live: bool = False) -> dict:
    """How the index read a query and why each result is where it is. For a person debugging,
    not for a caller that ranks: it runs `search` unchanged, then asks the index about it.

    - `terms`: what was ranked on, with the number of articles each matches. The index stores
      stems, so "elections" counts the articles that have any form of "elect".
    - `left_out`: words of the query that were not ranked on (a written request is focused).
    - per result: its score, and the part of it each term brings. bm25() of an OR is the sum of
      its terms' bm25(), so the parts add up to the score; `rest` is what the terms beyond
      EXPLAIN_MAX_TERMS bring. And the columns in which each term was found.

    Costs a count and a few lookups per term on top of the search: `explain_ms` says how much."""
    result = search(index, query, variant, limit, 0, live)
    started = time.perf_counter_ns()
    phrases = [(token, False) for token in result.terms if token != result.prefix] + ([(result.prefix, True)] if result.prefix else [])
    explained = phrases[:EXPLAIN_MAX_TERMS]
    expression = match_expression(result.terms, result.prefix)
    quoted = lambda term, is_prefix: f'"{term}"*' if is_prefix else f'"{term}"'
    weights = ", ".join("?" * len(variant.columns))

    hits = result.hits[:EXPLAIN_MAX_HITS]
    # The same statement as the search, for the row numbers of what it returned: `id` is not indexed.
    rowids = {id_: rowid for rowid, id_ in index.conn.execute(
        f"SELECT rowid, id FROM articles WHERE articles MATCH ? ORDER BY bm25(articles, {weights}) ASC, id ASC LIMIT ?", (expression, *variant.weights, len(hits)))} if hits else {}
    among = ", ".join(str(rowid) for rowid in rowids.values())

    terms, parts = [], {hit.id: [] for hit in hits}
    for term, is_prefix in explained:
        (docs,) = index.conn.execute("SELECT count(*) FROM articles WHERE articles MATCH ?", (quoted(term, is_prefix),)).fetchone()
        terms.append({"term": term, "prefix": is_prefix, "docs": docs, "share": docs / index.article_count if index.article_count else 0.0})
        if not hits:
            continue
        scores = dict(index.conn.execute(f"SELECT rowid, bm25(articles, {weights}) FROM articles WHERE articles MATCH ? AND rowid IN ({among})", (*variant.weights, quoted(term, is_prefix))))
        # A column name comes from the arm, never from the query: it is the one thing written before the quoted term.
        found = {column: {rowid for (rowid,) in index.conn.execute(f"SELECT rowid FROM articles WHERE articles MATCH ? AND rowid IN ({among})", (f"{{{column}}} : {quoted(term, is_prefix)}",))}
                 for column in variant.columns}
        for hit in hits:
            rowid = rowids[hit.id]
            if rowid in scores:
                parts[hit.id].append({"term": term, "score": scores[rowid], "columns": [column for column in variant.columns if rowid in found[column]]})
    return {
        "query": result.query, "variant": variant.id, "index_id": result.index_id, "corpus_version": result.corpus_version, "article_count": index.article_count,
        "live": result.live, "prefix": result.prefix, "focused": result.focused,
        "left_out": [word for word in tokenize(query) if word not in result.terms],
        "expression": expression,
        "terms": terms, "terms_total": len(phrases), "terms_explained": len(explained),
        "hits": [{"id": hit.id, "rank": hit.rank, "score": hit.score, "parts": parts[hit.id], "rest": hit.score - sum(part["score"] for part in parts[hit.id])} for hit in hits],
        "hits_total": len(result.hits), "hits_explained": len(hits),
        "retrieval_ms": result.retrieval_ms, "explain_ms": (time.perf_counter_ns() - started) / 1e6,
    }
