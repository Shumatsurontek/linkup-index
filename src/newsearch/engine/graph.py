"""The index graph: which articles the index ties together, and through which terms.

A BM25 index has no entities and no relations. What ties two articles in it is a term they share,
and the rarer the term, the stronger the tie: that is all `ego` draws. The terms are the ones the
small LLM wrote for each article at indexing time (keywords.jsonl: keywords and aliases), which
is what the keywords arm indexes next to the title and summary. The questions the model wrote
are left out: a sentence is not shared by two articles.

Read from files and built once: nothing here calls a model or the network.
"""

import math
from dataclasses import dataclass

from newsearch.config import GRAPH_MAX_NODES, Paths
from newsearch.engine import snapshot


class GraphUnavailable(Exception):
    """The corpus has no keywords.jsonl. The message says what to run."""


@dataclass(frozen=True)
class Graph:
    terms: dict[str, tuple[str, ...]]  # article id -> its terms, in the order the model wrote them
    articles: dict[str, tuple[str, ...]]  # term -> ids of the articles carrying it, sorted
    size: int  # articles with terms: the N of the rarity weight


def load(paths: Paths) -> Graph:
    written = snapshot.load_by_id(paths.keywords)
    if not written:
        raise GraphUnavailable("no keywords for this corpus: run `newsearch enrich` (needs Ollama)")
    terms = {article_id: tuple(dict.fromkeys([*row.get("keywords", []), *row.get("aliases", [])])) for article_id, row in written.items()}
    carriers: dict[str, list[str]] = {}
    for article_id in sorted(terms):
        for term in terms[article_id]:
            carriers.setdefault(term, []).append(article_id)
    return Graph(terms, {term: tuple(ids) for term, ids in carriers.items()}, len(terms))


def ego(graph: Graph, article_id: str, max_nodes: int = GRAPH_MAX_NODES) -> dict | None:
    """One article, its terms, and the articles that share them: at most `max_nodes` nodes.

    A neighbour's weight is the sum, over the terms it shares with the article, of ln(N / number
    of articles carrying the term): two articles that share `nvidia` with 44 others are tied less
    than two that share a term nobody else has. Neighbours are kept by weight, then id, so the
    same article always gives the same graph. What did not fit is counted, never dropped silently.
    None if the article has no terms."""
    assert max_nodes >= 2
    own = graph.terms.get(article_id)
    if own is None:
        return None
    rarity = {term: math.log(graph.size / len(graph.articles[term])) for term in own}
    shared: dict[str, list[str]] = {}
    for term in own:
        for other in graph.articles[term]:
            if other != article_id:
                shared.setdefault(other, []).append(term)
    ranked = sorted(shared, key=lambda other: (-sum(rarity[term] for term in shared[other]), other))

    # The article's own terms come first: they are how it was indexed. A term no other article
    # carries stays in the picture, as a tie the index does not have.
    kept_terms = own[: max_nodes - 1]
    kept = [other for other in ranked if any(term in kept_terms for term in shared[other])][: max_nodes - 1 - len(kept_terms)]
    return {
        "article_id": article_id,
        "terms": [{"term": term, "articles": len(graph.articles[term]), "weight": round(rarity[term], 3)} for term in kept_terms],
        "neighbours": [{"id": other, "weight": round(sum(rarity[term] for term in shared[other]), 3), "shared": [term for term in shared[other] if term in kept_terms]} for other in kept],
        "terms_total": len(own),
        "neighbours_total": len(ranked),
        "truncated": len(kept_terms) < len(own) or len(kept) < len(ranked),
        "max_nodes": max_nodes,
    }
