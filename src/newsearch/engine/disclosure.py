"""Stage 7: progressive disclosure. A caller pays for detail only when it asks for it.

    L0  card      title, source, date, keywords            from the index
    L1  summary   + the feed summary                       from the index
    L2  passages  the paragraphs of the body that answer   from the local prose cache
                  the query, under a token budget
    L3  body      the whole pruned article                 from the local prose cache

Token counts are estimates (characters / 4), labelled as such wherever they are shown.
"""

import json
import math
import sqlite3
from dataclasses import asdict

from newsearch.engine import catalog, retrieval
from newsearch.config import PASSAGE_BUDGET_TOKENS, TOKENIZER, Paths

LEVELS = (0, 1)  # what /api/search can return; L2 and L3 are per-article requests
CARD_TERMS = 10  # a card stays a card: at most this many of the model's terms, those that matched first

_UNAVAILABLE = {
    "refused": "the publisher refused the crawler",
    # Two different facts end here: a rule forbids the page, or the file could not be read.
    # `robots_reason` says which when the host's line of robots.jsonl is on this machine.
    "robots": "the page was not requested because of the publisher's robots.txt",
    "missing": "the page no longer exists",
    "timeout": "the publisher did not answer the crawler",
    "error": "the page could not be fetched",
    "too_large": "the page exceeds the crawler's size limit",
    "not_html": "the URL does not serve HTML",
    "no_content": "the page was fetched but no article text could be extracted",
    "not_crawled": "this article has not been crawled: run `newsearch crawl`",
    "not_cached": "the article text is not in the local cache (it is never committed): run `newsearch crawl`",
}


class BodyUnavailable(Exception):
    """Levels 2 and 3 need the local prose cache. The message is the reason shown to the caller."""


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


def card(hit: retrieval.Hit, level: int) -> dict:
    """A search result at level 0 or 1, with the estimated size of what was disclosed."""
    assert level in LEVELS
    result = asdict(hit)
    result["keywords"] = sorted(hit.keywords, key=lambda k: not k["matched"])[:CARD_TERMS]
    disclosed = " ".join([hit.title, hit.source, hit.published_at or "", *(k["text"] for k in result["keywords"])])
    if level == 0:
        del result["summary"], result["summary_matches"]
    else:
        disclosed += " " + hit.summary
    return {**result, "level": level, "tokens_estimate": estimate_tokens(disclosed)}


def read_blocks(paths: Paths, article_id: str) -> list[dict] | None:
    """The pruned paragraphs of an article, [{"heading", "text"}], or None if not in the local cache."""
    path = paths.bodies / f"{article_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))["blocks"] if path.exists() else None


def robots_reason(paths: Paths, article_id: str) -> str:
    """Why robots.txt kept the crawler from this article, in the crawler's own recorded words:
    the rule as the publisher wrote it, or that the file could not be read."""
    reason = catalog.get(paths, "not_requested", article_id)
    return f"{_UNAVAILABLE['robots']} ({reason})" if reason is not None else _UNAVAILABLE["robots"]


def load_body(paths: Paths, article_id: str) -> list[dict]:
    blocks = read_blocks(paths, article_id)
    if blocks is not None:
        return blocks
    status = (catalog.get(paths, "crawl", article_id) or {}).get("status", "not_crawled")
    if status == "robots":
        raise BodyUnavailable(robots_reason(paths, article_id))
    # A status this reader does not know is still an answer to give, not a crash: the indexer
    # may be newer than this code.
    raise BodyUnavailable(_UNAVAILABLE.get("not_cached" if status == "ok" else status, f"the page was not fetched (crawl status: {status})"))


def passages(blocks: list[dict], query: str, budget_tokens: int = PASSAGE_BUDGET_TOKENS) -> dict:
    """The paragraphs that best match the query, in document order, within the budget.
    Ranked with the same tokenizer and query construction as search, on an in-memory table.
    If no paragraph matches, the lead of the article is returned and flagged as such."""
    assert budget_tokens > 0
    tokens = retrieval.tokenize(query)
    ranked: list[int] = []
    if tokens:
        conn = sqlite3.connect(":memory:")
        conn.execute(f"CREATE VIRTUAL TABLE p USING fts5(text, tokenize = '{TOKENIZER}')")
        conn.executemany("INSERT INTO p (rowid, text) VALUES (?, ?)", [(i, block["text"]) for i, block in enumerate(blocks)])
        ranked = [row[0] for row in conn.execute("SELECT rowid FROM p WHERE p MATCH ? ORDER BY bm25(p), rowid", (retrieval.match_expression(tokens),))]
        conn.close()
    matched = bool(ranked)
    order = ranked or list(range(len(blocks)))

    chosen: list[int] = []
    used = 0
    for position in order:
        cost = estimate_tokens(blocks[position]["text"])
        if chosen and used + cost > budget_tokens:
            break  # always return at least one paragraph, then stop at the budget
        chosen.append(position)
        used += cost
    return {
        "matched": matched,
        "budget_tokens": budget_tokens,
        "tokens_estimate": used,
        "paragraphs_total": len(blocks),
        "passages": [{"position": i, "heading": blocks[i]["heading"], "text": blocks[i]["text"]} for i in sorted(chosen)],
    }


def levels(paths: Paths, article: dict, written: dict | None, query: str) -> dict:
    """One article at every disclosure level, with what each level costs: what a caller
    receives as it asks for more. Levels 2 and 3 say why when the prose is not available."""
    terms = [term for key in ("keywords", "aliases", "questions") for term in (written or {}).get(key, [])][:CARD_TERMS]
    card_text = " ".join([article["title"], article["source"], article["published_at"] or "", *terms])
    out = {
        "L0": {"tokens_estimate": estimate_tokens(card_text), "title": article["title"], "source": article["source"], "published_at": article["published_at"], "keywords": terms},
        "L1": {"tokens_estimate": estimate_tokens(card_text + " " + article["summary"]), "summary": article["summary"]},
    }
    try:
        blocks = load_body(paths, article["id"])
    except BodyUnavailable as reason:
        out["L2"] = out["L3"] = {"available": False, "reason": str(reason)}
        return out
    out["L2"] = {"available": True, **passages(blocks, query)}
    out["L3"] = {"available": True, **body(blocks)}
    return out


def body(blocks: list[dict]) -> dict:
    return {"tokens_estimate": sum(estimate_tokens(block["text"]) for block in blocks), "paragraphs_total": len(blocks), "blocks": blocks}
