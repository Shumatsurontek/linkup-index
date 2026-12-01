"""MCP server: the search engine as tools for an agent session (`newsearch mcp`, stdio).

The caller this engine is built for is an agent harness. These tools give it the same
contract as the HTTP API, shaped for progressive disclosure: `search` returns ten compact
cards, `disclose` returns more of one article only when asked, and `compare_indexes` runs one
request against every index so the agent can see what each way of indexing changes.

`build(only=...)` is the same engine locked to one index, with a tool budget: what the agent
benchmark attaches, so that an agent can neither see nor choose the arm it is given.

Nothing here ranks or evaluates: every tool calls the modules the HTTP API calls.
"""

import threading

from mcp.server.mcpserver import MCPServer

from newsearch import config
from newsearch.engine import disclosure, index, retrieval
from newsearch.benchmarks import evaluation, report
from newsearch.config import Paths

AGENT_LIMIT = config.RECALL_DEPTH  # ten cards: the depth the benchmark's recall is measured at

INSTRUCTIONS = """A news search engine over a frozen snapshot, with several indexes of the same articles.
Start with `search` (ten cards, cheap). Call `disclose` on the few articles worth reading: level 2
returns the paragraphs that answer your request, level 3 the full text. Use `compare_indexes` to see
how the indexes differ on one request, and `benchmark` for the measured recall and cost of each."""


ARM_INSTRUCTIONS = """A news search engine over a frozen snapshot of articles.
`search` returns ten result cards. `disclose` returns more of one article: level 2 = the paragraphs
that answer your request, level 3 = the full text."""


def _disclose(paths: Paths, article_id: str, level: int, query: str) -> dict:
    if level not in (2, 3):
        raise ValueError("level must be 2 (passages) or 3 (full text)")
    try:
        blocks = disclosure.load_body(paths, article_id)
    except disclosure.BodyUnavailable as reason:
        return {"article_id": article_id, "level": level, "available": False, "reason": str(reason)}
    return {"article_id": article_id, "level": level, "available": True, **(disclosure.passages(blocks, query) if level == 2 else disclosure.body(blocks))}


def _arm_server(paths: Paths, run, variant_id: str, budget: int) -> MCPServer:
    """One index, two tools, `budget` calls in total. The answers name no index: the agent is
    blind to its arm, and so is whoever reads its transcript."""
    assert budget > 0, "a tool budget is a positive number of calls"
    used, lock = [0], threading.Lock()

    def spend() -> None:
        with lock:
            used[0] += 1
            if used[0] > budget:
                raise ValueError(f"tool budget used: {budget} calls were allowed. Answer now with what you have.")

    server = MCPServer("newsearch", instructions=ARM_INSTRUCTIONS)

    @server.tool()
    def search(query: str, level: int = 0) -> dict:
        """Ranked articles for a request. `query` can be keywords or a full written request.
        level 0 = cards (id, title, source, date, keywords; a trailing * marks a keyword that matched),
        level 1 = cards plus a short summary."""
        spend()
        answer = run(query, variant_id, AGENT_LIMIT, level)
        return {key: value for key, value in answer.items() if key not in ("index", "retrieval_ms")}

    @server.tool()
    def disclose(article_id: str, level: int = 2, query: str = "") -> dict:
        """More of one article. level 2 = the paragraphs that answer `query`, within a token
        budget; level 3 = the full text. Some articles have no text available."""
        spend()
        return _disclose(paths, article_id, level, query)

    return server


def build(paths: Paths = config.PATHS, only: str | None = None, budget: int | None = None) -> MCPServer:
    arms: dict[str, str] = {}
    unavailable: dict[str, str] = {}
    for variant in config.VARIANTS.values():
        try:
            arms[variant.id] = index.ensure(paths, variant.columns)
        except index.ArmUnavailable as reason:
            unavailable[variant.id] = str(reason)

    def run(query: str, variant_id: str, limit: int, level: int) -> dict:
        if variant_id not in config.VARIANTS:
            raise ValueError(f"unknown index {variant_id!r}; known: {sorted(config.VARIANTS)}")
        if variant_id not in arms:
            raise ValueError(f"{variant_id} is unavailable on this machine: {unavailable[variant_id]}")
        if level not in disclosure.LEVELS:
            raise ValueError(f"level must be one of {list(disclosure.LEVELS)}; use `disclose` for passages and full text")
        opened = index.open_index(paths, arms[variant_id])  # one connection per call: tools may run on any thread
        try:
            result = retrieval.search(opened, query, config.VARIANTS[variant_id], limit)
        finally:
            opened.conn.close()
        cards = [disclosure.card(hit, level) for hit in result.hits]
        for card in cards:
            # Offsets are for a UI; an agent wants the matched keywords, not character spans.
            for key in ("title_matches", "summary_matches", "score"):
                card.pop(key, None)
            card["keywords"] = [k["text"] + (" *" if k["matched"] else "") for k in card["keywords"]]
        return {"index": variant_id, "focused": result.focused, "terms_ranked_on": len(result.terms), "retrieval_ms": round(result.retrieval_ms, 3),
                "level": level, "tokens_estimate": sum(card["tokens_estimate"] for card in cards), "results": cards}

    if only is not None:
        assert budget is not None, "an arm-locked server needs a tool budget"
        if only not in arms:
            raise index.ArmUnavailable(unavailable.get(only, f"unknown index {only!r}"))
        return _arm_server(paths, run, only, budget)

    server = MCPServer("newsearch", instructions=INSTRUCTIONS)

    @server.tool()
    def list_indexes() -> dict:
        """The indexes of the experiment: what text each one indexes and whether it is built here."""
        return {
            "control": config.EXPERIMENT[0],
            "indexes": {v.id: {"label": v.label, "indexes": list(v.columns), "weights": list(v.weights), "available": v.id in arms, "reason": unavailable.get(v.id)}
                        for v in config.VARIANTS.values()},
        }

    @server.tool()
    def search(query: str, index: str = config.EXPERIMENT[0], limit: int = AGENT_LIMIT, level: int = 0) -> dict:
        """Ranked articles for a request. `query` can be keywords or a full written request.
        level 0 = cards (title, source, date, keywords; a trailing * marks a keyword that matched),
        level 1 = cards plus the feed summary. Returns the estimated tokens of what was disclosed."""
        return run(query, index, limit, level)

    @server.tool()
    def compare_indexes(query: str, limit: int = AGENT_LIMIT) -> dict:
        """The same request against every available index: each ranking, and for each index which
        articles it alone returns and how the others moved against the control."""
        control = config.EXPERIMENT[0]
        rankings = {variant_id: run(query, variant_id, limit, 0) for variant_id in config.EXPERIMENT if variant_id in arms}
        ranks = {variant_id: {card["id"]: card["rank"] for card in ranking["results"]} for variant_id, ranking in rankings.items()}
        compared = {}
        for variant_id, ranking in rankings.items():
            others = set().union(*(set(ranks[other]) for other in ranks if other != variant_id)) if len(ranks) > 1 else set()
            compared[variant_id] = {
                "retrieval_ms": ranking["retrieval_ms"],
                "tokens_estimate": ranking["tokens_estimate"],
                "results": [{"rank": card["rank"], "id": card["id"], "title": card["title"], "source": card["source"],
                             "control_rank": ranks[control].get(card["id"]) if variant_id != control else None,
                             "only_in_this_index": card["id"] not in others}
                            for card in ranking["results"]],
            }
        return {"query": query, "control": control, "unavailable": unavailable, "indexes": compared}

    @server.tool()
    def disclose(article_id: str, level: int = 2, query: str = "") -> dict:
        """More of one article, from the local prose cache. level 2 = the paragraphs that answer
        `query`, within a token budget; level 3 = the full pruned text."""
        return _disclose(paths, article_id, level, query)

    @server.tool()
    def benchmark() -> dict:
        """The last recorded benchmark: the verdict, each index's Recall@10 and Hit@3, and what each costs."""
        quality, perf, reindex = report.read_json(paths.quality), report.read_json(paths.perf), report.read_json(paths.reindex)
        if quality is None:
            return {"recorded": False, "reason": "no relevance run recorded: uv run newsearch eval"}
        summary = quality["summary"]["in_corpus"]
        decision = evaluation.decide(quality, perf, reindex)
        return {
            "recorded": True,
            "verdict": {"winner": decision["winner"], "reason": decision["reason"], "rule": decision["rule"]},
            "queries": summary["queries"],
            "indexes": {
                v: {"recall_at_10": summary["recall"]["arms"][v]["mean"], "hit_at_3": summary["hit_at"]["3"]["arms"][v]["rate"],
                    "recall_gain_vs_control_points": summary["delta_recall"].get(v)}
                for v in quality["variants"]
            },
            "unit_costs": report.unit_costs(reindex, perf) if reindex and perf else None,
        }

    return server


def main(only: str | None = None, budget: int | None = None) -> None:
    build(only=only, budget=budget).run("stdio")

