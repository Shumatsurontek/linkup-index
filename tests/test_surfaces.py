"""The surfaces: the HTTP API, the MCP tools and the experimental Rust server answer with one
contract, and the Rust server returns exactly what the Python API returns.
"""

import asyncio
import itertools
import json

import pytest
from conftest import ARMS, FILLER, article, write_corpus
import httpx
from fastapi.testclient import TestClient

from newsearch import config
from newsearch.engine import disclosure, index, rustserver, snapshot
from newsearch.benchmarks import evaluation
from newsearch.surfaces import mcp_server
from newsearch.surfaces.api import create_app


# --- HTTP API -------------------------------------------------------------------------------


def test_search_contract_validation_and_unavailable_arms(corpus):
    paths = corpus(FILLER + [article("a", "Budget vote passes", "The budget passed")])  # no keywords, no prose: only the control can be built
    client = TestClient(create_app(paths))

    health = client.get("/api/health").json()
    assert [health["variants"][v]["available"] for v in ARMS] == [True, False, False] and "newsearch enrich" in health["variants"]["plus_keywords"]["reason"]
    body = client.get("/api/search", params={"q": "budget's \"vote\""}).json()
    assert body["corpus_version"] == health["corpus_version"] == snapshot.content_id(paths.articles.read_bytes()) and body["index_id"] == health["variants"]["summary_only"]["index_id"]
    assert body["variant"]["id"] == "summary_only" and body["variant"]["columns"] == ["title", "summary"] and body["level"] == 1 and body["retrieval_ms"] >= 0
    assert set(body["results"][0]) == {"id", "rank", "title", "source", "published_at", "url", "summary", "score", "title_matches", "summary_matches", "keywords", "level", "tokens_estimate"}
    assert "summary" not in client.get("/api/search", params={"q": "budget", "level": 0}).json()["results"][0]

    assert client.get("/api/search", params={"q": "x", "variant": "plus_keywords"}).status_code == 503
    for params in ({"q": "x", "variant": "nope"}, {"q": "x", "limit": 0}, {"q": "x", "limit": config.MAX_LIMIT + 1}, {"q": "x", "level": 2},
                   {"q": "x", "offset": config.MAX_OFFSET + 1}, {"q": "x" * (config.MAX_QUERY_CHARS + 1)}, {}):
        assert client.get("/api/search", params=params).status_code == 422, params
    assert client.get("/api/search", params={"q": "?!"}).json()["results"] == []
    assert client.get("/api/articles/a/passages", params={"q": "budget"}).json() == {"article_id": "a", "level": 2, "available": False, "reason": "this article has not been crawled: run `newsearch crawl`"}
    assert client.get("/api/articles/nope/trace").status_code == 404 and client.get("/pipeline").status_code == 200
    assert "X-Request-ID" in client.get("/api/search", params={"q": "x"}).headers


# --- MCP ------------------------------------------------------------------------------------


def test_an_agent_locked_to_one_index_cannot_see_which_one_and_cannot_exceed_its_budget(corpus):
    """The agent benchmark compares indexes through an agent: the agent must be blind to its
    arm, get the same article text from every arm, and be stopped at the same number of calls."""
    paths = corpus(FILLER + [article("a", "Port strike ends", "Dockers return to work")], keywords={"a": ["walkout"]}, bodies={"a": ["Dockers voted to end the strike after a pay offer."]})
    call = lambda server, tool, **arguments: asyncio.run(server.call_tool(tool, arguments))
    seen = {}
    for variant_id in ARMS:
        server = mcp_server.build(paths, only=variant_id, budget=2)
        assert [tool.name for tool in asyncio.run(server.list_tools())] == ["search", "disclose"]
        cards = call(server, "search", query="walkout").content[0].text
        assert not any(name in cards for name in ARMS) and "retrieval_ms" not in cards
        seen[variant_id] = [json.loads(cards)["results"], json.loads(call(server, "disclose", article_id="a", level=3).content[0].text)]
        with pytest.raises(Exception, match="Error executing tool"):  # the third call is refused, not served
            call(server, "search", query="strike")
    assert [len(seen[v][0]) for v in ARMS] == [0, 0, 1]  # only the keyword index finds it
    assert seen["summary_only"][1] == seen["plus_prose"][1] == seen["plus_keywords"][1] and seen["summary_only"][1]["available"]  # same body, whatever the index
    with pytest.raises(index.ArmUnavailable):  # an index that cannot be built here is refused, not served empty
        mcp_server.build(write_corpus(config.Paths(paths.root / "bare"), FILLER), only="plus_prose", budget=2)


# --- the Rust search server -----------------------------------------------------------------


HOSTILE = ["O'Brien's \"quoted\" plan", 'unbalanced " quote', "title:secret OR NOT (x) NEAR(a b)", "wild* ^card - + :", "émigré café", "🔥 fire", "?!", "a+b&c=d%20e#f",
           "ı İstanbul ǅ ß straße", "naïve co-operate 3rd ²³ ①", "x" * config.MAX_QUERY_CHARS]


INVALID = [{"q": "x", "variant": "nope"}, {"q": "x", "limit": 0}, {"q": "x", "limit": config.MAX_LIMIT + 1}, {"q": "x", "level": 2}, {"q": "x", "offset": config.MAX_OFFSET + 1},
           {"q": "x", "offset": -1}, {"q": "x" * (config.MAX_QUERY_CHARS + 1)}, {"q": " ".join(f"w{i}" for i in range(config.MAX_QUERY_TOKENS + 1))}]


FRAMEWORK_REJECTS = [{}, {"q": "x", "limit": "abc"}]  # FastAPI answers these itself, in its own words: only the status is compared


PER_REQUEST = ("request_id", "retrieval_ms")


def answers_match(python: TestClient, rust: httpx.Client, base_url: str, params: dict, body: bool = True) -> bool:
    ours, theirs = python.get("/api/search", params=params), rust.get(f"{base_url}/api/search", params=params)
    strip = lambda response: {key: value for key, value in response.json().items() if key not in PER_REQUEST}
    return ours.status_code == theirs.status_code and (not body or strip(ours) == strip(theirs)) and "X-Request-ID" in theirs.headers


def test_the_rust_search_server_answers_exactly_like_the_python_api(corpus):
    """The Rust server is a second serving path for /api/search: it applies the arms, bounds and
    focusing rules that `config.py` and `retrieval.py` define. Same statuses, same messages,
    including for an arm whose inputs are missing."""
    paths = corpus(FILLER + [article("a", "Budget vote passes", "The budget's \"vote\" passed"), article("b", "Émigré café reopens", "A naïve plan 🔥")])
    python = TestClient(create_app(paths))
    with rustserver.running(paths) as (_, base_url), httpx.Client(timeout=10) as rust:
        assert rustserver.health(base_url)["variants"]["plus_keywords"] == {key: python.get("/api/health").json()["variants"]["plus_keywords"][key] for key in ("available", "index_id", "reason")}
        requests = [{"q": q, "variant": "summary_only", "level": level} for q in ["budget vote", *HOSTILE] for level in disclosure.LEVELS] + [{"q": "budget"}, {"q": "x", "variant": "plus_keywords"}, *INVALID]
        assert [params for params in requests if not answers_match(python, rust, base_url, params)] == []
        assert [params for params in FRAMEWORK_REJECTS if not answers_match(python, rust, base_url, params, body=False)] == []
        assert rust.get(f"{base_url}/api/search", params={"q": "x", "variant": "plus_keywords"}).status_code == 503 and rust.get(f"{base_url}/api/articles/a/body").status_code == 404


def test_the_rust_search_server_returns_the_same_cards_on_every_benchmark_query():
    """Ranks, scores, match offsets, keywords, focusing and token estimates, for every benchmark
    query, arm, level and two page sizes. An arm that cannot be built here must be refused by
    both servers in the same words."""
    python = TestClient(create_app(config.PATHS))
    queries = [query["query"] for query in evaluation.load_queries(config.PATHS.queries)]
    with rustserver.running(config.PATHS) as (_, base_url), httpx.Client(timeout=10) as rust:
        requests = [{"q": q, "variant": variant, "level": level, "limit": limit} for q, variant, level, limit in itertools.product([*queries, *HOSTILE], ARMS, disclosure.LEVELS, (config.DEFAULT_LIMIT, 10))]
        differing = [params for params in requests if not answers_match(python, rust, base_url, params)]
        assert differing == [], (len(differing), len(requests))
