"""The surfaces: the HTTP API, the MCP tools and the experimental Rust server answer with one
contract, and the Rust server returns exactly what the Python API returns.
"""

import asyncio
import itertools
import json

import pytest
from conftest import ARMS, FAST_CRAWL, FILLER, article, newsroom, write_corpus
import httpx
from fastapi.testclient import TestClient

from newsearch import config
from newsearch.engine import disclosure, index, ingest, live, rustserver, snapshot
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

    # The query inspector answers with the same refusals as the search.
    explained = client.get("/api/search/explain", params={"q": "budget vot", "live": 1}).json()
    assert explained["expression"] == '"budget" OR "vot"*' and [hit["id"] for hit in explained["hits"]] == ["a"] and explained["terms"][0]["docs"] == 1
    assert [client.get("/api/search/explain", params=params).status_code for params in ({"q": "x", "variant": "nope"}, {"q": "x", "variant": "plus_keywords"}, {"q": "x", "live": 2}, {"q": "x", "limit": 0})] == [422, 503, 422, 422]

    # No map either, and the screen that would draw it is served.
    assert client.get("/api/map").json() == {"available": False, "reason": "no topic map for this corpus: run `newsearch embed`, then `newsearch map`"} and client.get("/map").status_code == 200
    assert client.get("/api/runs").json() == {"live": False, "pointer": None, "runs": []}  # a frozen corpus has no refreshes to show

    # No keywords on this corpus: the graph says what to run, and an unknown article is a 404.
    assert client.get("/api/articles/a/graph").json() == {"article_id": "a", "available": False, "reason": "no keywords for this corpus: run `newsearch enrich` (needs Ollama)"}
    assert client.get("/api/articles/nope/graph").status_code == 404

    # /api/stats counts the corpus from its files; nobody has crawled this one and it says so.
    stats = client.get("/api/stats").json()
    assert (stats["snapshot_id"], stats["articles"], stats["with_text"], stats["crawled"], stats["robots_read"]) == (health["corpus_version"], 21, 0, False, False)
    assert stats["statuses"] == {"not_crawled": 21} and stats["publishers"] == [{"source": "Test Wire", "origin": "https://example.org", "articles": 21, "with_text": 0, "statuses": {"not_crawled": 21}, "robots": None}] and (stats["publishers_total"], stats["languages"], stats["harvest"]) == (1, None, None)


def test_a_running_server_follows_a_corpus_that_refreshes_and_never_serves_half_of_one(paths):
    """A refresh writes its pointer last. A server reads it between two requests and switches
    only once every index file it names opens: no restart, and never a mix of two snapshots."""
    now = 1_800_000_000.0
    items = [{"slug": "strike", "title": "Port strike enters second week", "summary": "Dock workers extend their action", "published": now - 86400}]
    with newsroom(items) as base:
        feeds = (ingest.Feed("wire", "Test Wire", f"{base}/feed.xml"),)
        live.tick(paths, slow=True, feeds=feeds, crawl_options=FAST_CRAWL, now=now)
        client = TestClient(create_app(paths, reload_check_s=0))
        before = client.get("/api/health").json()
        assert before["article_count"] == 1 and client.get("/api/search", params={"q": "storm"}).json()["results"] == []

        items.append({"slug": "storm", "title": "Storm warning issued for the coast", "summary": "Winds of 90mph", "published": now})
        live.tick(paths, slow=False, feeds=feeds, now=now)
        after = client.get("/api/health").json()  # the same server, not restarted
        assert after["article_count"] == 2 and after["corpus_version"] != before["corpus_version"] and after["variants"]["summary_only"]["index_id"] != before["variants"]["summary_only"]["index_id"]
        found = client.get("/api/search", params={"q": "storm"}).json()
        assert [hit["title"] for hit in found["results"]] == ["Storm warning issued for the coast"] and found["corpus_version"] == after["corpus_version"]
        assert client.get("/api/stats").json()["articles"] == 2 and len(client.get("/api/map").json()["points"]) == 2  # what is derived follows the same switch
        told = client.get("/api/runs").json()
        assert told["live"] and told["pointer"]["generation"] == 2 and [run["added"] for run in told["runs"]] == [1, 1]

    # A pointer that cannot be read, or that names a file that is not there, changes nothing.
    good = paths.current.read_text()
    paths.current.write_text("{ not json")
    assert client.get("/api/health").json() == after
    paths.current.write_text(json.dumps({**json.loads(good), "arms": {"summary_only": "0" * 12}}))
    assert client.get("/api/health").json() == after and client.get("/api/search", params={"q": "storm"}).json()["results"]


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
           {"q": "x", "offset": -1}, {"q": "x" * (config.MAX_QUERY_CHARS + 1)}, {"q": " ".join(f"w{i}" for i in range(config.MAX_QUERY_TOKENS + 1))},
           {"q": "x", "live": 2}, {"q": "x", "live": -1}, {"q": "x", "level": 2, "live": 2}]

# Search as you type: half-typed words, in the scripts and cases where the two servers could disagree on where a word ends.
TYPING = ["budg", "Budget vot", "budget vote ", "émig", "Émigré caf", "naï", "b", "İstanb", "straß", "3r", "wild*", "a+b&c=d%20e#f", " ".join(["budget"] * config.REQUEST_MIN_WORDS)]


FRAMEWORK_REJECTS = [{}, {"q": "x", "limit": "abc"}, {"q": "x", "live": "abc"}]  # FastAPI answers these itself, in its own words: only the status is compared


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
        requests += [{"q": q, "live": 1} for q in [*TYPING, *HOSTILE]] + [{"q": "budg", "live": 0}]
        assert [params for params in requests if not answers_match(python, rust, base_url, params)] == []
        typed = rust.get(f"{base_url}/api/search", params={"q": "Budget vot", "live": 1}).json()
        assert (typed["live"], typed["prefix"], [hit["id"] for hit in typed["results"]]) == (True, "vot", ["a"]) and python.get("/api/search", params={"q": "budg"}).json()["results"] == []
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
        # Search as you type on the real corpus: every benchmark query, stopped two thirds of the way through, as a search box would send it.
        requests += [{"q": q[: max(2, 2 * len(q) // 3)], "variant": variant, "live": 1} for q, variant in itertools.product(queries, ARMS)]
        differing = [params for params in requests if not answers_match(python, rust, base_url, params)]
        assert differing == [], (len(differing), len(requests))
