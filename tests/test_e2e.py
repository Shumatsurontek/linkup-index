"""End to end, offline: a small news site and a fake LLM, both served on localhost, go through
the real pipeline (the Rust indexer: crawl -> prune -> enrich -> index), then the real API and
the real benchmark.

The site is built so that each arm has one article only it can find. The test therefore fails
if any stage stops feeding its arm, and shows the A/B separating the arms.
"""

import asyncio
import json
from contextlib import contextmanager

from conftest import FAST_CRAWL, article, fake_ollama, site
from fastapi.testclient import TestClient

from newsearch import config
from newsearch.engine import indexer, pipeline, snapshot
from newsearch.benchmarks import evaluation, report
from newsearch.surfaces import mcp_server
from newsearch.surfaces.api import create_app

ARMS = config.EXPERIMENT


CLOSING = ("Reporters were told that more details would follow later in the week, once officials and company representatives "
           "had finished reviewing the documents and briefing the people directly affected by the decision.")


def page(title: str, paragraphs: list[str]) -> bytes:
    body = "".join(f"<p>{text}</p>" for text in [*paragraphs, CLOSING])
    return f"<html><body><nav><p>Home and the list of every section of the site.</p></nav><article><h1>{title}</h1>{body}</article><footer><p>Legal notice and the usual links of the site.</p></footer></body></html>".encode()


SITE = {
    # Found by the control: the query words are in the title.
    "strike": ("Port strike enters second week", "Dock workers extend their action",
               ["Dock workers at the largest port voted to extend their strike on Monday.", "The union is asking for a nine percent rise and limits on cranes.", "Shipping lines have started to divert vessels to smaller harbours.", "Talks are due to resume on Thursday with a mediator."]),
    # Found by the prose arm only: "turbine" is in the body, not in the title, summary or keywords.
    "factory": ("Plant to close after forty years", "Owner blames falling orders",
                ["The factory made turbine blades for power stations across three continents.", "About six hundred jobs will go when the last line shuts in the spring.", "Local officials said they were told only on the morning of the notice.", "The owner said orders had halved in two years."]),
    # Found by the keyword arm only: the LLM writes "walkout", which appears nowhere in the page.
    "stoppage": ("Union calls 24-hour stoppage", "Members will vote on the action",
                 ["Metalworkers at three carmakers will stop work for a full day next week.", "The union says the pay offer does not keep up with prices.", "Employers called the action disproportionate and asked for arbitration.", "A second day is planned if no offer arrives."]),
    "refused": ("Budget talks collapse", "No agreement after twelve hours", None),  # the publisher answers 403
}
KEYWORDS = {
    "Port strike": ["dock workers", "port", "industrial action", "shipping", "union", "harbour"],
    "Plant to close": ["factory closure", "job losses", "manufacturing", "redundancies", "industry", "owner"],
    "Union calls": ["walkout", "metalworkers", "labour dispute", "carmakers", "pay", "union"],
    "Budget talks": ["budget", "negotiations", "government", "deadlock", "summit", "finance"],
}


@contextmanager
def world():
    """The publisher (one article refused, the filler pages too) and the model."""
    routes = {f"/{name}": page(title, paragraphs) if paragraphs else 403 for name, (title, _, paragraphs) in SITE.items()}
    routes.update({f"/f{i:02d}": 403 for i in range(12)})
    # For the filler articles the model returns prose instead of JSON: a failure the stage must record.
    answer = lambda prompt: next((words for title, words in KEYWORDS.items() if f"Title: {title}" in prompt), "I cannot help with that.")
    with site(routes, robots="User-agent: *\nAllow: /") as base, fake_ollama(answer) as ollama:
        yield base, ollama


def test_pipeline_api_and_benchmark_end_to_end(paths):
    with world() as (base, ollama):
        filler = [article(f"f{i:02d}", f"filler headline {i}", "nothing to see in this text at all", url=f"{base}/f{i:02d}") for i in range(12)]
        articles = filler + [article(name, title, summary, url=f"{base}/{name}") for name, (title, summary, _) in SITE.items()]
        snapshot.write_atomic(paths.articles, snapshot.serialize(articles))

        # --- the pipeline, with what each stage reports
        run = pipeline.reindex(paths, crawl_options=FAST_CRAWL, ollama_url=ollama)
        again = pipeline.reindex(paths, crawl_options=FAST_CRAWL, ollama_url=ollama)  # cached: nothing is fetched twice, indexes are identical
    stages = run["stages"]
    assert stages["crawl"]["statuses"] == {"ok": 3, "refused": 13} and stages["prune"]["with_body"] == 3 and stages["prune"]["layers"] == {"semantic": 3}
    assert stages["enrich"]["failed"] == 12 and stages["enrich"]["basis"] == {"prose": 3, "summary": 13}  # the fake LLM has no answer for filler: recorded as failures
    assert all(run["arms"][v]["available"] for v in ARMS) and len({run["arms"][v]["index_id"] for v in ARMS}) == 3
    assert run["arms"]["summary_only"]["indexing_s"] <= run["arms"]["plus_prose"]["indexing_s"] <= run["arms"]["plus_keywords"]["indexing_s"]
    assert run["arms"]["plus_prose"]["indexed_words"] > run["arms"]["plus_keywords"]["indexed_words"] > run["arms"]["summary_only"]["indexed_words"] and json.loads(paths.reindex.read_text())["snapshot_id"] == run["snapshot_id"]

    assert again["stages"]["crawl"]["requested_this_run"] == 0 and again["stages"]["enrich"]["reused_from_cache"] == 4
    assert {v: again["arms"][v]["index_id"] for v in ARMS} == {v: run["arms"][v]["index_id"] for v in ARMS}

    # --- the API: one article per arm that only that arm can find
    client = TestClient(create_app(paths))
    found = lambda query, variant: [r["id"] for r in client.get("/api/search", params={"q": query, "variant": variant}).json()["results"]]
    assert all(found("port strike", v)[0] == "strike" for v in ARMS)
    assert [found("turbine", v) for v in ARMS] == [[], ["factory"], []]
    assert [found("walkout", v) for v in ARMS] == [[], [], ["stoppage"]]
    hit = client.get("/api/search", params={"q": "walkout", "variant": "plus_keywords", "level": 0}).json()["results"][0]
    assert {"text": "walkout", "matched": True} in hit["keywords"] and "summary" not in hit

    # --- progressive disclosure, from the card to the full text
    passages = client.get("/api/articles/stoppage/passages", params={"q": "pay offer prices"}).json()
    assert passages["available"] and passages["matched"] and "pay offer" in passages["passages"][0]["text"]
    full = client.get("/api/articles/stoppage/body").json()
    assert full["paragraphs_total"] == 5 and hit["tokens_estimate"] < passages["tokens_estimate"] < full["tokens_estimate"]
    assert client.get("/api/articles/refused/passages", params={"q": "budget"}).json()["reason"] == "the publisher refused the crawler"
    levels = client.get("/api/articles/stoppage/levels", params={"q": "pay offer prices"}).json()["levels"]
    assert [levels[name]["tokens_estimate"] for name in ("L0", "L1")] == sorted(levels[name]["tokens_estimate"] for name in ("L0", "L1")) and levels["L2"]["available"] and "walkout" in levels["L0"]["keywords"]
    assert client.get("/api/articles/refused/levels").json()["levels"]["L3"] == {"available": False, "reason": "the publisher refused the crawler"}
    # --- the topic map: nothing until the stages have run, then every article has a place
    assert client.get("/api/map").json()["available"] is False
    indexer.embed(paths, "lexical")
    indexer.topic_map(paths, "lexical")
    drawn = TestClient(create_app(paths)).get("/api/map").json()
    assert drawn["available"] and len(drawn["points"]) == 16 and {"id", "cluster", "x", "y", "title", "source", "published_at"} <= set(drawn["points"][0]) and drawn["source"] == "lexical"

    # --- the index graph: the two articles the model gave "union" to are tied through it
    graph = client.get("/api/articles/stoppage/graph").json()
    assert graph["available"] and graph["article"]["title"] == "Union calls 24-hour stoppage" and "walkout" in [term["term"] for term in graph["terms"]]
    assert [(n["id"], n["title"], n["shared"]) for n in graph["neighbours"]] == [("strike", "Port strike enters second week", ["union"])] and not graph["truncated"]

    # --- what the corpus holds, per publisher, with what its robots.txt answered the crawler
    stats = client.get("/api/stats").json()
    (publisher,) = stats["publishers"]
    assert (stats["articles"], stats["with_text"], stats["statuses"]) == (16, 3, {"ok": 3, "refused": 13}) and publisher["statuses"] == stats["statuses"]
    assert publisher["robots"] == {"origin": publisher["origin"], "outcome": "rules", "http_status": 200, "error": None, "group": ["*"], "rules": 1, "crawl_delay_s": None, "truncated": False, "not_requested": 0}
    assert client.get("/api/articles/stoppage/trace").json()["robots"]["reason"] is None
    trace = client.get("/api/articles/stoppage/trace").json()
    assert trace["crawl"]["status"] == "ok" and trace["prune"]["layer"] == "semantic" and "walkout" in trace["enrich"]["keywords"] and trace["index"]["plus_keywords"] == ["title", "summary", "keywords"]

    # --- the benchmark and the verdict, on three queries built to separate the arms
    queries = [{"id": "q1", "split": "dev", "kind": "keyword", "query": "port strike", "intent": "the port strike"},
               {"id": "q2", "split": "dev", "kind": "paraphrase", "query": "turbine", "intent": "the plant closure"},
               {"id": "q3", "split": "holdout", "kind": "paraphrase", "query": "walkout", "intent": "the union stoppage"}]
    paths.queries.parent.mkdir(parents=True, exist_ok=True)
    paths.queries.write_text(json.dumps(queries))
    pending = evaluation.pending(paths)
    assert {(p["query_id"], p["article_id"]) for p in pending} >= {("q1", "strike"), ("q2", "factory"), ("q3", "stoppage")} and "keywords" not in pending[0]
    assert next(p for p in pending if p["article_id"] == "factory")["lead"].startswith("The factory made turbine blades")
    relevant = {("q1", "strike"), ("q2", "factory"), ("q3", "stoppage")}
    evaluation.record([{"query_id": p["query_id"], "article_id": p["article_id"], "label": "relevant" if (p["query_id"], p["article_id"]) in relevant else "not_relevant"} for p in pending], "agent", paths.judgments)

    quality = evaluation.run(paths)
    hits = quality["summary"]["in_corpus"]["hit_at"]["3"]
    assert hits["eligible"] == 3 and {v: hits["arms"][v]["hits"] for v in ARMS} == {"summary_only": 1, "plus_prose": 2, "plus_keywords": 2}
    recall = quality["summary"]["in_corpus"]["recall"]
    assert recall["eligible"] == 3 and {v: recall["arms"][v]["found"] for v in ARMS} == {"summary_only": 1, "plus_prose": 2, "plus_keywords": 2}
    assert quality["judgments"]["unjudged"] == 0 and evaluation.pending(paths) == [] and quality["before"] is None

    served = client.get("/api/benchmark").json()
    assert served["quality"]["snapshot_id"] == run["snapshot_id"] and served["reindex"]["wall_s"] >= 0 and served["perf"] is None
    assert served["decision"]["winner"] == "summary_only" and "no performance run recorded" in json.dumps(served["decision"])  # no latency measurement, no change
    assert "Indexing pipeline" in report.pipeline_markdown(again) and "plus_keywords" in report.quality_markdown(quality)

    # --- the same engine as MCP tools, for an agent session
    server = mcp_server.build(paths)
    call = lambda tool, **arguments: json.loads(asyncio.run(server.call_tool(tool, arguments)).content[0].text)
    compared = call("compare_indexes", query="walkout")["indexes"]
    assert [[r["id"] for r in compared[v]["results"]] for v in ARMS] == [[], [], ["stoppage"]] and compared["plus_keywords"]["results"][0]["only_in_this_index"]
    cards = call("search", query="walkout", index="plus_keywords")
    assert cards["level"] == 0 and "walkout *" in cards["results"][0]["keywords"] and "summary" not in cards["results"][0]
    assert call("disclose", article_id="stoppage", level=2, query="pay offer")["matched"] and round(call("benchmark")["indexes"]["plus_keywords"]["recall_at_10"], 2) == 0.67
