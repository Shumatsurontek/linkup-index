"""Regression tests for the properties a ranking decision depends on.

Each test names the decision it protects. Corpora are built in a temp directory; only the
last section reads the shipped snapshot.
"""

import asyncio
import hashlib
import itertools
import json
import shutil
import sqlite3
import subprocess
import threading

import pytest
from conftest import FAST_CRAWL, FILLER, arm, article, fake_ollama, site, write_corpus
import httpx
from fastapi.testclient import TestClient

from newsearch import agentbench, config, disclosure, evaluation, followup, index, indexer, ingest, mcp_server, retrieval, rustserver, snapshot, tuning
from newsearch.api import create_app

CONTROL, PROSE, KEYWORDS = (config.VARIANTS[v] for v in config.EXPERIMENT)
ARMS = config.EXPERIMENT


def ids(idx, query, variant, limit=5, offset=0):
    return [hit.id for hit in retrieval.search(idx, query, variant, limit, offset).hits]


# --- ranking ----------------------------------------------------------------------------------


def test_best_bm25_match_ranks_first(corpus):
    """Guards the sort direction: FTS5 bm25() is negative and smaller is better."""
    paths = corpus(FILLER + [article("a", "volcano erupts", "volcano volcano ash"), article("b", "markets calm", "a volcano was mentioned once among many other unrelated words here")])
    hits = retrieval.search(arm(paths, "summary_only"), "volcano", CONTROL, 5).hits
    assert [hit.id for hit in hits] == ["a", "b"]
    assert hits[0].score < hits[1].score < 0 and [hit.rank for hit in hits] == [1, 2]


def test_ties_break_on_article_id_in_every_arm(corpus):
    """Identical text gives identical scores; the order must still be total and repeatable."""
    same = [article(i, "flood warning issued", "rivers rise") for i in ("c", "a", "b")]
    paths = corpus(FILLER + same, keywords={a["id"]: ["flood", "river"] for a in same}, bodies={a["id"]: ["The flood warning covers the whole valley tonight."] for a in same})
    for variant_id in ARMS:
        runs = [ids(arm(paths, variant_id), "flood warning", config.VARIANTS[variant_id]) for _ in range(3)]
        assert runs == [["a", "b", "c"]] * 3, variant_id
    assert ids(arm(paths, "summary_only"), "flood", CONTROL, 2, offset=1) == ["b", "c"]


def test_each_arm_only_sees_its_own_text(corpus):
    """The experiment itself. The control must not be reachable through prose or keywords, and
    its scores must not move when the other inputs exist: arms are separate indexes."""
    target = article("x", "Union calls 24-hour stoppage", "Members will vote on the action")
    bare = corpus(FILLER + [target])
    before = retrieval.search(arm(bare, "summary_only"), "union stoppage", CONTROL, 5).hits

    paths = corpus(FILLER + [target], keywords={"x": ["walkout", "labour dispute"]}, bodies={"x": ["Assembly lines at three plants stopped as metalworkers left their shifts early."]})
    assert ids(arm(paths, "summary_only"), "walkout", CONTROL) == [] and ids(arm(paths, "summary_only"), "metalworkers", CONTROL) == []
    assert ids(arm(paths, "plus_keywords"), "walkout", KEYWORDS) == ["x"] and ids(arm(paths, "plus_keywords"), "metalworkers", KEYWORDS) == []
    assert ids(arm(paths, "plus_prose"), "metalworkers", PROSE) == ["x"] and ids(arm(paths, "plus_prose"), "walkout", PROSE) == []

    after = retrieval.search(arm(paths, "summary_only"), "union stoppage", CONTROL, 5).hits
    assert [(h.id, h.score) for h in after] == [(h.id, h.score) for h in before]
    assert len({arm(paths, v).index_id for v in ARMS}) == 3


def test_keywords_are_shown_in_every_arm_and_flagged_only_where_indexed(corpus):
    paths = corpus(FILLER + [article("x", "Union calls stoppage", "vote")], keywords={"x": ["walkout", "union action"]}, bodies={})
    shown = retrieval.search(arm(paths, "summary_only"), "union", CONTROL, 5).hits[0].keywords
    assert shown == [{"text": "walkout", "matched": False}, {"text": "union action", "matched": False}]
    flagged = retrieval.search(arm(paths, "plus_keywords"), "walkout", KEYWORDS, 5).hits[0].keywords
    assert flagged == [{"text": "walkout", "matched": True}, {"text": "union action", "matched": False}]


def test_an_arm_without_its_inputs_is_unavailable_not_empty(corpus):
    paths = corpus(FILLER)
    with pytest.raises(index.ArmUnavailable, match="newsearch enrich"):
        index.ensure(paths, KEYWORDS.columns)
    with pytest.raises(index.ArmUnavailable, match="newsearch crawl"):
        index.ensure(paths, PROSE.columns)
    paths = corpus(FILLER + [article("x", "t", "s")], bodies={"x": ["A paragraph of prose that was crawled on another machine."]})
    (paths.bodies / "x.json").unlink()  # crawl.jsonl is committed, the prose is not
    with pytest.raises(index.ArmUnavailable, match="not in the local cache"):
        index.ensure(paths, PROSE.columns)


# --- user input is free text ------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    ["O'Brien's \"quoted\" plan", 'unbalanced " quote', "title:secret OR NOT (x) NEAR(a b)", "wild* ^card - + :", "émigré café", "🔥 fire", "a AND", "{}[]()<>;--", "x" * config.MAX_QUERY_CHARS],
)
def test_punctuation_and_fts_syntax_never_reach_the_index_as_syntax(corpus, query):
    paths = corpus(FILLER + [article("a", "O'Brien's plan for the café", "An émigré wrote \"quoted\" words about fire")])
    retrieval.search(arm(paths, "summary_only"), query, CONTROL, 5)  # must not raise sqlite3.OperationalError


def test_accents_apostrophes_and_plurals_match(corpus):
    paths = corpus(FILLER + [article("a", "Sánchez's tariffs hit cafés", "")])
    for query in ("sanchez", "Sánchez", "tariff", "cafe", "SANCHEZ'S"):
        assert ids(arm(paths, "summary_only"), query, CONTROL) == ["a"], query


def test_query_without_words_returns_nothing_and_bounds_fail_loudly(corpus):
    idx = arm(corpus(FILLER), "summary_only")
    assert retrieval.search(idx, "'\"!? --", CONTROL, 5).hits == []
    long_prompt = " ".join(f"w{i}" for i in range(config.MAX_QUERY_TOKENS))
    assert retrieval.search(idx, long_prompt, CONTROL, 5).hits == []  # the long query is allowed, up to the bound
    for bad in (dict(query="x" * (config.MAX_QUERY_CHARS + 1), limit=5), dict(query="x", limit=config.MAX_LIMIT + 1),
                dict(query="x", limit=5, offset=config.MAX_OFFSET + 1), dict(query=long_prompt + " one_more", limit=5)):
        with pytest.raises(retrieval.InvalidQuery):
            retrieval.search(idx, variant=CONTROL, **bad)


def test_a_written_request_is_ranked_on_what_it_asks_for_not_on_what_it_excludes(corpus):
    """An agent's request names what it does not want. Those words must not pull results in."""
    request = ("I need recent news coverage of the port strike and the dock workers' pay claim, for a briefing on labour disputes this week. "
               "Please exclude celebrity gossip and avoid anything about football; focus strictly on the union's demands.")
    terms, focused = retrieval.query_terms(request)
    assert focused and {"port", "strike", "dock", "union", "demands"} <= set(terms)
    assert not {"celebrity", "gossip", "football", "news", "coverage", "please", "need"} & set(terms)
    assert retrieval.query_terms("port strike news") == (["port", "strike", "news"], False)  # a short query is used as typed
    assert "household bills" not in retrieval.focus("Find the water company rescue. News reports are preferred, and anything about household bills can be ignored.")
    assert "advice" not in retrieval.focus("I am interested in the spending numbers, not in advice on discounts.")
    only_exclusions = "Exclude " + " ".join(f"topic{i}" for i in range(25)) + "."
    assert retrieval.query_terms(only_exclusions)[1] is False  # focusing never turns a request into an empty search

    paths = corpus(FILLER + [article("strike", "Port strike enters second week", "Dock workers press their pay claim"), article("gossip", "Celebrity gossip and football round-up", "Gossip, football, celebrity")])
    result = retrieval.search(arm(paths, "summary_only"), request, CONTROL, 5)
    assert result.focused and [hit.id for hit in result.hits][0] == "strike" and "gossip" not in [hit.id for hit in result.hits]


def test_match_offsets_point_at_the_matched_words(corpus):
    hit = retrieval.search(arm(corpus(FILLER + [article("a", "🔴 Spain votes", "Voting in Spain today")]), "summary_only"), "spain vote", CONTROL, 5).hits[0]
    assert hit.title == "🔴 Spain votes" and hit.summary == "Voting in Spain today"
    assert [hit.title[s:e] for s, e in hit.title_matches] == ["Spain", "votes"]
    assert [hit.summary[s:e] for s, e in hit.summary_matches] == ["Voting", "Spain"]


# --- stage 1: feeds ---------------------------------------------------------------------------

RSS = """<rss version="2.0"><channel>
<item><title>Storm hits coast</title><link>{link}</link><description>&lt;p&gt;Winds of 90mph&lt;/p&gt; Continue reading...</description>
<pubDate>Sun, 29 Nov 2026 10:00:00 GMT</pubDate></item></channel></rss>"""


def test_same_article_is_stored_once_but_publishers_are_never_merged():
    first, second, other = ingest.Feed("a_top", "Agency A", "x"), ingest.Feed("a_world", "Agency A", "x"), ingest.Feed("b_top", "Agency B", "x")
    parsed = (
        ingest.parse_feed(RSS.format(link="https://A.example/news/storm/?utm_source=rss&amp;at_medium=RSS").encode(), first)
        + ingest.parse_feed(RSS.format(link="https://a.example/news/storm#top").encode(), second)
        + ingest.parse_feed(RSS.format(link="https://b.example/news/storm").encode(), other)
    )
    merged = ingest.merge([], parsed)
    assert sorted((a["source"], a["feeds"]) for a in merged) == [("Agency A", ["a_top", "a_world"]), ("Agency B", ["b_top"])]
    assert {a["summary"] for a in merged} == {"Winds of 90mph"} and {a["published_at"] for a in merged} == {"2026-11-29T10:00:00Z"}
    assert ingest.canonical_url("https://abc.example/story?id=42&utm_campaign=x") == "https://abc.example/story?id=42"


def test_ingestion_is_idempotent_and_first_seen_content_wins():
    feed = ingest.Feed("a_top", "Agency A", "x")
    once = ingest.merge([], ingest.parse_feed(RSS.format(link="https://a.example/1").encode(), feed))
    twice = ingest.merge(once, ingest.parse_feed(RSS.format(link="https://a.example/1").encode(), feed))
    assert snapshot.content_id(snapshot.serialize(once)) == snapshot.content_id(snapshot.serialize(twice))
    edited = ingest.parse_feed(RSS.format(link="https://a.example/1").replace("Storm hits coast", "Storm: live updates").encode(), feed)
    assert ingest.merge(once, edited)[0]["title"] == "Storm hits coast"  # judged text must not change under a judgment


# --- stages 2 to 4 run in the Rust indexer -----------------------------------------------------

PAGE = ("<html><body><article>" + "".join(f"<p>Enough words to be paragraph {i} of an article, with a second clause to make it long.</p>" for i in range(6)) + "</article></body></html>").encode()
TOO_LARGE = 3_000_001  # one byte over MAX_PAGE_BYTES in indexer/src/crawl.rs


def fetch_log(paths) -> dict:
    return json.loads((paths.pages / "_fetch.json").read_text())


def test_crawl_records_every_answer_and_never_insists_on_a_refusal(paths):
    names = ["ok", "refused", "gone", "private", "big", "slow"]
    seen: list[str] = []
    routes = {"/ok": PAGE, "/refused": 403, "/gone": 404, "/private": PAGE, "/big": b"x" * TOO_LARGE, "/slow": "slow"}
    with site(routes, robots="User-agent: *\nDisallow: /private", seen=seen) as base:
        snapshot.write_atomic(paths.articles, snapshot.serialize([article(n, n, url=f"{base}/{n}") for n in names]))
        report = indexer.crawl(paths, **FAST_CRAWL)
        assert {n: fetch_log(paths)[n]["status"] for n in names} == {"ok": "ok", "refused": "refused", "gone": "missing", "private": "robots", "big": "too_large", "slow": "timeout"}
        assert seen.count("/refused") == 1 and seen.count("/slow") == 2 and "/private" not in seen  # no retry on a refusal, one on a timeout, none against robots
        assert report["statuses"]["ok"] == 1 and (paths.pages / "ok.html.gz").exists() and not (paths.pages / "refused.html.gz").exists()

        seen.clear()
        again = indexer.crawl(paths, **FAST_CRAWL)  # resumable: only what was not answered
        assert again["requested_this_run"] == 1 and [p for p in seen if p != "/robots.txt"] == ["/slow", "/slow"]

    pruned = indexer.prune(paths)  # stage 3 on what stage 2 cached: one article has prose, the rest keep their status
    rows = snapshot.load_by_id(paths.crawl)
    assert pruned["with_body"] == 1 and rows["ok"]["layer"] == "semantic" and rows["ok"]["words"] > 50 and rows["refused"]["body_sha"] is None
    assert disclosure.read_blocks(paths, "ok")[0]["text"].startswith("Enough words to be paragraph 0")


def test_a_host_that_keeps_timing_out_is_dropped_for_the_run(paths):
    seen: list[str] = []
    with site({f"/s{i}": "slow" for i in range(8)}, seen=seen) as base:
        snapshot.write_atomic(paths.articles, snapshot.serialize([article(f"s{i}", "t", url=f"{base}/s{i}") for i in range(8)]))
        indexer.crawl(paths, **FAST_CRAWL)
    assert len([p for p in seen if p != "/robots.txt"]) == 3 * 2  # HOST_GIVE_UP_AFTER x ATTEMPTS, then the host is skipped
    assert {row["status"] for row in fetch_log(paths).values()} == {"timeout"}


def test_enrich_stores_clean_keywords_records_failures_and_reuses_its_cache(corpus):
    paths = corpus([article("good", "Port strike", "Dock workers vote"), article("bad", "Broken answer", "x")], bodies={"good": ["Dock workers at the port voted to extend their strike."]})
    calls: list[str] = []
    answer = lambda prompt: "not json at all" if "Broken answer" in prompt else ["Dock Workers", "dock workers", "PORT-strike!", "a b c d e", "union", "shipping", "harbour", "wages", "labour"]

    with fake_ollama(answer, calls) as url:
        report = indexer.enrich(paths, ollama_url=url)
        rows = snapshot.load_by_id(paths.keywords)
        assert rows["good"]["keywords"] == ["dock workers", "port strike", "union", "shipping", "harbour", "wages", "labour"]  # lower-cased, deduplicated, long ones dropped
        assert rows["good"]["basis"] == "prose" and rows["good"]["error"] is None
        assert rows["bad"]["keywords"] == [] and rows["bad"]["error"] and report["failed"] == 1  # recorded, not silently empty
        assert len(calls) == 1 + 2 and any("Dock workers at the port voted" in prompt for prompt in calls)  # the prose reaches the prompt; one retry for the bad answer

        calls.clear()
        second = indexer.enrich(paths, ollama_url=url)
        assert second["reused_from_cache"] == 1 and len(calls) == 2  # only the failed article is asked again
        assert second["enrichment_id"] == report["enrichment_id"]


def test_the_indexer_has_its_own_unit_tests():
    """Robots rules, the prose extractor and keyword cleaning are tested next to their code."""
    cargo = shutil.which("cargo") or str(config.ROOT.home() / ".cargo" / "bin" / "cargo")
    done = subprocess.run([cargo, "test", "--release", "--manifest-path", str(config.ROOT / "indexer" / "Cargo.toml")], capture_output=True, text=True, timeout=900)
    assert done.returncode == 0 and "test result: ok" in done.stdout, done.stdout[-2000:] + done.stderr[-2000:]


# --- stage 7: disclosure ----------------------------------------------------------------------


def test_disclosure_levels_cost_more_as_they_reveal_more(corpus):
    body = ["The opening paragraph sets the scene without the important word in it.", "Tariffs on steel were raised to fifty percent on Tuesday morning.",
            "A long closing paragraph about something else entirely, " * 12, "Steel makers welcomed the tariffs in a statement."]
    paths = corpus(FILLER + [article("x", "Trade measures announced", "A summary of the measures"), article("y", "No body here", "s")], keywords={"x": ["tariffs", "steel"]}, bodies={"x": body})
    hit = retrieval.search(arm(paths, "plus_keywords"), "trade measures", KEYWORDS, 5).hits[0]
    l0, l1 = disclosure.card(hit, 0), disclosure.card(hit, 1)
    assert "summary" not in l0 and l1["summary"] == "A summary of the measures" and l0["tokens_estimate"] < l1["tokens_estimate"]

    blocks = disclosure.load_body(paths, "x")
    found = disclosure.passages(blocks, "steel tariffs", budget_tokens=40)
    assert found["matched"] and [p["position"] for p in found["passages"]] == [1, 3] and found["tokens_estimate"] <= 40  # document order, within budget
    assert len(disclosure.passages(blocks, "steel tariffs", budget_tokens=1)["passages"]) == 1  # always at least one paragraph
    lead = disclosure.passages(blocks, "zebra", budget_tokens=40)
    assert not lead["matched"] and lead["passages"][0]["position"] == 0
    assert disclosure.body(blocks)["tokens_estimate"] > found["tokens_estimate"]
    with pytest.raises(disclosure.BodyUnavailable, match="refused"):
        disclosure.load_body(paths, "y")


# --- index files ------------------------------------------------------------------------------


def test_a_failed_build_leaves_the_previous_index_usable(corpus):
    paths = corpus([article("a", "old corpus", "")])
    old = index.ensure(paths, CONTROL.columns)

    corpus([article("a", "old corpus", ""), article("b", "new corpus", "")])
    paths.index.chmod(0o555)  # the build cannot even create its temp file
    try:
        with pytest.raises(RuntimeError, match="indexer index failed"):
            index.build(paths, CONTROL.columns)
    finally:
        paths.index.chmod(0o755)

    assert ids(index.open_index(paths, old), "corpus", CONTROL) == ["a"]  # still there, still queryable
    new = index.ensure(paths, CONTROL.columns)
    index.remove_stale(paths, {new})
    assert new != old and sorted(p.name for p in paths.index.iterdir()) == [f"news-{new}.sqlite"]
    with pytest.raises(sqlite3.OperationalError):
        index.open_index(paths, old)


CONCURRENT_BUILDERS = 8
CONCURRENT_ROUNDS = 4


def test_concurrent_builds_publish_one_complete_file_and_never_touch_it_again(tmp_path):
    """Protects "an index file is never modified after it is renamed into place", which every
    reader relies on and which lets a server map the file into memory. With a temp name shared
    by all builders, eight concurrent builds showed readers dozens of different half-written
    files at the published path. Uses the shipped snapshot: a toy corpus builds too fast to race."""
    columns = ",".join(KEYWORDS.columns)
    build = lambda out: subprocess.Popen([str(indexer.binary()), "index", "--root", str(config.ROOT), "--columns", columns, "--out", str(out)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    digest = lambda file: hashlib.sha256(file.read_bytes()).hexdigest()
    reference = tmp_path / "reference"
    assert build(reference).wait() == 0
    expected = digest(next(reference.glob("news-*.sqlite")))  # a build is deterministic, byte for byte

    for step in range(CONCURRENT_ROUNDS):
        out, seen, done = tmp_path / f"round{step}", set(), threading.Event()

        def watch():
            while not done.is_set():
                seen.update(digest(file) for file in out.glob("news-*.sqlite"))

        watcher = threading.Thread(target=watch)
        watcher.start()
        builders = [build(out) for _ in range(CONCURRENT_BUILDERS)]
        failures = [builder.communicate()[1].decode() for builder in builders if builder.wait() != 0]
        done.set()
        watcher.join()
        assert failures == [] and seen <= {expected}, (failures[:1], len(seen))
        assert [file.name for file in out.iterdir()] == [next(reference.glob("news-*.sqlite")).name] and digest(next(out.iterdir())) == expected  # no temp file left behind


def test_an_experimental_tokenizer_builds_a_separate_file_that_servers_refuse(corpus, tmp_path):
    """Experiments build with other tokenizers; a served index must never be one of them."""
    paths = corpus(FILLER + [article("a", "Strikers return", "The striking workers went back")])
    served = index.ensure(paths, CONTROL.columns)
    built = indexer.index(paths, CONTROL.columns, out=tmp_path, tokenizer="unicode61 remove_diacritics 2")
    assert built["index_id"] != served  # the tokenizer is part of the identity
    plain = tuning.Scratch(paths.root, tmp_path)
    with pytest.raises(AssertionError, match="different tokenizer"):
        index.open_index(plain, built["index_id"])
    unstemmed = index.open_index(plain, built["index_id"], "unicode61 remove_diacritics 2")
    assert ids(unstemmed, "strike", CONTROL) == [] and ids(index.open_index(paths, served), "strike", CONTROL) == ["a"]  # porter: strike ~ strikers, striking
    with pytest.raises(RuntimeError, match="tokenizer must be one of"):
        indexer.index(paths, CONTROL.columns, out=tmp_path, tokenizer="porter'); DROP TABLE meta; --")


# --- evaluation -------------------------------------------------------------------------------

R, N, U = "relevant", "not_relevant", None


def test_unjudged_results_are_never_counted_as_not_relevant():
    assert evaluation.first_relevant_rank([N, N, R, N, N]) == 3
    assert evaluation.first_relevant_rank([N, N, N, N, N]) == evaluation.ABSENT
    assert evaluation.first_relevant_rank([N, U, R, N, N]) == evaluation.INCOMPLETE  # rank 2 might be relevant
    assert evaluation.first_relevant_rank([R, U, U, U, U]) == 1  # nothing unjudged ahead of it
    assert evaluation.hit_at([U, R, U, N, N], 3) is True and evaluation.hit_at([N, U, N, R, R], 3) is None and evaluation.hit_at([N, N, N, R, R], 3) is False
    assert evaluation.relevant_count([R, U, R]) is None and evaluation.relevant_count([R, N, R]) == 2
    assert evaluation.outcome(3, 1) == "gain" and evaluation.outcome(1, evaluation.ABSENT) == "regression"
    assert evaluation.outcome(evaluation.ABSENT, evaluation.ABSENT) == "tie" and evaluation.outcome(evaluation.INCOMPLETE, 1) == evaluation.INCOMPLETE


def test_arms_are_scored_on_the_same_queries_and_the_interval_is_reproducible(corpus):
    x = article("x", "Union calls 24-hour stoppage", "Members will vote")
    paths = corpus(FILLER + [x, article("w", "harvest report", "wheat")], keywords={"x": ["walkout"]}, bodies={"x": ["Metalworkers left their shifts early on Monday at three plants."]})
    queries = [{"id": "q1", "split": "dev", "kind": "paraphrase", "query": "walkout", "intent": ""}, {"id": "q2", "split": "holdout", "kind": "keyword", "query": "wheat harvest", "intent": ""},
               {"id": "q3", "split": "dev", "kind": "keyword", "query": "stoppage", "intent": ""}]
    judgments = {("q1", "x"): {"label": R, "judge": "agent"}, ("q3", "x"): {"label": R, "judge": "human"}}  # q2's only result is unjudged
    run = evaluation.make_run(evaluation.open_arms(paths, ARMS), queries, note="test")
    result = evaluation.score(run, queries, judgments, snapshot.load_by_id(paths.crawl))

    hit3 = result["summary"]["in_corpus"]["hit_at"]["3"]
    assert hit3["eligible"] == 2 and {v: hit3["arms"][v]["hits"] for v in ARMS} == {"summary_only": 1, "plus_prose": 1, "plus_keywords": 2}  # q2 is undetermined for all arms
    recall = result["summary"]["in_corpus"]["recall"]  # q2 has no article judged relevant: nothing to recall, left out of the mean
    assert recall["eligible"] == 2 and recall["relevant_known"] == 2 and {v: recall["arms"][v]["mean"] for v in ARMS} == {"summary_only": 0.5, "plus_prose": 0.5, "plus_keywords": 1.0}
    delta = result["summary"]["in_corpus"]["delta_recall"]
    assert delta["plus_keywords"]["points"] == 50.0 and delta["plus_prose"]["points"] == 0.0
    assert delta["plus_keywords"]["interval_points"] == evaluation.score(run, queries, judgments, {})["summary"]["in_corpus"]["delta_recall"]["plus_keywords"]["interval_points"]
    by_id = {row["id"]: row for row in result["queries"]}
    assert by_id["q1"]["comparisons"]["plus_keywords"] == {"outcome": "gain", "recall_change": 1.0, "moved": 0, "entered": 1} and by_id["q2"]["comparisons"]["plus_prose"]["outcome"] == evaluation.INCOMPLETE
    assert result["judgments"] == {"pooled_pairs": 3, "agent": 1, "human": 1, "unjudged": 1} and result["articles_with_prose"] == 1
    assert set(result["by_kind"]) == {"keyword", "paraphrase"} and result["share_without_prose"]["plus_keywords"] < 1


def test_a_frozen_run_is_rescored_against_todays_judgments(corpus):
    """Before / after compares like with like: the old system's rankings, the current labels."""
    paths = corpus(FILLER + [article("x", "Union calls stoppage", "vote")], keywords={"x": ["walkout"]}, bodies={})
    paths.queries.parent.mkdir(parents=True, exist_ok=True)
    paths.queries.write_text(json.dumps([{"id": "q1", "split": "dev", "kind": "keyword", "query": "union stoppage", "intent": ""}]))
    evaluation.freeze_run(paths, "the system before the change")
    first = evaluation.run(paths)
    assert first["before"]["note"] == "the system before the change" and first["before"]["arms"]["summary_only"]["recall"] is None  # nothing judged yet
    evaluation.record([{"query_id": "q1", "article_id": "x", "label": R}], "human", paths.judgments)
    assert evaluation.run(paths)["before"]["arms"]["summary_only"]["recall"] == 1.0


def test_the_verdict_keeps_the_control_unless_every_check_passes():
    def quality(points, interval, held):
        recall = {"eligible": 10, "arms": {"summary_only": {"mean": 0.5}, "plus_prose": {"mean": 0.5}, "plus_keywords": {"mean": held}}}
        delta = {"plus_prose": {"points": 0.0, "interval_points": [-10.0, 10.0]}, "plus_keywords": {"points": points, "interval_points": interval}}
        return {"control": "summary_only", "candidates": ["plus_prose", "plus_keywords"], "summary": {"in_corpus": {"delta_recall": delta}, "holdout": {"recall": recall}}}
    perf = lambda p95: {"variants": {v: {"engine": {"p95_ms": p95}} for v in ARMS}}

    shipped = evaluation.decide(quality(20.0, [5.0, 35.0], 0.6), perf(1.0), None)
    assert shipped["winner"] == "plus_keywords" and not shipped["kept_control"] and not shipped["arms"]["plus_prose"]["passes"]
    for label, verdict in {"interval crosses zero": evaluation.decide(quality(20.0, [-5.0, 35.0], 0.6), perf(1.0), None),
                           "worse on held-out": evaluation.decide(quality(20.0, [5.0, 35.0], 0.4), perf(1.0), None),
                           "too slow": evaluation.decide(quality(20.0, [5.0, 35.0], 0.6), perf(config.DECISION.engine_p95_ceiling_ms + 1), None),
                           "no performance run": evaluation.decide(quality(20.0, [5.0, 35.0], 0.6), None, None)}.items():
        assert verdict["winner"] == "summary_only" and verdict["kept_control"], label
    assert evaluation.decide(None, None, None)["winner"] is None


def test_blind_pool_hides_rank_and_is_deterministic(corpus):
    items = [article(f"p{i}", "port strike", "dock workers " * (i + 1)) for i in range(6)]
    paths = corpus(FILLER + items)
    query = {"id": "q", "split": "dev", "kind": "keyword", "query": "port strike dock", "intent": ""}
    run = evaluation.make_run({"summary_only": arm(paths, "summary_only")}, [query])
    articles = {a["id"]: a for a in FILLER + items}
    pooled = [a["id"] for a in evaluation.blind_pool(run, query, articles)]
    ranked = [result["id"] for result in run["rankings"]["summary_only"]["q"]]
    assert len(ranked) == 6 and len(pooled) == config.EVAL_DEPTH  # ten are returned, only the top five are judged
    assert pooled == [a["id"] for a in evaluation.blind_pool(run, query, articles)] and set(pooled) == set(ranked[:5]) and pooled != ranked[:5]


def test_human_corrections_survive_later_agent_passes(tmp_path):
    path = tmp_path / "judgments.jsonl"
    evaluation.record([{"query_id": "q1", "article_id": "a", "label": R}, {"query_id": "q1", "article_id": "b", "label": N}], "agent", path)
    evaluation.record([{"query_id": "q1", "article_id": "a", "label": N, "note": "off topic"}], "human", path)
    assert evaluation.record([{"query_id": "q1", "article_id": "a", "label": R}, {"query_id": "q1", "article_id": "b", "label": R}], "agent", path) == (1, 1)
    stored = evaluation.load_judgments(path)
    assert stored[("q1", "a")] == {"query_id": "q1", "article_id": "a", "label": N, "judge": "human", "note": "off topic"}
    assert (stored[("q1", "b")]["label"], stored[("q1", "b")]["judge"]) == (R, "agent")


# --- the agent benchmark ----------------------------------------------------------------------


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


def session(*tool_calls, answer=None, cost=0.02):
    """The event stream of one headless session: tool calls with their results, then the result."""
    events = []
    for number, (tool, arguments, returned, refused) in enumerate(tool_calls):
        events.append({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": f"t{number}", "name": f"mcp__newsearch__{tool}", "input": arguments}]}})
        events.append({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": f"t{number}", "is_error": refused, "content": [{"type": "text", "text": returned}]}]}})
    if answer is not None:
        events.append({"type": "result", "subtype": "success", "structured_output": answer, "total_cost_usd": cost, "duration_ms": 4200,
                       "modelUsage": {agentbench.AGENT_MODEL: {"inputTokens": 10, "cacheReadInputTokens": 500, "cacheCreationInputTokens": 90, "outputTokens": 70}, "another-model": {"inputTokens": 999, "outputTokens": 999}}})
    return [*events, {"type": "harness", "wall_s": 5.0, "failures": [] if answer is not None else ["timeout", "timeout"]}]


def test_an_agent_run_is_read_from_its_transcript_and_a_failed_run_is_not_an_answer():
    cards = json.dumps({"tokens_estimate": 700, "results": [{"id": "a", "keywords": ["walkout *", "port"]}]})
    run = agentbench.read_run(session(("search", {"query": "strike"}, cards, False), ("disclose", {"article_id": "a"}, json.dumps({"tokens_estimate": 250, "passages": ["text"]}), False),
                                      ("search", {"query": "more"}, "tool budget used", True), answer={"answer": "The strike ended.", "sources": ["a", "a", "b"], "found": True}))
    assert (run["answered"], run["tool_calls"], run["searches"], run["discloses"], run["refused_calls"], run["tokens_disclosed"], run["first_search"]) == (True, 2, 1, 1, 1, 950, "strike") and run["first_search_ids"] == ["a"]
    assert (run["search_queries"], run["searched_ids"], run["disclosed_ids"]) == (["strike"], ["a"], ["a"])  # the refused search showed nothing
    assert [agentbench.adds_words("port strike ends", search) for search in ("Strike, port!", "dockers strike", None)] == [False, True, None]  # the agent brought a word of its own
    assert (run["input_tokens"], run["output_tokens"], run["cost_usd"], run["latency_s"], run["sources"]) == (600, 70, 0.02, 4.2, ["a", "b"])  # the agent model only; sources deduplicated
    assert "walkout\"" in run["evidence"] and " *" not in run["evidence"] and "tool budget used" not in run["evidence"]  # nothing tells the judge which index matched

    failed = agentbench.read_run(session(("search", {"query": "x"}, cards, False)))
    assert (failed["answered"], failed["answer"], failed["cost_usd"], failed["failures"]) == (False, "", None, ["timeout", "timeout"])
    assert agentbench.judge(config.PATHS, {"id": "q", "query": "x", "intent": "y"}, failed)["answers_request"] == "no"  # graded without calling a model

    judgments = {("q", "a"): {"label": "relevant"}, ("q", "b"): {"label": "not_relevant"}}
    assert agentbench.cited("q", ["a", "b", "c"], judgments) == {"relevant": 1, "not_relevant": 1, "unjudged": 1, "cites_relevant": True}
    assert agentbench.cited("q", ["c"], judgments)["cites_relevant"] is None and agentbench.cited("q", ["b"], judgments)["cites_relevant"] is False  # unjudged is unknown, not irrelevant
    # Single step: the cards of the search the agent typed, against the same judgments. Unjudged cards count for nothing.
    assert agentbench.step("q", ["a", "b", "c"], judgments) == {"relevant_found": 1, "relevant_known": 1, "unjudged": 1, "recall": 1.0}
    assert agentbench.step("q", ["b"], judgments)["recall"] == 0.0 and agentbench.step("q", None, judgments)["recall"] == 0.0  # an agent that never searched found nothing
    assert agentbench.step("other", ["a"], judgments)["recall"] is None  # no relevant article is known: undetermined, not zero


def test_agent_arms_are_compared_on_the_same_queries_and_against_the_noise_floor():
    labels = ["summary_only", "plus_prose", agentbench.NOISE_ARM]
    graded = lambda answers, supported="yes", cites=True: {"answered": True, "grade": {"answers_request": answers, "supported": supported}, "cited": {"cites_relevant": cites, "relevant": int(bool(cites))}, "search_adds_words": True,
                                                            "first_search_judged": {"relevant_found": int(answers == "yes"), "relevant_known": 1, "unjudged": 2, "recall": float(answers == "yes")}, "tool_calls": 1, "searches": 1, "discloses": 0,
                                                            "refused_calls": 0, "tokens_disclosed": 100, "input_tokens": 1000, "output_tokens": 100, "cost_usd": 0.02, "latency_s": 4.0}
    rows = [{"id": "q1", "split": "dev", "kind": "keyword", "query": "one", "arms": {"summary_only": graded("no", "no_claims", None), "plus_prose": graded("yes"), agentbench.NOISE_ARM: graded("no", "no_claims", None)}},
            {"id": "q2", "split": "dev", "kind": "keyword", "query": "two", "arms": {"summary_only": graded("yes"), "plus_prose": graded("yes", "partly"), agentbench.NOISE_ARM: graded("partly")}},
            {"id": "q3", "split": "dev", "kind": "keyword", "query": "three", "arms": {"summary_only": graded("partly"), "plus_prose": graded("yes"), agentbench.NOISE_ARM: graded("partly")}}]
    summary = agentbench.summarize(rows, labels)
    assert [summary["arms"][label]["answer_score"] for label in labels] == [0.5, 1.0, 0.3333]
    assert (summary["delta_answer_score"]["plus_prose"]["points"], summary["delta_answer_score"]["plus_prose"]["better"], summary["delta_answer_score"]["plus_prose"]["worse"]) == (50.0, 2, 0)
    assert summary["delta_answer_score"][agentbench.NOISE_ARM]["points"] == -16.67  # the control against itself: what chance alone moves
    assert summary["queries_with_claims_in_every_arm"] == 2 and [summary["arms"][label]["supported_rate"] for label in labels] == [1.0, 0.5, 1.0]  # q1 is left out for every arm
    assert summary["queries_with_judged_citations"] == 2 and summary["arms"]["summary_only"]["answers_without_claims"] == 1

    assert [summary["arms"][label]["first_search_recall"] for label in labels] == [0.3333, 1.0, 0.0] and summary["arms"]["plus_prose"]["first_search_hits"] == 3 and summary["queries_with_known_relevant"] == 3
    assert summary["delta_first_search_recall"]["plus_prose"]["points"] == 66.67

    result = {"protocol": {"control": "summary_only", "noise_arm": agentbench.NOISE_ARM, "arms": labels}, "queries": rows, "summary": {"in_corpus": summary}}
    assert agentbench.better_than_control(result) == []  # three queries: the interval of a +50 pt difference still reaches zero
    intervals = {"plus_prose": [1.0, 9.0], "plus_keywords": [-2.0, 6.0], agentbench.NOISE_ARM: [0.5, 4.0]}
    decided = {"protocol": result["protocol"], "summary": {"in_corpus": {"delta_answer_score": {label: {"interval_points": interval} for label, interval in intervals.items()}}}}
    assert agentbench.better_than_control(decided) == ["plus_prose"]  # the whole interval above zero; the second control run never qualifies
    assert [(change["id"], change["differing"], change["control_stable"]) for change in agentbench.changed(result)] == [("q1", ["plus_prose"], True), ("q3", ["plus_prose"], True)]


# --- the follow-up benchmark -------------------------------------------------------------------


def test_a_followup_question_is_held_to_where_its_decisive_passage_is():
    """The follow-up measures what a body adds. A question counts only if code can show, word for
    word, that its evidence and the tracked name are in the body and not in the title or summary."""
    story = article("a", "Port strike ends", "Dockers return to work after a pay offer")
    body = "Dockers voted to end the strike. Marta Vidal, who chairs the Harbour Trust, said the offer of 6.5% was final."
    bodies = {"a": followup._flat(body), "b": followup._flat("Nothing about her here.")}
    draft = lambda **changes: {"usable": True, "question": "What is reported about Marta Vidal, who chairs a harbour trust?", "answer": "She said the offer was final.",
                               "evidence": "Marta Vidal, who chairs the Harbour Trust, said the offer of 6.5% was final", "anchor": "Marta Vidal", "reason": ""} | changes
    assert followup.check("screening", draft(), story, body, bodies) is None
    assert followup.check("screening", draft(question="What did Marta Vidal say about the port strike?"), story, body, bodies) == "the question names the story"
    assert followup.check("screening", draft(question="Who chairs the Harbour Trust?"), story, body, bodies) == "the question does not name the tracked entity"
    assert followup.check("screening", draft(anchor="Dockers"), story, body, bodies) == "anchor is also in the title or summary"
    assert followup.check("screening", draft(evidence="Marta Vidal said the offer was final"), story, body, bodies) == "evidence is not in the body, word for word"
    assert followup.check("screening", draft(), story, body, {name: followup._flat(body) for name in "abc"}) == "the tracked entity is in too many articles"
    assert followup.check("fact_check", draft(question="How large was the pay offer in the port strike?", anchor="6.5%"), story, body, bodies) is None  # naming the story is the point of this need
    assert followup.check("gist", draft(evidence="Dockers return to work"), story, body, bodies) is None and followup.check("gist", draft(), story, body, bodies) == "evidence is not in the title or summary"
    assert followup.check("screening", draft(usable=False), story, body, bodies) == "writer: nothing fits"


def test_the_followup_verdict_needs_every_criterion_and_keeps_its_runs_apart():
    delta = lambda points, low, high: {"points": points, "interval_points": [low, high]}
    stratum = lambda gain, noise, only, n=10: {"questions": n, "delta_answer_score": {"plus_prose": gain, agentbench.NOISE_ARM: noise}, "only_with_full_text": [f"q{i}" for i in range(only)]}
    engines = {"crosslang": {"plus_prose": {"p95_ms": 2.0}}}
    held = {"crosslang/screening": stratum(delta(40.0, 20.0, 60.0), delta(-5.0, -15.0, 5.0), 3), "crosslang/fact_check": stratum(delta(0.0, -10.0, 10.0), delta(0.0, 0.0, 0.0), 0)}
    assert followup.verdict(held, engines)["holds"]
    cases = {"size": held | {"crosslang/screening": stratum(delta(15.0, 5.0, 25.0), delta(0.0, 0.0, 0.0), 3)},
             "size, beyond chance": held | {"crosslang/screening": stratum(delta(30.0, -1.0, 60.0), delta(0.0, 0.0, 0.0), 3)},  # an interval that reaches zero
             "beyond chance": held | {"crosslang/screening": stratum(delta(40.0, 20.0, 60.0), delta(-25.0, -40.0, -5.0), 3)},  # the control differs from itself by more
             "unreachable otherwise": held | {"crosslang/screening": stratum(delta(40.0, 20.0, 60.0), delta(-5.0, -15.0, 5.0), 1)},
             "no harm on the control need": held | {"crosslang/fact_check": stratum(delta(-20.0, -40.0, 0.0), delta(0.0, 0.0, 0.0), 0)}}
    failed = lambda strata, measured: ", ".join(item["name"] for item in followup.verdict(strata, measured)["checks"] if not item["passed"])
    assert {label: failed(strata, engines) for label, strata in cases.items()} == {label: label for label in cases}
    assert failed({"crosslang/screening": held["crosslang/screening"]}, engines) == "no harm on the control need"  # not run is not a pass
    assert failed(held, {"crosslang": {"plus_prose": {"p95_ms": followup.WIN.engine_p95_ceiling_ms + 1}}}) == failed(held, {}) == "affordable at query time"
    # The same-language control reads the original snapshot and writes nothing next to the original benchmark's runs.
    control = followup.CORPORA["news"].paths
    assert control.articles == config.Paths(config.ROOT).articles and control.agent_runs != config.Paths(config.ROOT).agent_runs and control.agent_runs.is_relative_to(config.ROOT / "followup")


# --- API contract -----------------------------------------------------------------------------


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


# --- shipped data -----------------------------------------------------------------------------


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



def test_shipped_snapshot_is_canonical_and_everything_derived_points_at_it():
    snapshot_id, articles = snapshot.load(config.PATHS.articles)
    manifest = json.loads(config.PATHS.manifest.read_text())
    assert manifest["snapshot_id"] == snapshot_id and manifest["article_count"] == len(articles)
    assert snapshot.serialize(articles) == config.PATHS.articles.read_bytes()  # sorted, canonical, no duplicate id
    assert all(a["id"] == ingest.article_id(a["url"]) and a["url"] == ingest.canonical_url(a["url"]) for a in articles)
    known = {a["id"] for a in articles}
    queries = {q["id"] for q in evaluation.load_queries(config.PATHS.queries)}
    for (query_id, article_id), row in evaluation.load_judgments(config.PATHS.judgments).items():
        assert query_id in queries and article_id in known and row["judge"] in ("agent", "human")
    assert set(snapshot.load_by_id(config.PATHS.crawl)) == known and set(snapshot.load_by_id(config.PATHS.keywords)) == known


def test_the_control_arm_reproduces_the_shipped_baseline_exactly():
    """Zero differences: adding the pipeline must not move a single rank or score of the
    title + summary ranking recorded before the change (tests/golden_control.json)."""
    golden = json.loads((config.ROOT / "tests" / "golden_control.json").read_text())
    idx = arm(config.PATHS, "summary_only")
    assert idx.snapshot_id == golden["snapshot_id"]
    for query, expected in golden["queries"].items():
        assert [[hit.id, hit.score] for hit in retrieval.search(idx, query, CONTROL, 5).hits] == expected, query
