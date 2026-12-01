"""The engine: ranking, the indexing stages, disclosure and index files. Each test names the
decision it protects. Corpora are built in a temp directory; the last section reads the shipped snapshot.
"""

import hashlib
import json
import shutil
import sqlite3
import subprocess
import threading

import pytest
from conftest import CONTROL, PROSE, KEYWORDS, ARMS, ids, FAST_CRAWL, FILLER, arm, article, fake_ollama, site

from newsearch import config
from newsearch.engine import disclosure, index, indexer, ingest, retrieval, snapshot
from newsearch.benchmarks import evaluation, tuning


# --- ranking --------------------------------------------------------------------------------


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


# --- user input is free text ----------------------------------------------------------------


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


# --- stage 1: feeds -------------------------------------------------------------------------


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


# --- stages 2 to 4 run in the Rust indexer --------------------------------------------------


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


# --- stage 7: disclosure --------------------------------------------------------------------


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


# --- index files ----------------------------------------------------------------------------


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


# --- shipped data ---------------------------------------------------------------------------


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
