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
from conftest import CONTROL, PROSE, KEYWORDS, ARMS, ids, FAST_CRAWL, FILLER, arm, archive, article, fake_ollama, news_page, newsroom, read_vectors, site, warc

from newsearch import config
from newsearch.engine import catalog, disclosure, harvest, index, indexer, ingest, live, pipeline, retrieval, snapshot
from newsearch.benchmarks import evaluation, tuning


def test_a_corpus_can_use_its_own_feed_list(tmp_path):
    assert ingest.corpus_feeds(tmp_path) == ingest.FEEDS
    url = "https://wire.example/news.xml"
    (tmp_path / "feeds.opml").write_text(f'<opml><body><outline><outline text="Wire" xmlUrl="{url}"/></outline></body></opml>')
    assert ingest.corpus_feeds(tmp_path) == (ingest.Feed(ingest.article_id(url), "Wire", url),)
    feed = {"key": "wire", "source": "Wire", "url": url}
    (tmp_path / "feeds.json").write_text(json.dumps([feed]))
    with pytest.raises(ValueError, match="choose one"):
        ingest.corpus_feeds(tmp_path)
    (tmp_path / "feeds.opml").unlink()
    assert ingest.corpus_feeds(tmp_path) == (ingest.Feed(**feed),)
    (tmp_path / "feeds.json").write_text(json.dumps([feed, feed]))
    with pytest.raises(ValueError, match="duplicate feed"):
        ingest.corpus_feeds(tmp_path)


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


def test_search_as_you_type_matches_the_word_being_typed_and_changes_nothing_else(corpus):
    """A search box that asks at every keystroke sends half a word. `live` matches it as a
    beginning of word; a finished query is ranked exactly as without it, and nothing outside
    `live` moves, so the benchmark and the golden ranks never see this."""
    paths = corpus(FILLER + [article("u1", "Ukraine talks resume", "Negotiators met again"), article("u2", "Grain deal", "Ukrainian exports rise"),
                             article("plan", "The plan is approved", "A budget plan"), article("planet", "A new planet", "Astronomers found a planet far away")])
    idx = arm(paths, "summary_only")
    assert retrieval.search(idx, "ukrai", CONTROL, 5).hits == []  # half a word is not a word
    typed = retrieval.search(idx, "ukrai", CONTROL, 5, live=True)
    assert (typed.live, typed.prefix, sorted(hit.id for hit in typed.hits)) == (True, "ukrai", ["u1", "u2"])
    assert typed.hits[0].title_matches or typed.hits[0].summary_matches  # the matched beginning is highlighted like any match

    # Until the caller types past it, a word is a beginning of word: "plan" may still become "planet".
    assert ids(idx, "plan", CONTROL) == ["plan"]
    assert sorted(hit.id for hit in retrieval.search(idx, "plan", CONTROL, 5, live=True).hits) == ["plan", "planet"]
    assert [hit.id for hit in retrieval.search(idx, "plan ", CONTROL, 5, live=True).hits] == ["plan"]

    # No unfinished word: after a space, under the minimum length, in a written request.
    assert [retrieval.live_prefix(q) for q in ("ukrai ", "ukraine.", "u", "", "?!", "grain deal ukr", "Café ÉMI")] == [None, None, None, None, None, "ukr", "émi"]
    assert retrieval.live_prefix(" ".join(["word"] * (config.REQUEST_MIN_WORDS - 1))) == "word" and retrieval.live_prefix(" ".join(["word"] * config.REQUEST_MIN_WORDS)) is None
    assert config.LIVE_PREFIX_MIN_CHARS == 2

    # A finished query: same articles, same scores, with or without `live`.
    ranked = lambda **options: [(hit.id, hit.score) for hit in retrieval.search(idx, "budget plan ", CONTROL, 5, **options).hits]
    assert ranked(live=True) == ranked() and retrieval.search(idx, "budget plan ", CONTROL, 5, live=True).prefix is None
    assert retrieval.match_expression(["a", "b"]) == '"a" OR "b"' and retrieval.match_expression(["a", "b"], "b") == '"a" OR "b"*' and retrieval.match_expression(["b", "a"], "b") == '"a" OR "b"*'


def test_the_query_inspector_takes_a_score_apart_without_touching_the_search(corpus):
    """`explain` is for a person reading how the index answered. The parts it gives add up to
    the score the search returned, it says which column each term was found in, and beyond its
    bounds it says how much it left unexplained."""
    paths = corpus(FILLER + [article("u", "Ukraine talks resume", "Negotiators met in Kyiv"), article("e", "Election results in Ukraine", "Votes counted"), article("k", "Kyiv elects a mayor", "A local election")],
                   bodies={"u": ["The talks concern the election calendar."], "e": ["Counting went on overnight."], "k": ["Turnout was high in Kyiv."]})
    idx = arm(paths, "plus_prose")
    searched = retrieval.search(idx, "ukraine elections", PROSE, 5)
    found = retrieval.explain(idx, "ukraine elections", PROSE, 5)
    assert [(hit["id"], hit["score"]) for hit in found["hits"]] == [(hit.id, hit.score) for hit in searched.hits]  # the same search
    assert found["expression"] == '"ukraine" OR "elections"' and [(t["term"], t["docs"]) for t in found["terms"]] == [("ukraine", 2), ("elections", 3)]  # "elections" counts every form of "elect"
    for hit in found["hits"]:
        assert abs(sum(part["score"] for part in hit["parts"]) - hit["score"]) < 1e-9 and abs(hit["rest"]) < 1e-9
    by_id = {hit["id"]: {part["term"]: part["columns"] for part in hit["parts"]} for hit in found["hits"]}
    assert by_id["u"] == {"ukraine": ["title"], "elections": ["body"]} and by_id["k"] == {"elections": ["title", "summary"]} and by_id["e"]["elections"] == ["title"]

    typed = retrieval.explain(idx, "kyiv elec", PROSE, 5, live=True)
    assert typed["prefix"] == "elec" and typed["expression"] == '"kyiv" OR "elec"*' and typed["terms"][-1] == {"term": "elec", "prefix": True, "docs": 3, "share": 3 / 23}
    assert all(abs(hit["rest"]) < 1e-9 for hit in typed["hits"])

    many = " ".join(f"w{i}" for i in range(config.EXPLAIN_MAX_TERMS)) + " ukraine"  # one term too many: counted, and its part is the rest
    bounded = retrieval.explain(idx, many, PROSE, 5)
    assert (bounded["terms_total"], bounded["terms_explained"]) == (config.EXPLAIN_MAX_TERMS + 1, config.EXPLAIN_MAX_TERMS) and all(hit["rest"] < 0 and hit["parts"] == [] for hit in bounded["hits"])
    request = "I need recent news coverage of the election in Ukraine for a briefing this week, please. Exclude celebrity gossip and avoid anything about football entirely."
    focused = retrieval.explain(idx, request, PROSE, 5)
    assert focused["focused"] and {"gossip", "football", "news", "please"} <= set(focused["left_out"]) and "ukraine" not in focused["left_out"]
    assert retrieval.explain(idx, "?!", PROSE, 5)["hits"] == [] and retrieval.explain(idx, "zebra", PROSE, 5)["terms"] == [{"term": "zebra", "prefix": False, "docs": 0, "share": 0.0}]
    assert len(retrieval.explain(idx, "election", PROSE, config.MAX_LIMIT)["hits"]) <= config.EXPLAIN_MAX_HITS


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
        # The timeout and the robots-held article are considered again; only the first is requested.
        assert (again["considered_this_run"], again["requested_this_run"]) == (2, 1) and [p for p in seen if p != "/robots.txt"] == ["/slow", "/slow"]
        assert fetch_log(paths)["private"]["reason"] == "Disallow: /private"
        host = snapshot.load_hosts(paths.robots)[base]
        assert (host["outcome"], host["group"], host["rules"], host["articles"], host["not_requested"]) == ("rules", ["*"], 1, 6, {"private": "Disallow: /private"})

    pruned = indexer.prune(paths)  # stage 3 on what stage 2 cached: one article has prose, the rest keep their status
    rows = snapshot.load_by_id(paths.crawl)
    assert pruned["with_body"] == 1 and rows["ok"]["layer"] == "semantic" and rows["ok"]["words"] > 50 and rows["refused"]["body_sha"] is None
    assert disclosure.read_blocks(paths, "ok")[0]["text"].startswith("Enough words to be paragraph 0")


def test_an_unreadable_robots_txt_is_not_a_refusal_and_is_read_again(paths):
    """A robots.txt that cannot be read means nothing is requested (RFC 9309), and that is all it
    means: the record says the file was unreadable, not that the publisher forbids the page, and
    the next crawl asks again. A host that answers 404 has no rules at all."""
    seen: list[str] = []
    answer = {"robots": 503}
    with site({"/a": PAGE, "/b": PAGE}, robots=lambda: answer["robots"], seen=seen) as base:
        snapshot.write_atomic(paths.articles, snapshot.serialize([article(n, n, url=f"{base}/{n}") for n in ("a", "b")]))
        report = indexer.crawl(paths, **FAST_CRAWL)
        assert report["statuses"] == {"robots": 2} and (report["considered_this_run"], report["requested_this_run"]) == (2, 0)
        assert [p for p in seen if p != "/robots.txt"] == [] and seen.count("/robots.txt") == 2  # one retry on a 5xx, no page asked
        host = snapshot.load_hosts(paths.robots)[base]
        assert (host["outcome"], host["error"], host["http_status"]) == ("unreachable", "HTTP 503", 503)
        assert host["not_requested"] == {"a": "robots.txt unreadable: HTTP 503", "b": "robots.txt unreadable: HTTP 503"}

        indexer.prune(paths)
        row = snapshot.load_by_id(paths.crawl)["a"]  # the committed row keeps its shape: the reason lives in the host's line
        assert row == {"id": "a", "status": "robots", "http_status": None, "bytes": 0, "layer": None, "words": 0, "truncated": False, "body_sha": None}
        with pytest.raises(disclosure.BodyUnavailable, match=r"not requested because of the publisher's robots.txt \(robots.txt unreadable: HTTP 503\)"):
            disclosure.load_body(paths, "a")

        answer["robots"] = 429  # too many requests is the host holding us off, not a missing file
        assert indexer.crawl(paths, **FAST_CRAWL)["statuses"] == {"robots": 2}
        assert snapshot.load_hosts(paths.robots)[base]["error"] == "HTTP 429"

        answer["robots"] = "User-agent: *\nDisallow: /b"  # the file is readable again: it is applied, rule by rule
        assert indexer.crawl(paths, **FAST_CRAWL)["statuses"] == {"ok": 1, "robots": 1}
        assert snapshot.load_hosts(paths.robots)[base]["not_requested"] == {"b": "Disallow: /b"}
        with pytest.raises(disclosure.BodyUnavailable, match=r"\(Disallow: /b\)"):
            disclosure.load_body(paths, "b")

        answer["robots"] = 404  # no robots.txt: nothing is restricted
        assert indexer.crawl(paths, **FAST_CRAWL)["statuses"] == {"ok": 2}
        host = snapshot.load_hosts(paths.robots)[base]
        assert (host["outcome"], host["not_requested"]) == ("no_file", {})


def test_robots_command_reads_every_host_and_touches_nothing_else(paths):
    """`newsearch robots` is how a corpus crawled earlier learns what each robots.txt says: one
    request per host, and neither the crawl log nor crawl.jsonl (which pins an index) is written."""
    seen: list[str] = []
    with site({"/a": PAGE}, robots="User-agent: bingbot\nSitemap: /map.xml\n\nUser-agent: *\nCrawl-delay: 2\n\nDisallow: /private\n", seen=seen) as base:
        snapshot.write_atomic(paths.articles, snapshot.serialize([article("a", "a", url=f"{base}/a"), article("p", "p", url=f"{base}/private/p")]))
        report = indexer.robots(paths, timeout_ms=FAST_CRAWL["timeout_ms"], total_timeout_ms=FAST_CRAWL["total_timeout_ms"])
        assert seen == ["/robots.txt"] and not paths.pages.exists() and not paths.crawl.exists()
        assert (report["hosts"], report["outcomes"], report["articles_not_requested"]) == (1, {"rules": 1}, 1)
        host = snapshot.load_hosts(paths.robots)[base]
        assert (host["group"], host["rules"], host["crawl_delay_s"], host["not_requested"]) == (["*"], 1, 2.0, {"p": "Disallow: /private"})
        before = paths.robots.read_bytes()
        indexer.robots(paths, timeout_ms=FAST_CRAWL["timeout_ms"], total_timeout_ms=FAST_CRAWL["total_timeout_ms"])
        assert paths.robots.read_bytes() == before  # no timestamp: the same answers are the same bytes

        verdict = indexer.robots(paths, url=f"{base}/private/x", timeout_ms=FAST_CRAWL["timeout_ms"], total_timeout_ms=FAST_CRAWL["total_timeout_ms"])
        assert (verdict["allowed"], verdict["reason"], verdict["path"]) == (False, "Disallow: /private", "/private/x")
        assert indexer.robots(paths, url=f"{base}/a", timeout_ms=FAST_CRAWL["timeout_ms"], total_timeout_ms=FAST_CRAWL["total_timeout_ms"])["allowed"] is True


def test_a_crawl_status_this_reader_does_not_know_is_an_answer_not_a_crash(corpus):
    paths = corpus([article("x", "a title", "a summary")])
    paths.crawl.write_text(json.dumps({"id": "x", "status": "from_a_newer_indexer", "http_status": None, "bytes": 0, "layer": None, "words": 0, "truncated": False, "body_sha": None}) + "\n")
    with pytest.raises(disclosure.BodyUnavailable, match="crawl status: from_a_newer_indexer"):
        disclosure.load_body(paths, "x")
    paths.crawl.write_text(json.dumps({"id": "x", "status": "robots", "http_status": None, "bytes": 0, "layer": None, "words": 0, "truncated": False, "body_sha": None}) + "\n")
    with pytest.raises(disclosure.BodyUnavailable, match=r"robots.txt$"):  # no host line on this machine: say only what is known
        disclosure.load_body(paths, "x")


def test_a_host_that_keeps_timing_out_is_dropped_for_the_run(paths):
    seen: list[str] = []
    with site({f"/s{i}": "slow" for i in range(8)}, seen=seen) as base:
        snapshot.write_atomic(paths.articles, snapshot.serialize([article(f"s{i}", "t", url=f"{base}/s{i}") for i in range(8)]))
        indexer.crawl(paths, **FAST_CRAWL)
    assert len([p for p in seen if p != "/robots.txt"]) == 3 * 2  # HOST_GIVE_UP_AFTER x ATTEMPTS, then the host is skipped
    assert {row["status"] for row in fetch_log(paths).values()} == {"timeout"}


def test_a_host_that_drips_its_answer_cannot_hold_the_crawl(paths):
    """A publisher that sends its response one byte at a time passes every per-read timeout.
    The deadline is on the whole request, headers included, for a page and for robots.txt alike."""
    import time

    with site({"/a": "drip", "/b": "drip"}) as base:
        snapshot.write_atomic(paths.articles, snapshot.serialize([article(n, n, url=f"{base}/{n}") for n in ("a", "b")]))
        started = time.perf_counter()
        report = indexer.crawl(paths, **FAST_CRAWL)
        assert report["statuses"] == {"timeout": 2} and time.perf_counter() - started < 2.5  # two articles, two attempts each, 0.3 s per attempt: not the seconds the host would take
    with site({"/a": PAGE}, robots=lambda: time.sleep(1.0) or "User-agent: *\nAllow: /") as base:  # a robots.txt that never arrives in time is unreadable, not a refusal
        snapshot.write_atomic(paths.articles, snapshot.serialize([article("a", "a", url=f"{base}/a")]))
        assert indexer.crawl(paths, **FAST_CRAWL)["statuses"] == {"robots": 1}
        assert snapshot.load_hosts(paths.robots)[base]["not_requested"] == {"a": "robots.txt unreadable: timeout"}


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


# --- a corpus that refreshes itself ---------------------------------------------------------


DAY = 86400


def wire(base: str) -> tuple[ingest.Feed, ...]:
    return (ingest.Feed("wire", "Test Wire", f"{base}/feed.xml"),)


def test_a_refresh_never_touches_a_benchmark_corpus(paths):
    """The repository's snapshot is what the judgments, the golden ranks and the paid runs were
    made on. `tick` rewrites a snapshot: it refuses that one, and any corpus that has judgments."""
    for root in (config.PATHS, config.Paths(config.ROOT / "followup" / "crosslang")):
        with pytest.raises(live.LiveRootRefused, match="benchmark corpus"):
            live.tick(root, slow=False)
    paths.judgments.parent.mkdir(parents=True)
    paths.judgments.write_text("")
    with pytest.raises(live.LiveRootRefused):
        live.watch(paths, ticks=1, interval_s=900, slow_every=1)
    for bad in (dict(ticks=0, interval_s=900, slow_every=1), dict(ticks=live.WATCH_MAX_TICKS + 1, interval_s=900, slow_every=1), dict(ticks=1, interval_s=5, slow_every=1), dict(ticks=1, interval_s=900, slow_every=0)):
        with pytest.raises(ValueError):
            live.watch(config.Paths(paths.root / "elsewhere"), **bad)


def test_a_corpus_refreshes_at_two_speeds_and_stays_bounded(paths, monkeypatch):
    """Feeds every tick, the crawl on slow ticks. A feed with nothing new is not an error, a
    failed tick leaves what is served alone, and articles, caches and the log are all bounded."""
    now = 1_800_000_000.0
    items = [{"slug": "strike", "title": "Port strike enters second week", "summary": "Dock workers extend their action", "published": now - 2 * DAY},
             {"slug": "budget", "title": "Budget talks stall", "summary": "Ministers reopen the budget", "published": now - DAY},
             {"slug": "undated", "title": "An item without a date", "summary": "It could never age out", "published": None},
             {"slug": "old", "title": "Forty days ago", "summary": "Past the retention window", "published": now - 40 * DAY}]
    seen: list = []
    with newsroom(items, seen) as base:
        tick = lambda **options: live.tick(paths, feeds=wire(base), crawl_options=FAST_CRAWL, now=now, **options)

        first = tick(slow=True)
        assert first["error"] is None and (first["added"], first["articles"], first["with_text"], first["generation"]) == (2, 2, 2, 1)
        assert first["left_out"] == {"undated": 1, "older_than_days": 1, "over_max_articles": 0} and first["crawl"]["statuses"] == {"ok": 2}
        assert first["arms"] == ["plus_prose", "summary_only"] and first["map"]["remade"] and first["map"]["clusters"] == 1
        pointer = live.read_pointer(paths)
        assert pointer["snapshot_id"] == first["snapshot_id"] == snapshot.load(paths.articles)[0] and set(pointer["arms"]) == {"summary_only", "plus_prose"} and "newsearch enrich" in pointer["unavailable"]["plus_keywords"]

        again = tick(slow=False)  # the publisher answers 304: nothing is rewritten, nothing is rebuilt
        assert again["error"] is None and again["unchanged"] and again["feeds"] == {"read": 0, "not_modified": 1, "failed": []} and "generation" not in again
        assert seen[-1][0] == "/feed.xml" and seen[-1][1] is not None and live.read_pointer(paths) == pointer

        items.append({"slug": "storm", "title": "Storm warning issued for the coast", "summary": "Winds of 90mph", "published": now})
        fast = tick(slow=False)  # searchable and on the map at once; its text comes with the next slow tick
        assert (fast["added"], fast["articles"], fast["with_text"], fast["generation"]) == (1, 3, 2, 2) and "crawl" not in fast
        assert fast["map"]["assigned"] == 1 and not fast["map"]["remade"] and fast["arms"] == ["plus_prose", "summary_only"]
        assert ids(arm(paths, "summary_only"), "storm warning", CONTROL) == [ingest.article_id(f"{base}/storm")]
        assert snapshot.load_by_id(paths.crawl)[ingest.article_id(f"{base}/storm")]["status"] == "not_crawled"
        slow = tick(slow=True)
        assert slow["with_text"] == 3 and slow["crawl"]["requested"] == 1 and slow["generation"] == 3  # only the new article is fetched

        # Retention: beyond the cap the oldest goes, with its page, its text and its crawl record.
        strike = ingest.article_id(f"{base}/strike")
        capped = tick(slow=False, retention=ingest.Retention(days=30, max_articles=2))
        assert (capped["removed"], capped["articles"], capped["left_out"]["over_max_articles"], capped["cache_files_dropped"]) == (1, 2, 1, 2)
        assert not (paths.pages / f"{strike}.html.gz").exists() and strike not in json.loads((paths.pages / "_fetch.json").read_text()) and strike not in snapshot.load_by_id(paths.map_points)
        assert len(list(paths.index.glob("news-*.sqlite"))) <= 2 * live.GENERATIONS_KEPT  # two arms, the current files and the ones before

    served = live.read_pointer(paths)
    down = live.tick(paths, slow=False, feeds=wire(base), now=now)  # the publisher is gone
    assert "no feed could be read" in down["error"] and live.read_pointer(paths) == served

    monkeypatch.setattr(live, "RUNS_MAX_LINES", 3)
    live.tick(paths, slow=False, feeds=wire(base), now=now)
    assert len(live.runs(paths)) == 3 and live.runs(paths)[-1]["error"]  # the log of ticks is bounded, the last ones kept


# --- a corpus from an archive ---------------------------------------------------------------


HTML = "text/html; charset=utf-8"


def test_a_corpus_is_harvested_from_an_archive_and_every_refusal_is_counted(paths):
    """Pages somebody else crawled become a corpus the other stages read as any other. A page
    that is not an article, is too short, is a copy of a story already kept, or is one too many
    from its site is left out, and the report says how many of each."""
    story = news_page("Port strike enters its second week", "strike")
    copy = news_page("Dock strike: week two", "strike", extra="<p>From our partner agency, republished here with permission for our readers.</p>")
    first = warc([
        ("https://Paper.example/world/port-strike/?utm_source=rss&id=7#top", 200, HTML, story),
        ("https://other.example/wire/strike", 200, HTML, copy),  # the same text under another headline: one story
        ("https://paper.example/world", 200, HTML, news_page("World news", "section", kind=None, published=None)),  # a section page
        ("https://paper.example/brief", 200, HTML, news_page("A brief", "brief", words=40)),
        ("https://paper.example/gone", 404, HTML, b"<html></html>"),
        ("https://old.example/latin", 200, "text/html; charset=iso-8859-1", news_page("Old encoding", "latin")),
        ("https://journal.example/monde/budget", 200, HTML, news_page("Le budget est adopt\u00e9", "budget", lang="fr-FR", published="2026-01-01T00:30:00+05:30")),
        ("https://journal.example/monde/chess", 200, HTML, news_page("Chess final", "chess", lang="fr", published=None)),  # an article by its type, dated by when it was fetched
        ("https://journal.example/monde/storm", 200, HTML, news_page("Storm warning", "storm", lang="fr")),  # the third from one site, with two allowed
    ])
    second = warc([("https://paper.example/world/vote", 200, HTML, news_page("Vote called for spring", "vote")), ("https://paper.example/world/port-strike?fbclid=abc&id=7", 200, HTML, story)])
    with archive({"CC-NEWS-20261101000000-00001.warc.gz": first, "CC-NEWS-20261116000000-00002.warc.gz": second}) as base:
        run = lambda **options: harvest.run(paths, ["2026/11"], base_url=base, workers=2, max_per_host=2, **options)
        report = run(max_warcs=1, target=100)
        assert report["refused"] == {"copy_of_a_kept_story": 1, "host_full": 1, "not_200": 1, "not_article": 1, "not_utf8": 1, "too_short": 1}
        assert (report["articles"], report["responses"], report["files"]["read_this_run"], report["files"]["listed"]) == (3, 9, 1, 2)
        assert report["coverage"]["by_language"] == {"en": 1, "fr": 2} and report["coverage"]["hosts"] == 2 and report["coverage"]["copies_folded"] == 1

        _, articles = snapshot.load(paths.articles)
        strike = ingest.article_id(ingest.canonical_url("https://Paper.example/world/port-strike/?utm_source=rss&id=7#top"))  # the id the feed reader would have given it
        by_id = {a["id"]: a for a in articles}
        assert by_id[strike] == {"id": strike, "url": "https://paper.example/world/port-strike?id=7", "source": "The Strike Post", "feeds": ["cc-news"],
                                 "title": "Port strike enters its second week", "summary": "About Port strike enters its second week", "published_at": "2026-11-16T12:30:00Z"}
        assert snapshot.serialize(articles) == paths.articles.read_bytes()  # the snapshot's canonical form, byte for byte
        meta = snapshot.load_by_id(paths.article_meta)
        assert (meta[strike]["language"], meta[strike]["copies"], meta[strike]["record"], meta[strike]["warc"].endswith("00001.warc.gz")) == ("en", 1, "<urn:uuid:0000>", True)
        dated = {a["title"]: (a["published_at"], meta[a["id"]]["date_from"]) for a in articles}
        assert dated["Le budget est adopt\u00e9"] == ("2025-12-31T19:00:00Z", "page") and dated["Chess final"] == ("2026-11-16T12:35:57Z", "crawl")

        # The other stages read it as any corpus: the text is where the crawl line says, and searchable.
        assert ids(arm(paths, "plus_prose"), "strike120", PROSE) == [strike] and ids(arm(paths, "summary_only"), "budget", CONTROL) != []
        assert disclosure.load_body(paths, strike)[0]["heading"] == "Port strike enters its second week" and catalog.get(paths, "meta", strike)["language"] == "en"
        stats = pipeline.stats(paths)
        assert stats["languages"] == {"fr": 2, "en": 1} and stats["harvest"] == {"files_read": 1, "pages_seen": 9, "refused": report["refused"]} and stats["publishers_total"] == 3  # a publisher is a name on a site: the test's pages each sign with their own
        assert stats["articles"] + sum(stats["harvest"]["refused"].values()) == stats["harvest"]["pages_seen"]  # every page seen is accounted for, once

        again = run(max_warcs=2, target=100)  # resumed: only the file not read yet; the same URL under another tracking parameter is the same article
        assert (again["files"]["read_this_run"], again["admitted_this_run"], again["articles"], again["refused"]["same_url"]) == (1, 1, 4, 1)
        before = paths.articles.read_bytes()
        nothing = run(max_warcs=2, target=100)
        assert (nothing["files"]["read_this_run"], nothing["admitted_this_run"]) == (0, 0) and paths.articles.read_bytes() == before

        small = config.Paths(paths.root / "small")
        capped = harvest.run(small, ["2026/11"], base_url=base, max_warcs=2, target=1, workers=1)
        assert (capped["articles"], capped["target_reached"], capped["refused"]["over_target"] >= 1, capped["files"]["read_this_run"]) == (1, True, True, 1)  # the second file is not even downloaded
    with pytest.raises(live.LiveRootRefused):
        harvest.run(config.PATHS, ["2026/11"])
    with archive({"CC-NEWS-20261101000000-00001.warc.gz": first[: len(first) // 2]}) as base:  # a file cut short: nothing of it is kept, and the run says which
        cut = harvest.run(config.Paths(paths.root / "cut"), ["2026/11"], base_url=base, max_warcs=1, target=5)
        assert (cut["articles"], len(cut["files"]["failed_this_run"]), cut["files"]["read_this_run"]) == (0, 1, 0)


# --- the topic map --------------------------------------------------------------------------


TOPICS = {"strike": "Port strike enters its second week as dockers extend the strike", "budget": "Budget talks stall as ministers reopen the budget",
          "storm": "Storm warning issued as the storm nears the coast", "chess": "Chess title decided after the longest chess final"}


def mapped(paths, source="lexical", **options):
    indexer.embed(paths, source, **options)
    return indexer.topic_map(paths, source)


def test_the_topic_map_groups_articles_and_is_the_same_every_time(corpus):
    """Vectors, clusters and positions come from the indexer, with a fixed seed: the same corpus
    always gives the same map, byte for byte. Every article is placed inside the unit square."""
    articles = [article(f"{topic}{i}", f"{title} ({i})", f"More on the {topic}") for topic, title in TOPICS.items() for i in range(6)]
    paths = corpus(articles)
    report = mapped(paths)
    points, meta = snapshot.load_by_id(paths.map_points), json.loads(paths.map_meta.read_text())
    assert (report["articles"], report["clusters"], report["without_vector"], report["kmeans_converged"], report["discs_separated"]) == (24, 6, 0, True, True)  # 24 articles / 4 per cluster at least
    assert set(points) == {a["id"] for a in articles} and all(0 <= p["x"] <= 1 and 0 <= p["y"] <= 1 for p in points.values())
    for topic in TOPICS:  # articles on one subject share a cluster
        assert len({points[f"{topic}{i}"]["cluster"] for i in range(6)}) <= 2, topic
    assert meta["source"] == "lexical" and meta["snapshot_id"] == snapshot.load(paths.articles)[0] and sum(c["size"] for c in meta["clusters"]) == 24
    assert [c["size"] for c in meta["clusters"]] == sorted((c["size"] for c in meta["clusters"]), reverse=True)  # numbered by size, not by the order they were found in
    assert any(topic in cluster["label"] for cluster in meta["clusters"] for topic in TOPICS)

    from newsearch.engine import topicmap

    loaded = topicmap.load(paths)
    whole, some = topicmap.overview(loaded), topicmap.overview(loaded, max_points=5)
    assert (len(whole["points"]), whole["truncated"]) == (24, False) and (len(some["points"]), some["points_total"], some["truncated"]) == (5, 24, True)  # a bound on what is drawn, said in the answer
    assert sum(cluster["size"] for cluster in some["clusters"]) == 24 and some["coverage"] == whole["coverage"]  # counts are of the corpus, not of the sample
    assert whole["coverage"]["publishers"] == [{"source": "Test Wire", "articles": 24, "by_topic": [cluster["size"] for cluster in whole["clusters"]]}]

    # One topic opened: its heart, its edge, what it is next to; bounded like the rest.
    opened = topicmap.topic(loaded, 0)
    size = whole["clusters"][0]["size"]
    assert (opened["points_total"], len(opened["points"]), opened["truncated"]) == (size, size, False) and len(opened["central"]) == min(size, 10)
    assert [point["similarity"] for point in opened["points"]] == sorted((point["similarity"] for point in opened["points"]), reverse=True)
    assert opened["central"][0]["title"] and opened["cohesion"]["lowest"] <= opened["cohesion"]["mean"] <= 1 and len(opened["nearest"]) == 3 and "label" in opened["nearest"][0]
    assert not set(point["id"] for point in opened["edge"]) & set(point["id"] for point in opened["central"])
    assert len(topicmap.topic(loaded, 0, max_points=2)["points"]) == 2 and topicmap.topic(loaded, 99) is None

    before = (paths.map_points.read_bytes(), paths.map_meta.read_bytes())
    again = indexer.embed(paths, "lexical")
    assert (again["embedded_this_run"], again["reused_from_cache"]) == (0, 24)  # cached per article and source
    assert indexer.topic_map(paths, "lexical")["map_id"] == report["map_id"] and (paths.map_points.read_bytes(), paths.map_meta.read_bytes()) == before


def test_a_large_topic_is_cut_into_sub_topics_and_a_new_article_joins_one(corpus):
    """A topic too large to read at once is divided again, the same way and as reproducibly.
    The many distinct articles each take a topic; the 170 on one story share one, large enough to divide."""
    story = [article(f"s{i:03d}", f"Port strike enters another week as dockers hold out, update {i}", "More on the port strike") for i in range(170)]
    distinct = ("chess opera glacier volcano tariff vaccine satellite orchestra marathon harvest lottery museum bakery dolphin eclipse fjord galaxy hormone igloo jungle kettle lagoon "
                "mosque nectar oyster pyramid quartz rhubarb saffron tundra umbrella walrus").split()
    others = [article(f"o{i:02d}", f"{word} {word} {word}", f"{word} {word}") for i, word in enumerate(distinct)]
    paths = corpus(story + others)
    report = mapped(paths)
    meta, points = json.loads(paths.map_meta.read_text()), snapshot.load_by_id(paths.map_points)
    big = meta["clusters"][0]
    assert report["clusters"] == 24 and big["size"] >= 80 and 2 <= len(big["subtopics"]) <= 12 and sum(sub["size"] for sub in big["subtopics"]) == big["size"]
    assert [sub["size"] for sub in big["subtopics"]] == sorted((sub["size"] for sub in big["subtopics"]), reverse=True)
    inside = [point for point in points.values() if point["cluster"] == 0]
    assert all(point["sub"] is not None for point in inside) and all(point["sub"] is None for point in points.values() if point["cluster"] != 0 and meta["clusters"][point["cluster"]]["subtopics"] == [])
    assert len(big["central"]) == 10 and len(big["edge"]) == 10 and big["words"][0][0] in ("port", "strike", "week", "enters", "another", "dockers", "hold", "update")
    before = paths.map_points.read_bytes()
    assert indexer.topic_map(paths, "lexical")["map_id"] == report["map_id"] and paths.map_points.read_bytes() == before

    snapshot.write_atomic(paths.articles, snapshot.serialize(story + others + [article("late", "Port strike enters another week as dockers hold out, update 999", "More on the port strike")]))
    indexer.embed(paths, "lexical")
    indexer.topic_map(paths, "lexical", assign=True)
    late = snapshot.load_by_id(paths.map_points)["late"]
    assert late["cluster"] == 0 and late["sub"] in {sub["id"] for sub in big["subtopics"]}


def test_the_no_model_source_is_the_same_source_from_one_run_to_the_next(corpus):
    """Its fitted word rarities are its model. Read back from disk they must be the same model,
    to the digit: otherwise every vector looks stale and a new article cannot join the map."""
    varied = [article(f"v{i:03d}", f"alpha{i % 3} beta{i % 7} gamma{i % 13} delta{i % 29} epsilon{i % 53} unique{i}", f"zeta{i % 5} eta{i % 11} theta{i % 17} iota{i % 37}") for i in range(240)]
    paths = corpus(varied)
    first = indexer.embed(paths, "lexical")
    indexer.topic_map(paths, "lexical")
    second = indexer.embed(paths, "lexical")
    assert second["source_digest"] == first["source_digest"] and (second["embedded_this_run"], second["reused_from_cache"]) == (0, 240)
    snapshot.write_atomic(paths.articles, snapshot.serialize(varied + [article("new", "alpha1 beta2 gamma3 arrives late", "zeta1")]))
    indexer.embed(paths, "lexical")
    assert indexer.topic_map(paths, "lexical", assign=True)["assigned"] == 1
    assert indexer.embed(paths, "lexical", refit=True)["source_digest"] != first["source_digest"]  # fitted again on another corpus: another model, said as one


def test_a_new_article_is_placed_without_moving_the_others_and_a_stale_map_is_refused(corpus):
    articles = [article(f"{topic}{i}", f"{title} ({i})", f"More on the {topic}") for topic, title in TOPICS.items() for i in range(6)]
    paths = corpus(articles)
    mapped(paths)
    before = snapshot.load_by_id(paths.map_points)

    snapshot.write_atomic(paths.articles, snapshot.serialize(articles + [article("late", "Storm damage counted after the storm", "More on the storm")]))
    with pytest.raises(index.ArmUnavailable, match="do not cover this corpus"):  # the vectors are older than the corpus: say so, with the command
        indexer.topic_map(paths, "lexical", assign=True)
    assert indexer.embed(paths, "lexical")["embedded_this_run"] == 1  # the rarities the others were embedded with are kept
    report = indexer.topic_map(paths, "lexical", assign=True)
    after = snapshot.load_by_id(paths.map_points)
    assert (report["assigned"], report["assigned_since_made"], report["articles"]) == (1, 1, 25) and {k: after[k] for k in before} == before
    assert after["late"]["cluster"] == after["storm0"]["cluster"] and json.loads(paths.map_meta.read_text())["assigned_since_made"] == 1

    # An article whose text changed has a vector of another text: not drawn as if nothing happened.
    snapshot.write_atomic(paths.articles, snapshot.serialize([article("strike0", "A different headline altogether", "x")] + [a for a in articles if a["id"] != "strike0"]))
    with pytest.raises(index.ArmUnavailable, match="another text of article strike0"):
        indexer.topic_map(paths, "lexical")
    with pytest.raises(RuntimeError, match="unknown source"):
        indexer.embed(paths, "ollama:some-other-model")


def test_embedding_with_a_model_sends_every_parameter_and_records_what_failed(corpus):
    """The Ollama source: the stage names the context size and refuses truncation on every call,
    normalises what comes back, and records an article it could not embed instead of dropping it."""
    articles = [article(f"{topic}{i}", f"{title} ({i})", f"More on the {topic}") for topic, title in TOPICS.items() for i in range(6)]
    calls: list[dict] = []
    paths = corpus(articles + [article("long", "TOO LONG FOR THE CONTEXT", "x"), article("huge", "word " * 900, "y")])
    with fake_ollama(lambda prompt: [], calls) as ollama:
        report = indexer.embed(paths, "ollama:bge-m3", ollama_url=ollama)
        again = indexer.embed(paths, "ollama:bge-m3", ollama_url=ollama)
    # `huge` is past the stage's own bound and never sent. `long` is refused by the model: its batch
    # is asked again one text at a time, and it alone is recorded as failed.
    assert report["source_digest"] == "e" * 16 and (report["failed"], sorted(report["failed_ids"])) == (2, ["huge", "long"]) and report["dims"] == 4
    assert all(call["truncate"] is False and call["options"] == {"num_ctx": 2048} and call["model"] == "bge-m3:latest" and len(call["input"]) <= 32 for call in calls)
    assert len(calls) <= 2 * (1 + 25 + 1) + 2 * 2  # two attempts of the batch, then of each of its texts; then the failure, tried again on the second run
    assert not any("word word" in text for call in calls for text in call["input"])
    rows = read_vectors(paths.embeddings / "ollama-bge-m3.vec")
    assert rows["huge"]["error"] == "text longer than 4000 characters" and "context length" in rows["long"]["error"] and rows["long"]["vector"] is None
    good = [row for row in rows.values() if row["error"] is None]
    assert good and all(abs(sum(x * x for x in row["vector"]) - 1) < 1e-3 for row in good)  # unit vectors, whatever the server sent
    assert again["reused_from_cache"] == len(good) and again["embedded_this_run"] == report["failed"]  # a failure is tried again, a success is not
    made = indexer.topic_map(paths, "ollama:bge-m3")
    assert made["without_vector"] == report["failed"] and made["articles"] == len(good)  # what could not be placed is counted

    # Questions are embedded apart from the articles, and each is given its nearest articles.
    questions = paths.root / "questions.jsonl"
    questions.write_text(json.dumps({"id": "q-strike", "text": "strike strike at the port"}) + "\n" + json.dumps({"id": "q-chess", "text": "chess chess"}) + "\n")
    with fake_ollama(lambda prompt: []) as ollama:
        asked = indexer.embed(paths, "ollama:bge-m3", texts=questions, ollama_url=ollama)
    found = indexer.neighbours(paths, "ollama:bge-m3", 3, of_queries=True)
    nearest = {row["id"]: row["neighbours"] for row in map(json.loads, open(found["path"]))}
    assert (asked["articles"], asked["failed"], found["queries"]) == (2, 0, 2) and all(n.startswith("strike") for n in nearest["q-strike"]) and all(n.startswith("chess") for n in nearest["q-chess"])
    assert len(read_vectors(paths.embeddings / "ollama-bge-m3.vec")) == 26  # the articles' vectors are untouched


# --- the index graph ------------------------------------------------------------------------


def test_the_index_graph_ties_articles_by_the_terms_they_share_and_is_bounded(corpus):
    """Two articles are tied by a term the model wrote for both, the more so when the term is
    rare. The graph around an article never exceeds its node budget, and says what it left out."""
    written = {"centre": ["strike", "docks", "pay claim"], "close": ["strike", "docks"], "far": ["strike"], "alone": ["chess"]}
    written |= {f"n{i:02d}": ["strike"] for i in range(60)}  # a common term: many weak ties
    from newsearch.engine import graph

    paths = corpus([article(name, f"title {name}") for name in written], keywords=written)
    loaded = graph.load(paths)
    found = graph.ego(loaded, "centre")
    assert [term["term"] for term in found["terms"]] == ["strike", "docks", "pay claim"] and [term["articles"] for term in found["terms"]] == [63, 2, 1]
    assert found["neighbours"][0] == {"id": "close", "weight": found["neighbours"][0]["weight"], "shared": ["strike", "docks"]}  # the rare shared term decides
    assert found["neighbours"][0]["weight"] > found["neighbours"][1]["weight"] and [n["id"] for n in found["neighbours"][1:3]] == ["far", "n00"]  # then by id
    assert 1 + len(found["terms"]) + len(found["neighbours"]) == config.GRAPH_MAX_NODES and (found["neighbours_total"], found["truncated"]) == (62, True)
    assert graph.ego(loaded, "centre") == found  # no randomness: the same article always gives the same graph
    small = graph.ego(loaded, "centre", max_nodes=3)
    assert ([t["term"] for t in small["terms"]], small["neighbours"], small["truncated"]) == (["strike", "docks"], [], True)
    lonely = graph.ego(loaded, "alone")
    assert (lonely["neighbours"], lonely["neighbours_total"], lonely["truncated"]) == ([], 0, False) and graph.ego(loaded, "nobody") is None
    paths.keywords.unlink()  # a corpus nobody enriched has no graph, and says what to run
    with pytest.raises(graph.GraphUnavailable, match="newsearch enrich"):
        graph.load(paths)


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
