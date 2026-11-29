"""Regression tests for the properties a ranking decision depends on.

Each test names the decision it protects. Toy corpora are built in a temp directory; only the
last test reads the shipped snapshot.
"""

import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from newsearch import config, evaluation, index, ingest, retrieval, snapshot
from newsearch.api import create_app

BASELINE, TITLE_BOOST = config.VARIANTS["baseline"], config.VARIANTS["title_boost"]


def article(id_: str, title: str, summary: str, source: str = "Test Wire") -> dict:
    return {"id": id_, "url": f"https://example.org/{id_}", "source": source, "feeds": ["t"], "title": title, "summary": summary, "published_at": None}


@pytest.fixture
def corpus(tmp_path):
    """Returns a function that writes a snapshot and opens its index."""

    def make(articles: list[dict]) -> index.Index:
        path = tmp_path / "articles.jsonl"
        snapshot.write_atomic(path, snapshot.serialize(articles))
        info = index.build(path, tmp_path / "index")
        return index.open_index(tmp_path / "index", info.snapshot_id)

    return make


FILLER = [article(f"f{i}", f"filler headline {i}", "nothing to see in this text at all") for i in range(20)]


# --- ranking ----------------------------------------------------------------------------------


def test_best_bm25_match_ranks_first(corpus):
    """Guards the sort direction: FTS5 bm25() is negative and smaller is better."""
    idx = corpus(FILLER + [article("a", "volcano erupts", "volcano volcano ash"), article("b", "markets calm", "a volcano was mentioned once among many other unrelated words here")])
    hits = retrieval.search(idx, "volcano", BASELINE, 5).hits
    assert [hit.id for hit in hits] == ["a", "b"]
    assert hits[0].score < hits[1].score < 0
    assert [hit.rank for hit in hits] == [1, 2]


def test_title_weight_is_the_only_thing_that_changes_the_order(corpus):
    """The experiment itself: with (3, 1) a title match overtakes a stronger summary match."""
    idx = corpus(FILLER + [
        # Same length, so only term frequency per column differs: 1 title hit versus 2 summary hits.
        article("in_title", "ceasefire announced", "leaders met on sunday"),
        article("in_summary", "talks end", "ceasefire ceasefire holds now"),
    ])
    assert [h.id for h in retrieval.search(idx, "ceasefire", BASELINE, 5).hits] == ["in_summary", "in_title"]
    assert [h.id for h in retrieval.search(idx, "ceasefire", TITLE_BOOST, 5).hits] == ["in_title", "in_summary"]


def test_ties_break_on_article_id_for_every_variant(corpus):
    """Identical text gives identical scores; the order must still be total and repeatable."""
    idx = corpus(FILLER + [article(id_, "flood warning issued", "rivers rise") for id_ in ("c", "a", "b")])
    for variant in (BASELINE, TITLE_BOOST):
        runs = [[h.id for h in retrieval.search(idx, "flood warning", variant, 5).hits] for _ in range(3)]
        assert runs == [["a", "b", "c"]] * 3
    assert [h.id for h in retrieval.search(idx, "flood", BASELINE, 2, offset=1).hits] == ["b", "c"]


# --- user input is free text ------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    ["O'Brien's \"quoted\" plan", 'unbalanced " quote', "title:secret OR NOT (x) NEAR(a b)", "wild* ^card - + :", "émigré café", "🔥 fire", "a AND", "{}[]()<>;--", "x" * config.MAX_QUERY_CHARS],
)
def test_punctuation_and_fts_syntax_never_reach_the_index_as_syntax(corpus, query):
    idx = corpus(FILLER + [article("a", "O'Brien's plan for the café", "An émigré wrote \"quoted\" words about fire")])
    retrieval.search(idx, query, BASELINE, 5)  # must not raise sqlite3.OperationalError


def test_accents_apostrophes_and_plurals_match(corpus):
    idx = corpus(FILLER + [article("a", "Sánchez's tariffs hit cafés", "")])
    for query in ("sanchez", "Sánchez", "tariff", "cafe", "SANCHEZ'S"):
        assert [h.id for h in retrieval.search(idx, query, BASELINE, 5).hits] == ["a"], query


def test_query_without_words_returns_nothing_and_bounds_fail_loudly(corpus):
    idx = corpus(FILLER)
    assert retrieval.search(idx, "'\"!? --", BASELINE, 5).hits == []
    for bad in (dict(query="x" * (config.MAX_QUERY_CHARS + 1), limit=5), dict(query="x", limit=config.MAX_LIMIT + 1),
                dict(query="x", limit=5, offset=config.MAX_OFFSET + 1), dict(query=" ".join(f"w{i}" for i in range(config.MAX_QUERY_TOKENS + 1)), limit=5)):
        with pytest.raises(retrieval.InvalidQuery):
            retrieval.search(idx, variant=BASELINE, **bad)


def test_match_offsets_point_at_the_matched_words(corpus):
    idx = corpus(FILLER + [article("a", "🔴 Spain votes", "Voting in Spain today")])
    hit = retrieval.search(idx, "spain vote", BASELINE, 5).hits[0]
    assert hit.title == "🔴 Spain votes" and hit.summary == "Voting in Spain today"
    assert [hit.title[s:e] for s, e in hit.title_matches] == ["Spain", "votes"]
    assert [hit.summary[s:e] for s, e in hit.summary_matches] == ["Voting", "Spain"]


# --- corpus -----------------------------------------------------------------------------------

RSS = """<rss version="2.0"><channel>
<item><title>Storm hits coast</title><link>{link}</link><description>&lt;p&gt;Winds of 90mph&lt;/p&gt; Continue reading...</description>
<pubDate>Sun, 29 Nov 2026 10:00:00 GMT</pubDate></item></channel></rss>"""


def test_same_article_is_stored_once_but_publishers_are_never_merged():
    first = ingest.Feed("a_top", "Agency A", "https://a.example/rss")
    second = ingest.Feed("a_world", "Agency A", "https://a.example/world")
    other = ingest.Feed("b_top", "Agency B", "https://b.example/rss")
    parsed = (
        ingest.parse_feed(RSS.format(link="https://A.example/news/storm/?utm_source=rss&amp;at_medium=RSS").encode(), first)
        + ingest.parse_feed(RSS.format(link="https://a.example/news/storm#top").encode(), second)
        + ingest.parse_feed(RSS.format(link="https://b.example/news/storm").encode(), other)
    )
    merged = ingest.merge([], parsed)
    assert [(a["source"], a["feeds"]) for a in merged] in (
        [("Agency A", ["a_top", "a_world"]), ("Agency B", ["b_top"])],
        [("Agency B", ["b_top"]), ("Agency A", ["a_top", "a_world"])],
    )
    assert merged[0]["title"] == merged[1]["title"] == "Storm hits coast"  # same event, two publishers, two rows
    assert {a["summary"] for a in merged} == {"Winds of 90mph"}
    assert {a["published_at"] for a in merged} == {"2026-11-29T10:00:00Z"}
    assert ingest.canonical_url("https://abc.example/story?id=42&utm_campaign=x") == "https://abc.example/story?id=42"


def test_ingestion_is_idempotent_and_first_seen_content_wins():
    feed = ingest.Feed("a_top", "Agency A", "https://a.example/rss")
    once = ingest.merge([], ingest.parse_feed(RSS.format(link="https://a.example/1").encode(), feed))
    twice = ingest.merge(once, ingest.parse_feed(RSS.format(link="https://a.example/1").encode(), feed))
    assert snapshot.content_id(snapshot.serialize(once)) == snapshot.content_id(snapshot.serialize(twice))
    edited = ingest.parse_feed(RSS.format(link="https://a.example/1").replace("Storm hits coast", "Storm: live updates").encode(), feed)
    assert ingest.merge(once, edited)[0]["title"] == "Storm hits coast"  # judged text must not change under a judgment


def test_interrupted_build_leaves_the_previous_index_usable(tmp_path, monkeypatch):
    path, index_dir = tmp_path / "articles.jsonl", tmp_path / "index"
    snapshot.write_atomic(path, snapshot.serialize([article("a", "old corpus", "")]))
    old = index.ensure(path, index_dir)

    snapshot.write_atomic(path, snapshot.serialize([article("a", "old corpus", ""), article("b", "new corpus", "")]))
    monkeypatch.setattr(index.os, "replace", lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        index.build(path, index_dir)
    monkeypatch.undo()

    assert [h.id for h in retrieval.search(index.open_index(index_dir, old), "corpus", BASELINE, 5).hits] == ["a"]
    new = index.ensure(path, index_dir)  # the next start rebuilds and drops the superseded file
    assert new != old and sorted(p.name for p in index_dir.iterdir()) == [f"news-{new}.sqlite"]
    with pytest.raises(sqlite3.OperationalError):
        index.open_index(index_dir, old)


# --- evaluation -------------------------------------------------------------------------------

R, N, U = "relevant", "not_relevant", None


def test_unjudged_results_are_never_counted_as_not_relevant():
    assert evaluation.first_relevant_rank([N, N, R, N, N]) == 3
    assert evaluation.first_relevant_rank([N, N, N, N, N]) == evaluation.ABSENT
    assert evaluation.first_relevant_rank([N, U, R, N, N]) == evaluation.INCOMPLETE  # rank 2 might be relevant
    assert evaluation.first_relevant_rank([N, N, N, N, U]) == evaluation.INCOMPLETE
    assert evaluation.first_relevant_rank([R, U, U, U, U]) == 1  # nothing unjudged ahead of it
    assert evaluation.hit_at([U, R, U, N, N], 3) is True  # a known relevant in the top 3 is a hit
    assert evaluation.hit_at([N, U, N, R, R], 3) is None
    assert evaluation.hit_at([N, N, N, R, R], 3) is False
    assert evaluation.relevant_count([R, U, R]) is None and evaluation.relevant_count([R, N, R]) == 2
    assert evaluation.outcome(3, 1) == "gain" and evaluation.outcome(1, evaluation.ABSENT) == "regression"
    assert evaluation.outcome(evaluation.ABSENT, evaluation.ABSENT) == "tie" and evaluation.outcome(evaluation.INCOMPLETE, 1) == evaluation.INCOMPLETE


def test_hit_at_3_uses_the_same_eligible_queries_for_both_variants(corpus):
    idx = corpus(FILLER + [
        article("t1", "ceasefire announced", "leaders met on sunday"),
        article("s1", "talks end", "ceasefire ceasefire holds now"),
        article("x1", "harvest report", "wheat"),
    ])
    queries = [{"id": "q1", "split": "dev", "query": "ceasefire", "intent": ""}, {"id": "q2", "split": "dev", "query": "wheat harvest", "intent": ""}]
    # q1 is fully judged; q2's only result is unjudged, so q2 is undetermined for both variants.
    judgments = {("q1", "t1"): {"label": R, "judge": "agent"}, ("q1", "s1"): {"label": N, "judge": "human"}}
    result = evaluation.evaluate(idx, queries, judgments, ("baseline", "title_boost"))
    summary = result["summary"]["dev"]
    assert summary["queries"] == 2 and summary["eligible"] == 1
    assert summary["hit_at_3"] == {"baseline": 1, "title_boost": 1}
    by_id = {row["id"]: row for row in result["queries"]}
    assert (by_id["q1"]["variants"]["baseline"]["first_relevant_rank"], by_id["q1"]["variants"]["title_boost"]["first_relevant_rank"]) == (2, 1)
    assert by_id["q1"]["outcome"] == "gain" and by_id["q1"]["moved"] == 2
    assert by_id["q2"]["outcome"] == evaluation.INCOMPLETE
    assert result["judgments"] == {"pooled_pairs": 3, "agent": 1, "human": 1, "unjudged": 1}
    assert result["snapshot_id"] == idx.snapshot_id


def test_blind_pool_hides_rank_and_is_deterministic(corpus):
    idx = corpus(FILLER + [article(f"p{i}", "port strike", "dock workers " * (i + 1)) for i in range(6)])
    query = {"id": "q", "split": "dev", "query": "port strike dock", "intent": ""}
    pooled = [hit.id for hit in evaluation.blind_pool(idx, query, ("baseline", "title_boost"))]
    ranked = [hit.id for hit in retrieval.search(idx, query["query"], BASELINE, 5).hits]
    assert pooled == [hit.id for hit in evaluation.blind_pool(idx, query, ("baseline", "title_boost"))]
    assert set(ranked) <= set(pooled) and len(pooled) == len(set(pooled)) and pooled[: len(ranked)] != ranked


def test_human_corrections_survive_later_agent_passes(tmp_path):
    path = tmp_path / "judgments.jsonl"
    evaluation.record([{"query_id": "q1", "article_id": "a", "label": R}, {"query_id": "q1", "article_id": "b", "label": N}], "agent", path)
    evaluation.record([{"query_id": "q1", "article_id": "a", "label": N, "note": "off topic"}], "human", path)
    assert evaluation.record([{"query_id": "q1", "article_id": "a", "label": R}, {"query_id": "q1", "article_id": "b", "label": R}], "agent", path) == (1, 1)
    stored = evaluation.load_judgments(path)
    assert stored[("q1", "a")] == {"query_id": "q1", "article_id": "a", "label": N, "judge": "human", "note": "off topic"}
    assert (stored[("q1", "b")]["label"], stored[("q1", "b")]["judge"]) == (R, "agent")


# --- API contract -----------------------------------------------------------------------------


def test_search_contract_and_validation(tmp_path):
    path = tmp_path / "articles.jsonl"
    snapshot.write_atomic(path, snapshot.serialize(FILLER + [article("a", "Budget vote passes", "The budget passed")]))
    client = TestClient(create_app(path, tmp_path / "index"))

    health = client.get("/api/health").json()
    body = client.get("/api/search", params={"q": "budget's \"vote\"", "variant": "title_boost"}).json()
    assert body["corpus_version"] == health["corpus_version"] == snapshot.content_id(path.read_bytes())
    assert body["query"] == "budget's \"vote\"" and body["variant"]["id"] == "title_boost" and body["variant"]["weights"] == [3.0, 1.0]
    assert body["retrieval_ms"] >= 0 and (body["limit"], body["offset"]) == (config.DEFAULT_LIMIT, 0)
    assert set(body["results"][0]) == {"id", "rank", "title", "source", "published_at", "url", "summary", "score", "title_matches", "summary_matches"}
    assert (body["results"][0]["id"], body["results"][0]["rank"]) == ("a", 1)

    for params in ({"q": "x", "variant": "nope"}, {"q": "x", "limit": 0}, {"q": "x", "limit": config.MAX_LIMIT + 1},
                   {"q": "x", "offset": config.MAX_OFFSET + 1}, {"q": "x" * (config.MAX_QUERY_CHARS + 1)}, {}):
        assert client.get("/api/search", params=params).status_code == 422, params
    assert client.get("/api/search", params={"q": "?!"}).json()["results"] == []
    assert client.get("/").status_code == 200 and "X-Request-ID" in client.get("/api/search", params={"q": "x"}).headers


# --- shipped data -----------------------------------------------------------------------------


def test_shipped_snapshot_is_canonical_and_judgments_point_at_it():
    snapshot_id, articles = snapshot.load(config.ARTICLES_PATH)
    manifest = json.loads(config.MANIFEST_PATH.read_text())
    assert manifest["snapshot_id"] == snapshot_id and manifest["article_count"] == len(articles)
    assert snapshot.serialize(articles) == config.ARTICLES_PATH.read_bytes()  # sorted, canonical, no duplicate id
    assert all(a["id"] == ingest.article_id(a["url"]) and a["url"] == ingest.canonical_url(a["url"]) for a in articles)
    ids = {a["id"] for a in articles}
    queries = {q["id"] for q in evaluation.load_queries(config.QUERIES_PATH)}
    for (query_id, article_id), row in evaluation.load_judgments(config.JUDGMENTS_PATH).items():
        assert query_id in queries and article_id in ids and row["judge"] in ("agent", "human")
