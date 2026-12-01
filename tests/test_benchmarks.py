"""The benchmarks: what is scored, how, and what decides. Metrics and verdicts are pure
functions, so most of these tests need no index at all.
"""

import json

from conftest import ARMS, FILLER, arm, article

from newsearch import config
from newsearch.engine import snapshot
from newsearch.benchmarks import agentbench, evaluation, followup


# --- relevance ------------------------------------------------------------------------------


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


# --- the agent benchmark --------------------------------------------------------------------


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


# --- the follow-up benchmark ----------------------------------------------------------------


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
