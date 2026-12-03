"""Human-readable views of the benchmark result files.

The numbers in the README, in docs/results.md and in the Evaluation screen are formatted here
from quality.json, perf.json, reindex.json and agent.json; they are never typed by hand.
The README gets a short block (`summary_markdown`); docs/results.md gets every table.
"""

import json
from pathlib import Path

from newsearch import config
from newsearch.benchmarks import agentbench, evaluation
from newsearch.config import Paths

START, END = "<!-- results:start -->", "<!-- results:end -->"
UNAVAILABLE = "unavailable"


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _points(delta: dict) -> str:
    if delta["points"] is None:
        return "n/a"
    low, high = delta["interval_points"]
    return f"{delta['points']:+.1f} pt [{low:+.1f}, {high:+.1f}]"


# --- unit costs: what one article and one query cost, per arm --------------------------------


def unit_costs(reindex: dict, perf: dict) -> dict:
    """The measured cost of one article at indexing time and of one query at serving time.
    These are the only inputs of the cost simulator: it multiplies them by a volume, a refresh
    rate and a traffic, which is an extrapolation and is labelled as one. None = not measured
    in the recorded run (for example a stage that only read its cache)."""
    stages = reindex["stages"]
    crawl, prune, enrich = stages["crawl"], stages["prune"], stages["enrich"]
    articles = stages["feeds"]["articles"]
    requested = crawl.get("requested_this_run") or 0
    pages = prune["with_body"] + prune["statuses"].get("no_content", 0)
    generated = enrich["generated_this_run"]
    per_article = {
        "crawl_cpu_s": crawl["cpu_s"] / requested if requested else None,
        "crawl_wall_s": crawl["wall_s"] / requested if requested else None,
        "crawl_bytes": crawl["bytes_ok"] / crawl["statuses"]["ok"] if requested and crawl["statuses"].get("ok") else None,
        "prune_cpu_s": prune["cpu_s"] / pages if pages else None,
        # One model instance kept busy: seconds of that instance per article, at the measured concurrency.
        "llm_instance_s": enrich["wall_s"] / generated if generated else None,
        "llm_cpu_s": enrich["llama_cpu_s"] / generated if generated and enrich.get("llama_cpu_s") is not None else None,
        "llm_prompt_tokens": enrich["prompt_tokens"] / generated if generated else None,
        "llm_output_tokens": enrich["output_tokens"] / generated if generated else None,
    }
    needs = {"control": [], "prose": ["crawl", "prune"], "llm": ["crawl", "prune", "enrich"]}
    levels = perf["protocol"]["load_levels"]

    def serving_cost(server: str, variant_id: str) -> dict:
        # CPU of one request under load, and the share of it that is ranking: that share grows
        # with the index, the rest (HTTP, JSON) does not. The share is read without contention,
        # from the ranking time the server reports in its own responses.
        loaded, alone = (perf["serving"][server]["variants"][variant_id][str(pick(levels))] for pick in (max, min))
        if loaded["cpu_s_per_1k_requests"] is None:
            return {"query_cpu_s": None, "ranking_share": None}
        return {"query_cpu_s": loaded["cpu_s_per_1k_requests"] / 1000,
                "ranking_share": min(1.0, alone["server_retrieval_mean_ms"] / alone["cpu_s_per_1k_requests"])}

    arms = {}
    for variant_id, measured in perf["variants"].items():
        built = reindex["arms"].get(variant_id, {})
        if not built.get("available"):
            continue
        arms[variant_id] = {
            "stages": needs[reindex_role(variant_id)],
            "index_bytes_per_article": built["size_bytes"] / built["articles"],
            "build_cpu_s_per_article": built["build_cpu_ms_median"] / 1000 / built["articles"],
            "serving": {server: serving_cost(server, variant_id) for server in perf["serving"]},
            "engine_p95_ms": measured["engine"]["p95_ms"],
        }
    return {
        "measured_on": {"articles": articles, "machine": perf["environment"]["cpu"], "cores": perf["environment"]["cores"],
                        "clients": max(levels), "llm": enrich["model"], "llm_workers": enrich["options"]["workers"]},
        "servers": list(perf["serving"]),
        "per_article": per_article,
        "arms": arms,
    }


def reindex_role(variant_id: str) -> str:
    return config.VARIANTS[variant_id].role


# --- verdict --------------------------------------------------------------------------------


def decision_markdown(decision: dict) -> str:
    if decision["winner"] is None:
        return f"**Verdict** — none yet: {decision['reason']}."
    lines = [f"**Verdict: {'keep' if decision['kept_control'] else 'ship'} `{decision['winner']}`** — {decision['reason']}.", "",
             "The rule, fixed in `config.py` before the run. A candidate replaces the control only if:"]
    lines += [f"- {clause}" for clause in decision["rule"]]
    rows = [[f"`{arm}`", check["name"], "pass" if check["passed"] else "**fail**", check["detail"]] for arm, result in decision["arms"].items() for check in result["checks"]]
    return "\n".join(lines) + "\n\n" + _table(["Arm", "Check", "Result", "Measured"], rows)


# --- indexing pipeline ----------------------------------------------------------------------


def pipeline_markdown(reindex: dict) -> str:
    stages = reindex["stages"]
    crawl, prune, enrich = stages["crawl"], stages["prune"], stages["enrich"]
    rows = [["1 feeds", f"{stages['feeds']['articles']} articles, {stages['feeds']['sources']} publishers", "—", f"snapshot `{stages['feeds']['snapshot_id']}`, unchanged"]]
    if "skipped" in crawl:
        rows.append(["2 crawl", crawl["skipped"], "—", ""])
    else:
        rows.append(["2 crawl", ", ".join(f"{n} {status}" for status, n in crawl["statuses"].items()),
                     f"{crawl['wall_s']:.0f} s wall, {crawl['cpu_s']:.1f} s CPU",
                     f"{crawl['requested_this_run']} requested this run, {crawl['bytes_ok'] / 1e6:.0f} MB of HTML; one connection per host, robots.txt honoured, refusals never retried"])
    rows.append(["3 prune", f"{prune['with_body']} of {prune['articles']} articles have prose ({prune['words_total']:,} words, median {prune['words_median']})",
                 f"{prune['cpu_s']:.1f} s CPU, {prune['cpu_ms_per_page']} ms per page",
                 f"keeps {100 * (1 - prune['reduction']):.1f}% of the HTML characters; extractor used: {', '.join(f'{n} {layer}' for layer, n in prune['layers'].items())}"])
    rows.append(["4 enrich", f"{enrich['keywords_total']} keywords for {enrich['articles'] - enrich['failed']} articles, {enrich['failed']} failed",
                 f"{enrich['wall_s']:.0f} s wall" + (f", {enrich['llama_cpu_s']:.0f} s CPU in Ollama" if enrich["llama_cpu_s"] is not None else ""),
                 f"`{enrich['model']}`, prompt `{enrich['prompt_version']}`; {enrich['generated_this_run']} generated this run, {enrich['reused_from_cache']} from cache; "
                 f"{enrich['prompt_tokens']:,} prompt + {enrich['output_tokens']:,} output tokens, {enrich['options']['workers']} concurrent requests; "
                 f"written from {' and '.join(f'{n} {basis}' for basis, n in enrich['basis'].items())}; GPU time is not in the CPU figure"])
    for variant_id, arm in reindex["arms"].items():
        if arm["available"]:
            rows.append([f"5 index `{variant_id}`", f"{arm['indexed_words']:,} words in {', '.join(arm['columns'])}",
                         f"{arm['build_ms_median']:.1f} ms build ({arm['build_cpu_ms_median']:.1f} ms CPU)",
                         f"{arm['size_bytes'] / 1e6:.2f} MB on disk; extra indexing cost over the control: {arm['indexing_s']:.1f} s"])
        else:
            rows.append([f"5 index `{variant_id}`", UNAVAILABLE, "—", arm["reason"]])
    return (f"**Indexing pipeline** — full reindex of snapshot `{reindex['snapshot_id']}`, run {reindex['run_at']}, {reindex['wall_s']:.0f} s end to end.\n\n"
            + _table(["Stage", "Output", "Cost", "Conditions"], rows))


# --- relevance ------------------------------------------------------------------------------


def quality_markdown(quality: dict) -> str:
    control, candidates = quality["control"], quality["candidates"]
    arms = [control, *candidates]
    judged = quality["judgments"]
    rate = lambda value: "n/a" if value is None else f"{100 * value:.0f}%"

    def line(name: str, summary: dict) -> list[str]:
        recall, hit = summary["recall"], summary["hit_at"]["3"]
        return [name, str(recall["eligible"]), *(rate(recall["arms"][v]["mean"]) for v in arms), *(_points(summary["delta_recall"][c]) for c in candidates),
                " / ".join(f"{hit['arms'][v]['hits']}" for v in arms) + f" of {hit['eligible']}"]

    groups = [("All in-corpus", quality["summary"]["in_corpus"]), ("Development", quality["summary"]["dev"]), ("Held out", quality["summary"]["holdout"]),
              *((f"Kind: {kind}", summary) for kind, summary in quality["by_kind"].items())]
    summary_table = _table(["Queries", "n", *(f"Recall@10 {v}" for v in arms), *(f"Δ {c} vs control, 95% interval" for c in candidates), "Hit@3 (" + " / ".join(arms) + ")"],
                           [line(name, summary) for name, summary in groups])

    before = quality.get("before")
    history = ""
    if before:
        now = quality["summary"]["in_corpus"]
        history = (f"Before and after — the previous system ({before['note']}) re-scored on the same queries and judgments:\n\n"
                   + _table(["Arm", "Recall@10 before", "Recall@10 now", "Hit@3 before", "Hit@3 now"],
                            [[f"`{v}`", rate(before["arms"][v]["recall"]), rate(now["recall"]["arms"][v]["mean"]), rate(before["arms"][v]["hit_at_3"]), rate(now["hit_at"]["3"]["arms"][v]["rate"])]
                             for v in arms if v in before["arms"]]) + "\n\n")

    in_corpus = [q for q in quality["queries"] if q["split"] != "out_of_corpus"]
    changed = [q for q in in_corpus if any(q["comparisons"][c]["recall_change"] for c in candidates)]
    per_query = _table(["id", "split", "kind", "query", "relevant found in 10 cards (" + " / ".join(arms) + ")", "of"],
                       [[q["id"], q["split"], q["kind"], q["query"] if len(q["query"]) <= 70 else q["query"][:67] + "…",
                         " / ".join(str(q["variants"][v]["relevant_found"]) for v in arms), q["relevant_known"]] for q in changed])

    out_of_corpus = [q for q in quality["queries"] if q["split"] == "out_of_corpus"]
    false_positives = _table(["Out-of-corpus queries", *arms],
                             [["results in the top 5", *(sum(len(q["variants"][v]["results"][: quality["depth"]]) for q in out_of_corpus) for v in arms)],
                              ["judged relevant", *(sum(q["variants"][v]["relevant_in_top"] or 0 for q in out_of_corpus) for v in arms)]])
    share = ", ".join(f"`{v}` {100 * quality['share_without_prose'][v]:.0f}%" for v in arms)
    recall = quality["summary"]["in_corpus"]["recall"]
    return (
        f"**Relevance** — snapshot `{quality['snapshot_id']}` ({quality['article_count']} articles, {quality['articles_with_prose']} with crawled prose), run {quality['run_at']}. "
        f"Recall@10 = of the articles judged relevant for a query, the share among the ten results an agent is shown; "
        f"{recall['eligible']} in-corpus queries, {recall['relevant_known']} relevant articles. "
        f"An article is judged only if it reached the top {quality['depth']} of some arm, so this is a lower bound on true recall. "
        f"{judged['pooled_pairs']} judged (query, article) pairs: {judged['agent']} by the agent, {judged['human']} by a human, {judged['unjudged']} unjudged. "
        f"Intervals are paired bootstrap over queries.\n\n{summary_table}\n\n{history}"
        f"Queries where an arm finds more or fewer relevant articles than the control ({len(changed)} of {len(in_corpus)}):\n\n{per_query}\n\n{false_positives}\n\n"
        f"Bias check — share of top-5 results from articles without crawled prose: {share}. "
        f"{quality['article_count'] - quality['articles_with_prose']} of {quality['article_count']} articles have none."
    )


# --- query-side performance -----------------------------------------------------------------


def perf_rows(perf: dict) -> list[dict]:
    """One row per measure: `values` has one entry per arm, or a single shared entry."""
    ids = list(perf["variants"])
    protocol = perf["protocol"]
    per_arm = lambda render: [render(perf["variants"][v]) for v in ids]
    reason = lambda key: f"{UNAVAILABLE}: {perf['unavailable'][key]}"
    n_engine = perf["variants"][ids[0]]["engine"]["n"]
    tokens = perf["disclosure"]["mean_tokens"]

    rows = [
        {"measure": "Index size on disk", "values": per_arm(lambda v: f"{v['index_size_bytes'] / 1e6:.2f} MB"),
         "conditions": f"{perf['article_count']} articles; includes the stored text of the indexed columns"},
        {"measure": "Engine latency, p50 / p95", "values": per_arm(lambda v: f"{v['engine']['p50_ms']:.2f} / {v['engine']['p95_ms']:.2f} ms"),
         "conditions": f"n = {n_engine} per arm ({protocol['queries']} queries x {protocol['repetitions']}), after {protocol['warmups']} warm-ups; monotonic clock around retrieval.search only, in-process"},
    ]
    for kind, count in protocol["queries_by_kind"].items():
        rows.append({"measure": f"Engine p50 / p95, {kind} queries", "values": per_arm(lambda v, kind=kind: f"{v['engine_by_kind'][kind]['p50_ms']:.2f} / {v['engine_by_kind'][kind]['p95_ms']:.2f} ms"),
                     "conditions": f"{count} queries of that kind"})
    rows += [
        {"measure": "Engine CPU for the whole query set", "values": per_arm(lambda v: f"{v['engine_total_s']:.2f} s"),
         "conditions": f"sum of the {n_engine} in-process ranking calls of one arm"},
        {"measure": "Engine, first call on a new connection", "values": per_arm(lambda v: f"{v['first_call']['median_ms']:.2f} ms"),
         "conditions": f"median of {protocol['fresh_connections']} fresh connections; the file is in the OS page cache, so this is not a cold-disk figure"},
    ]
    # From here on: one row per server. Same index files, same answers, same load generator.
    for server, measured in perf["serving"].items():
        served = lambda render: [render(measured["variants"][v]) for v in ids]
        alone = str(min(protocol["load_levels"]))
        rows += [
            {"measure": f"{server} server: request end to end, p50 / p95", "values": served(lambda v: f"{v[alone]['p50_ms']:.2f} / {v[alone]['p95_ms']:.2f} ms"),
             "conditions": f"n = {measured['variants'][ids[0]][alone]['ok']} per arm, one keep-alive client on localhost, clock stops when the full body is received; {protocol['server_notes'][server]}"},
            {"measure": f"{server} server: HTTP + JSON overhead, p50", "values": served(lambda v: f"{v[alone]['overhead_p50_ms']:.2f} ms"),
             "conditions": "request p50 minus the ranking time the server reports in the same responses"},
        ]
        for clients in protocol["load_levels"]:
            level, plural = str(clients), "s" if clients > 1 else ""
            rows.append({"measure": f"{server} server, {clients} client{plural}: throughput · p95 · errors",
                         "values": served(lambda v: f"{v[level]['throughput_rps']:,.0f} req/s · {v[level]['p95_ms']:.2f} ms · {v[level]['errors']}"),
                         "conditions": f"{protocol['load_requests']} requests per arm; load generator: {protocol['load_generator']}"})
            rows.append({"measure": f"{server} server, {clients} client{plural}: CPU per 1,000 requests",
                         "values": [reason("server_cpu")] if "server_cpu" in perf["unavailable"] else served(lambda v: f"{v[level]['cpu_s_per_1k_requests']:.2f} CPU-s"),
                         "conditions": "user + system CPU seconds of the server process, divided by the requests it answered"})
        rows.append({"measure": f"{server} server: memory (RSS), idle to peak",
                     "values": [reason("server_rss")] if "server_rss" in perf["unavailable"] else [f"{measured['rss_idle_mb']:.0f} to {measured['rss_peak_mb']:.0f} MB"],
                     "conditions": "all processes of that server, serving all arms; idle = started, before the first search; peak sampled every 50 ms across the whole run; "
                                   "a memory-mapped index is counted once per connection that maps it, although the pages are shared"})
    rows += [
        {"measure": "Tokens disclosed per result: L0 card · L1 summary · L2 passages · L3 full text",
         "values": [" · ".join(f"{tokens[level]:.0f}" if tokens[level] is not None else UNAVAILABLE for level in ("L0", "L1", "L2", "L3"))],
         "conditions": f"mean over {perf['disclosure']['results']} top-5 results of the query set ({perf['disclosure']['results_with_prose']} with prose for L2 and L3); estimated as characters / 4"},
        {"measure": "External calls per search", "values": [f"{perf['external_calls_per_search']['network']} network · {perf['external_calls_per_search']['model']} model"],
         "conditions": "the LLM runs at indexing time only; a search is one SQL statement on a local file"},
    ]
    return rows


def perf_markdown(perf: dict) -> str:
    ids = list(perf["variants"])
    env = perf["environment"]
    rows = [[r["measure"], *(r["values"] if len(r["values"]) > 1 else r["values"] * len(ids)), r["conditions"]] for r in perf_rows(perf)]
    return (f"**Query-side performance** — snapshot `{perf['snapshot_id']}`, run {perf['run_at']} on {env['cpu']} ({env['cores']} cores, {env['memory_gb']} GB), "
            f"Python {env['python']}, SQLite {env['sqlite']} (Python) and {env['rust_sqlite']} (Rust), FastAPI {env['fastapi']}, uvicorn {env['uvicorn']}. Localhost reference point, not a capacity promise.\n\n"
            + _table(["Measure", *ids, "Conditions"], rows))


# --- what the agent does with each index ------------------------------------------------------


def agent_markdown(agent: dict) -> str:
    protocol = agent["protocol"]
    inside, outside = agent["summary"]["in_corpus"], agent["summary"]["out_of_corpus"]
    rate = lambda value: "n/a" if value is None else f"{100 * value:.0f}%"

    def line(label: str) -> list[str]:
        arm, off, delta = inside["arms"][label], outside["arms"][label], inside["delta_answer_score"].get(label)
        return [f"`{label}`", f"{100 * arm['answer_score']:.1f}", " / ".join(str(arm["answers"][grade]) for grade in ("yes", "partly", "no")),
                "—" if delta is None else f"{_points(delta)}, {delta['better']} better / {delta['worse']} worse", rate(arm["supported_rate"]), rate(arm["cites_relevant_rate"]),
                f"{arm['relevant_cited']:.2f}", rate(arm["search_adds_words_rate"]),
                "n/a" if arm["first_search_recall"] is None else f"{100 * arm['first_search_recall']:.1f}%" + (f" ({_points(inside['delta_first_search_recall'][label])})" if label in inside["delta_first_search_recall"] else "")
                + f", at least one in {arm['first_search_hits']} of {inside['queries_with_known_relevant']}",
                f"{off['answers']['yes']} of {outside['queries']}", f"{arm['tool_calls']:.2f} ({arm['searches']:.2f} search, {arm['discloses']:.2f} disclose)",
                f"{arm['input_tokens']:,.0f} / {arm['output_tokens']:,.0f}", f"{arm['tokens_disclosed']:,.0f}", f"${arm['cost_usd']:.3f}", f"{arm['latency_p50_s']:.1f} s"]

    table = _table(["Index", f"Answer score, {inside['queries']} in-corpus queries", "yes / partly / no", "Δ vs control, 95% interval", f"Supported by the evidence (n = {inside['queries_with_claims_in_every_arm']})",
                    f"Cites a judged-relevant article (n = {inside['queries_with_judged_citations']})", "Relevant articles cited per answer", "First search adds words that are not in the request", "Recall@10 of the agent's first search (Δ vs control, 95% interval)", "Out of corpus: says so", "Tool calls per answer", "Tokens in / out", "Tokens the index disclosed", "Cost per answer", "Latency p50"],
                   [line(label) for label in protocol["arms"]])
    moved = agentbench.changed(agent)
    stable = [row for row in moved if row["control_stable"]]
    changes = _table(["id", "kind", "query", "grade (" + " / ".join(protocol["arms"]) + ")", "control agreed with itself"],
                     [[row["id"], row["kind"], row["query"] if len(row["query"]) <= 70 else row["query"][:67] + "…", " / ".join(row["grades"][label] for label in protocol["arms"]), "yes" if row["control_stable"] else "no"] for row in moved])
    failed = sum(arm["failed_runs"] for arm in inside["arms"].values()) + sum(arm["failed_runs"] for arm in outside["arms"].values())
    return (
        f"**Agent answers** — snapshot `{agent['snapshot_id']}`, run {agent['run_at']}" + (f", PARTIAL ({len(agent['partial'])} queries)" if agent["partial"] else "") + ". "
        f"An agent (`{protocol['agent_model']}`, effort {protocol['effort']}, prompt `{protocol['agent_prompt']}`) answers each benchmark query through the MCP server locked to one index: "
        f"at most {protocol['tool_budget']} `search` or `disclose` calls, {protocol['answer_words']} words, the same access to article text for every index. "
        f"`{protocol['judge_model']}` grades each answer against the query's intent and against what the agent retrieved, without knowing the index (prompt `{protocol['judge_prompt']}`). "
        f"Answer score: yes = 1, partly = 0.5, no = 0, mean x 100. One run per cell; `{protocol['noise_arm']}` is the control run a second time, "
        f"so its difference with the control is what run-to-run noise alone produces. {failed} failed runs; {agent['evidence_truncated']} answers graded on truncated evidence.\n\n"
        "Three levels of evaluator. Single step: Recall@10 of the first search the agent typed, against the judgments of the ranking benchmark "
        f"(a lower bound: about {inside['arms'][protocol['control']]['first_search_unjudged']:.0f} of its ten cards were never judged for that query). "
        "Trajectory: tool calls, tokens, latency. Final response: the judge's two grades, and whether the answer cites a judged-relevant article.\n\n"
        f"{table}\n\n"
        f"Queries where an index got a different grade than the control: {len(moved)} of {inside['queries']}, {len(stable)} of them where the control agreed with itself.\n\n" + (changes if moved else "")
    )


# --- the README block: the decision on one screen ---------------------------------------------


def summary_markdown(quality: dict | None, perf: dict | None, reindex: dict | None, agent: dict | None) -> str:
    """What the three benchmarks say, short enough to be read: the verdict and its scope, one
    row per index, one row per server. Everything else is in docs/results.md."""
    if quality is None:
        return "_No relevance run recorded: `uv run newsearch eval`._"
    decision = evaluation.decide(quality, perf, reindex)
    control, arms = quality["control"], [quality["control"], *quality["candidates"]]
    recall, inside = quality["summary"]["in_corpus"], agent["summary"]["in_corpus"] if agent else None
    rate = lambda value: "n/a" if value is None else f"{100 * value:.1f}%"
    lines = [(f"**Verdict, by the rule fixed before the run: {'keep' if decision['kept_control'] else 'ship'} `{decision['winner']}`.** " if decision["winner"] else "**No verdict yet.** ")
             + f"The rule reads Recall@10 on literal queries, each request sent to the index exactly as written: {decision['reason']}."]
    if agent:
        better = agentbench.better_than_control(agent)
        lines.append(f"**For the agent we tested** (`{agent['protocol']['agent_model']}`, through MCP): "
                     + (f"{', '.join(f'`{label}`' for label in better)} gives better answers than `{control}`." if better
                        else f"no index gives better answers than `{control}`; every difference is within what running `{control}` twice produces. No reason here to switch from `{control}`."))

    def index_row(label: str) -> list[str]:
        ranked = label in arms
        delta = recall["delta_recall"].get(label) if ranked else None
        run = inside["arms"][label] if inside else None
        answers = inside["delta_answer_score"].get(label) if inside else None
        built = (reindex or {}).get("arms", {}).get(label, {}) if ranked else {}
        measured = (perf or {}).get("variants", {}).get(label) if ranked else None
        name = f"`{label}`" if ranked else f"`{control}`, run again"
        return [name,
                rate(recall["recall"]["arms"][label]["mean"]) + (f" ({_points(delta)})" if delta else "") if ranked else "—",
                "n/a" if run is None else rate(run["first_search_recall"]),
                "n/a" if run is None else f"{100 * run['answer_score']:.1f}" + (f" ({_points(answers)})" if answers else ""),
                "—" if not ranked else "none" if label == control else f"{built['indexing_s']:.0f} s" if built.get("available") else UNAVAILABLE,
                f"{measured['index_size_bytes'] / 1e6:.1f} MB" if measured else "—" if not ranked else "n/a",
                f"{measured['engine']['p95_ms']:.2f} ms" if measured else "—" if not ranked else "n/a"]

    labels = [*arms, *([agent["protocol"]["noise_arm"]] if agent else [])]
    known = f"{inside['queries_with_known_relevant']} queries" if inside else "no agent run"
    table = _table(["Index", f"Recall@10, request as written ({recall['recall']['eligible']} queries; Δ vs control, 95% interval)", f"Recall@10, the agent's own first search ({known})",
                    "Agent answer score, 0 to 100 (Δ vs control, 95% interval)", "Extra indexing time", "Index size", "Ranking p95"], [index_row(label) for label in labels])
    parts = ["\n\n".join(lines), table]

    if perf:
        shipped = decision["winner"] or control
        levels = [str(level) for level in perf["protocol"]["load_levels"]]
        alone, loaded = levels[0], levels[-1]
        names = {"python": "Python app, 1 process (`serve`)", "python_workers": f"Python app, {loaded} worker processes", "rust": "Rust server, 1 process (experimental)"}
        cell = lambda server, level: perf["serving"][server]["variants"][shipped][level]
        cpu = lambda value: "n/a" if value is None else f"{value:.2f} s"
        parts.append(f"Serving `/api/search` on `{shipped}`, one load generator for all three:\n\n" + _table(
            ["Server", "1 client, p50", f"{loaded} clients, throughput", f"{loaded} clients, p95", f"{loaded} clients, CPU per 1,000 requests"],
            [[names.get(server, server), f"{cell(server, alone)['p50_ms']:.2f} ms", f"{cell(server, loaded)['throughput_rps']:,.0f} req/s", f"{cell(server, loaded)['p95_ms']:.2f} ms", cpu(cell(server, loaded)["cpu_s_per_1k_requests"])]
             for server in perf["serving"]]))
    parts.append(f"Snapshot `{quality['snapshot_id']}`, {quality['article_count']} articles. Intervals are paired bootstraps over queries. "
                 "Every table, each query and the conditions of each measurement: [`docs/results.md`](docs/results.md).")
    return "\n\n".join(parts)


def typing_markdown(quality: dict) -> str:
    """Search as you type, from the `typing` block of the relevance run."""
    typing = quality["typing"]
    rows = [[f"`{arm}`", found["keystrokes"], f"{found['empty']} ({100 * found['empty'] / found['keystrokes']:.1f}%)", found["finished_words"],
             f"{100 * found['same_top_5']:.0f}%", f"{100 * found['same_first']:.0f}%"] for arm, found in typing["arms"].items()]
    return (
        f"The {typing['queries']} benchmark queries short enough to be typed, sent letter by letter from the second letter on, with `live=1`: "
        "the word still being typed is matched as a beginning of word. A keystroke returns nothing when the letters typed so far start no indexed word "
        "(the index stores stems: between a stem and the end of its word there are spellings nothing starts with). "
        f"When a word is finished and its space not yet typed, the last two columns say how much of the top {typing['depth']} the query gets as written is already on screen, "
        "and how often its first result is. No relevance judgment is used here: this measures how steady the list is, not how good.\n\n"
        + _table(["Index", "keystrokes", "returning nothing", "finished words", f"same top {typing['depth']}", "same first result"], rows)
    )


def map_markdown(found: dict) -> str:
    """Which vectors the topic map is built on, from eval/results/map-quality.json."""
    rows = []
    for source, result in found["sources"].items():
        if not result["available"]:
            rows.append([f"`{source}`", result["role"], "not measured", "", result["reason"]])
            continue
        gain = result["gain"]
        made = result.get("made_with")
        rows.append([f"`{source}`", result["role"], f"{100 * result['mean']:.1f}%",
                     f"{gain['points']:+.1f} pt [{gain['interval_points'][0]:+.1f}, {gain['interval_points'][1]:+.1f}]" if gain else "",
                     f"{made['repo']} at {made['revision'][:12]}, {made['device']}, {made['wall_s']} s for {made['articles']} articles" if made else ""])
    rule = "\n".join(f"- {line}" for line in found["verdict"]["rule"])
    limits = "\n".join(f"- {line}" for line in found["limits"])
    return (
        f"**Verdict, by the rule fixed before the run: build the map on `{found['verdict']['source']}`.** "
        f"Snapshot `{found['snapshot_id']}`, run {found['run_at']}; {found['queries_scored']} of the {found['queries_with_enough_relevant']} queries with enough relevant articles could be scored for every source.\n\n"
        + _table(["Vectors", "role", f"same-query articles among the {found['neighbours']} nearest", f"gain over the control ({found['bootstrap']['confidence']:.0%} interval)", "made with"], rows)
        + f"\n\nThe rule:\n\n{rule}\n\nLimits:\n\n{limits}"
    )


def scale_markdown(found: dict) -> str:
    """The benchmark on the harvested corpus, from eval/results/scale.json."""
    arms = list(found["latency"])
    def rows(summary: dict, label: str) -> list[list]:
        return [[label if position == 0 else "", f"`{arm}`", summary["questions"], f"{100 * result['hit_at_10']:.1f}%", f"{result['mrr']:.3f}",
                 f"{result['gain']['points']:+.1f} pt [{result['gain']['interval_points'][0]:+.1f}, {result['gain']['interval_points'][1]:+.1f}]" if result.get("gain") else ""]
                for position, (arm, result) in enumerate(summary["arms"].items())] if summary["questions"] else []
    table = _table(["Questions", "Index", "n", "Hit@10", "MRR", "gain over the control (interval)"],
                   rows(found["summary"]["own_language"], "in the article's language") + rows(found["summary"]["in_english"], "in English, article in another language")
                   + [row for language, summary in found["by_language"].items() for row in rows(summary, f"language `{language}`")])
    speed = _table(["Index", "size", "ranking p50", "ranking p95", "slowest", "searches"],
                   [[f"`{arm}`", f"{found['index_bytes'][arm] / 1e6:.0f} MB", f"{found['latency'][arm]['p50_ms']:.1f} ms", f"{found['latency'][arm]['p95_ms']:.1f} ms", f"{found['latency'][arm]['max_ms']:.0f} ms", found["latency"][arm]["searches"]] for arm in arms])
    writer = found["writer"]
    stage = "Pilot" if writer["articles"] < config.SCALE_RULE.questions else "Full run"
    checks = ", ".join(f"{name.replace('_', ' ')}: {'yes' if passed else 'no'}" for name, passed in found["verdict"]["checks"].items())
    out = (
        f"**{stage} result on the harvested corpus, by the rule fixed before the run: `{found['verdict']['index']}`** ({checks}). "
        f"This is another corpus and another question than the judged benchmark above: {found['articles']:,} articles read from Common Crawl's news archive (snapshot `{found['snapshot_id']}`), "
        f"and questions written by a model ({writer['model']}, {writer['version']}), each from one article, kept only if the passage it cites is in that article. "
        f"Hit@10: the article is among the ten results for its question. Run {found['run_at']}; the writer cost ${writer['cost_usd']:.2f} for {writer['articles']:,} articles.\n\n{table}\n\n{speed}\n\n"
        + "The rule:\n\n" + "\n".join(f"- {line}" for line in found["verdict"]["rule"]) + "\n\nLimits:\n\n" + "\n".join(f"- {line}" for line in found["limits"])
    )
    if "map" in found:
        sources = found["map"]["own_language"]["arms"]
        out += (f"\n\n**Vectors for the map at this scale: `{found['map']['verdict']['source']}`.** Each question is embedded like the articles; Hit@10 is its article among its ten nearest. "
                + found["map"]["verdict"]["rule"].capitalize() + ".\n\n"
                + _table(["Questions", "Vectors", "n", "Hit@10", "MRR", "gain over the first (interval)"], rows(found["map"]["own_language"], "in the article's language") + rows(found["map"]["in_english"], "in English, article in another language")))
        assert sources
    return out


def results_block(paths: Paths) -> str:
    quality, perf, reindex, agent = read_json(paths.quality), read_json(paths.perf), read_json(paths.reindex), read_json(paths.agent)
    return f"{START}\n<!-- generated by `uv run newsearch report`; do not edit by hand -->\n\n{summary_markdown(quality, perf, reindex, agent)}\n\n{END}"


def results_doc(paths: Paths) -> str:
    """docs/results.md: every table, in full."""
    quality, perf, reindex, agent, map_quality, scale = read_json(paths.quality), read_json(paths.perf), read_json(paths.reindex), read_json(paths.agent), read_json(paths.map_quality), read_json(paths.scale_quality)
    parts = [
        "# Results\n\n<!-- generated by `uv run newsearch report` from eval/results/; do not edit by hand -->\n\nThe short version is in the [README](../README.md#results).",
        "## Verdict\n\n" + decision_markdown(evaluation.decide(quality, perf, reindex)),
        "## Indexing pipeline\n\n" + (pipeline_markdown(reindex) if reindex else "_No reindex recorded: `uv run newsearch reindex`._"),
        "## Relevance: the request as written\n\n" + (quality_markdown(quality) if quality else "_No relevance run recorded: `uv run newsearch eval`._"),
        "## Agent: answers through MCP\n\n" + (agent_markdown(agent) if agent else "_No agent run recorded: `uv run newsearch agent-bench`._"),
        "## Serving performance\n\n" + (perf_markdown(perf) if perf else "_No performance run recorded: `uv run newsearch bench`._"),
        "## Search as you type\n\n" + (typing_markdown(quality) if quality and quality.get("typing") else "_Not measured: `uv run newsearch eval`._"),
        "## Topic map: which vectors\n\n" + (map_markdown(map_quality) if map_quality else "_Not measured: `uv run newsearch map-bench`._"),
        "## At a hundred times the size\n\n" + (scale_markdown(scale) if scale else "_Not measured: `NEWSEARCH_ROOT=scale uv run newsearch harvest`, then `scale-bench`._"),
    ]
    return "\n\n".join(parts) + "\n"


def sync_readme(paths: Paths, check: bool) -> int:
    """Rewrites the block between the README markers and docs/results.md. With check=True,
    writes nothing and returns 1 when either does not match the result files."""
    text = paths.readme.read_text(encoding="utf-8")
    assert START in text and END in text, "README.md lost its results markers"
    updated = text[: text.index(START)] + results_block(paths) + text[text.index(END) + len(END) :]
    doc = results_doc(paths)
    current = updated == text and paths.results_doc.exists() and paths.results_doc.read_text(encoding="utf-8") == doc
    if check:
        print("README results and docs/results.md are up to date" if current else "README results or docs/results.md are stale: run `uv run newsearch report`")
        return 0 if current else 1
    paths.readme.write_text(updated, encoding="utf-8")
    paths.results_doc.parent.mkdir(parents=True, exist_ok=True)
    paths.results_doc.write_text(doc, encoding="utf-8")
    print("README results section and docs/results.md regenerated")
    return 0
