"""Human-readable views of the benchmark result files.

The numbers in the README and in the Evaluation screen are formatted here from quality.json and
perf.json; they are never typed by hand.
"""

import json
from pathlib import Path

from newsearch import config

START, END = "<!-- results:start -->", "<!-- results:end -->"
UNAVAILABLE = "unavailable"


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def perf_rows(perf: dict) -> list[dict]:
    """One row per measure: `values` has one entry per variant, or a single shared entry."""
    ids = list(perf["variants"])
    protocol = perf["protocol"]
    per_variant = lambda render: [render(perf["variants"][v]) for v in ids]
    reason = lambda key: f"{UNAVAILABLE}: {perf['unavailable'][key]}"
    build = perf["index_build"]

    rows = [
        {
            "measure": f"Index build, median of {build['runs']}",
            "values": [f"{build['median_ms']:.1f} ms"],
            "conditions": f"{build['article_count']} articles read from the local snapshot into a {build['size_bytes'] / 1e3:.0f} kB index; "
            f"min {build['min_ms']:.1f}, max {build['max_ms']:.1f} ms; no network in the timing",
        },
        {
            "measure": "Engine latency, p50 / p95",
            "values": per_variant(lambda v: f"{v['engine']['p50_ms']:.2f} / {v['engine']['p95_ms']:.2f} ms"),
            "conditions": f"n = {perf['variants'][ids[0]]['engine']['n']} per variant ({protocol['queries']} queries x {protocol['repetitions']}), "
            f"after {protocol['warmups']} warm-ups; monotonic clock around retrieval.search only, in-process",
        },
        {
            "measure": "Engine, first call on a new connection",
            "values": per_variant(lambda v: f"{v['first_call']['median_ms']:.2f} ms"),
            "conditions": f"median of {protocol['fresh_connections']} fresh connections; the file is in the OS page cache, so this is not a cold-disk figure",
        },
        {
            "measure": "API end to end, p50 / p95",
            "values": per_variant(lambda v: f"{v['api']['p50_ms']:.2f} / {v['api']['p95_ms']:.2f} ms"),
            "conditions": f"n = {perf['variants'][ids[0]]['api']['n']} per variant, one keep-alive client on localhost, same queries, clock stops when the full body is received",
        },
        {
            "measure": "HTTP + JSON overhead, p50",
            "values": per_variant(lambda v: f"{v['api']['overhead_p50_ms']:.2f} ms"),
            "conditions": "API p50 minus the retrieval time reported by the server in the same responses",
        },
    ]
    for clients in protocol["load_levels"]:
        level = str(clients)
        rows.append(
            {
                "measure": f"{clients} concurrent client{'s' if clients > 1 else ''}: throughput · p95 · errors",
                "values": per_variant(lambda v: f"{v['load'][level]['throughput_rps']:.0f} req/s · {v['load'][level]['p95_ms']:.2f} ms · {v['load'][level]['errors']}"),
                "conditions": f"{protocol['load_requests']} requests per variant; {protocol['load_generator']}, so throughput is a lower bound",
            }
        )
        rows.append(
            {
                "measure": f"Server CPU per 1,000 requests, {clients} client{'s' if clients > 1 else ''}",
                "values": [reason("server_cpu")] if "server_cpu" in perf["unavailable"]
                else per_variant(lambda v: f"{v['load'][level]['cpu_s_per_1k_requests']:.2f} CPU-s"),
                "conditions": "user + system CPU seconds of the single server process, divided by successful requests",
            }
        )
    rows += [
        {
            "measure": "Server memory (RSS), idle to peak",
            "values": [reason("server_rss")] if "server_rss" in perf["unavailable"]
            else [f"{perf['server_rss_idle_mb']:.0f} to {perf['server_rss_peak_mb']:.0f} MB"],
            "conditions": "one uvicorn process; idle = started, before the first search; peak sampled every 50 ms across the whole run",
        },
        {
            "measure": "External calls per search",
            "values": [f"{perf['external_calls_per_search']['network']} network · {perf['external_calls_per_search']['model']} model"],
            "conditions": "a search is one SQL statement on a local file; there is no per-query fee to estimate",
        },
    ]
    return rows


def perf_markdown(perf: dict) -> str:
    ids = list(perf["variants"])
    env = perf["environment"]
    rows = [[r["measure"], *(r["values"] if len(r["values"]) > 1 else r["values"] * len(ids)), r["conditions"]] for r in perf_rows(perf)]
    return (
        f"**Performance** — snapshot `{perf['snapshot_id']}`, run {perf['run_at']} on {env['cpu']} "
        f"({env['cores']} cores, {env['memory_gb']} GB), Python {env['python']}, SQLite {env['sqlite']}, "
        f"FastAPI {env['fastapi']}, uvicorn {env['uvicorn']}. Localhost reference point, not a capacity promise.\n\n"
        + _table(["Measure", *ids, "Conditions"], rows)
    )


def quality_markdown(quality: dict) -> str:
    control, candidate = quality["control"], quality["candidate"]
    judged = quality["judgments"]

    def line(name: str, key: str) -> list[str]:
        s = quality["summary"][key]
        share = lambda v: f"{s['hit_at_3'][v]}/{s['eligible']}" + (f" ({100 * s['hit_at_3'][v] / s['eligible']:.0f}%)" if s["eligible"] else "")
        o = s["outcomes"]
        return [
            name, share(control), share(candidate), f"{s['eligible']} of {s['queries']}",
            f"{o['gain']} / {o['tie']} / {o['regression']}", str(o["incomplete"]),
            f"{s['relevant_in_top'][control]} → {s['relevant_in_top'][candidate]} of {s['results_in_top'][control]}",
        ]

    summary = _table(
        ["Queries", f"Hit@3 {control}", f"Hit@3 {candidate}", "eligible", "gain / tie / regression", "incomplete", "relevant in top 5"],
        [line("All in-corpus", "in_corpus"), line("Development", "dev"), line("Held out", "holdout")],
    )
    show = lambda value: "incomplete" if value is None else value
    changes = lambda q: " · ".join(f"{q[k]} {k}" for k in ("moved", "entered") if q[k]) or "identical"
    in_corpus = [q for q in quality["queries"] if q["split"] != "out_of_corpus"]
    per_query = _table(
        ["id", "split", "query", "first relevant", "relevant in top 5", "top-5 changes", "outcome"],
        [
            [
                q["id"], q["split"], q["query"],
                f"{q['variants'][control]['first_relevant_rank']} → {q['variants'][candidate]['first_relevant_rank']}",
                f"{show(q['variants'][control]['relevant_in_top'])} → {show(q['variants'][candidate]['relevant_in_top'])}",
                changes(q), q["outcome"],
            ]
            for q in in_corpus
        ],
    )
    out_of_corpus = _table(
        ["id", "out-of-corpus query", f"results returned ({control} / {candidate})", "judged relevant"],
        [
            [
                q["id"], q["query"],
                f"{len(q['variants'][control]['results'])} / {len(q['variants'][candidate]['results'])}",
                f"{show(q['variants'][control]['relevant_in_top'])} / {show(q['variants'][candidate]['relevant_in_top'])}",
            ]
            for q in quality["queries"] if q["split"] == "out_of_corpus"
        ],
    )
    return (
        f"**Relevance** — `{control}` {quality['variants'][control]['weights']} vs `{candidate}` {quality['variants'][candidate]['weights']}, "
        f"top {quality['depth']}, snapshot `{quality['snapshot_id']}` ({quality['article_count']} articles), run {quality['run_at']}. "
        f"{judged['pooled_pairs']} pooled (query, article) pairs: {judged['agent']} judged by the agent, {judged['human']} by a human, {judged['unjudged']} unjudged.\n\n"
        f"{summary}\n\n{per_query}\n\n{out_of_corpus}"
    )


def results_block() -> str:
    quality, perf = read_json(config.QUALITY_PATH), read_json(config.PERF_PATH)
    parts = [
        quality_markdown(quality) if quality else "_No relevance run recorded: `uv run newsearch eval`._",
        perf_markdown(perf) if perf else "_No performance run recorded: `uv run newsearch bench`._",
    ]
    return f"{START}\n<!-- generated by `uv run newsearch report`; do not edit by hand -->\n\n" + "\n\n".join(parts) + f"\n\n{END}"


def sync_readme(check: bool) -> int:
    """Rewrites the block between the README markers. With check=True, writes nothing and
    returns 1 when the README does not match the result files."""
    text = config.README_PATH.read_text(encoding="utf-8")
    assert START in text and END in text, "README.md lost its results markers"
    updated = text[: text.index(START)] + results_block() + text[text.index(END) + len(END) :]
    if check:
        print("README results are up to date" if updated == text else "README results are stale: run `uv run newsearch report`")
        return 0 if updated == text else 1
    config.README_PATH.write_text(updated, encoding="utf-8")
    print("README results section regenerated")
    return 0
