"""`newsearch` command line. Each subcommand is a thin call into one module."""

import argparse
import json
import sys

from newsearch import config

PATHS = config.PATHS


def _ingest(_: argparse.Namespace) -> None:
    from newsearch.engine import ingest

    report = ingest.refresh(PATHS.articles, PATHS.manifest)
    failed = [f["key"] for f in report["feeds"] if f["error"]]
    print(f"snapshot {report['snapshot_id']}: {report['article_count']} articles (+{report['added']})")
    print(f"sources: {report['sources']}")
    print("the corpus changed: run `newsearch reindex`, then `eval` and `bench`")
    if failed:
        print(f"feeds that failed this run: {failed}", file=sys.stderr)


def _crawl(_: argparse.Namespace) -> None:
    from newsearch.engine import indexer

    fetched = indexer.crawl(PATHS)
    pruned = indexer.prune(PATHS)
    print(f"crawl: {fetched['statuses']} in {fetched['wall_s']:.1f} s ({fetched['requested_this_run']} requested this run)")
    print(f"prune: {pruned['with_body']} of {pruned['articles']} articles have prose, {pruned['cpu_ms_per_page']} ms CPU per page, layers {pruned['layers']}")


def _enrich(_: argparse.Namespace) -> None:
    from newsearch.engine import indexer

    report = indexer.enrich(PATHS)
    print(f"enrich {report['enrichment_id']}: {report['generated_this_run']} generated, {report['reused_from_cache']} reused, {report['failed']} failed "
          f"with {report['model']} ({report['prompt_version']}) in {report['wall_s']:.1f} s")


def _index(_: argparse.Namespace) -> None:
    from newsearch.engine import index

    keep = set()
    for variant_id in config.EXPERIMENT:
        variant = config.VARIANTS[variant_id]
        try:
            info = index.build(PATHS, variant.columns)
        except index.ArmUnavailable as reason:
            print(f"{variant_id}: unavailable, {reason}")
            continue
        keep.add(info.index_id)
        print(f"{variant_id}: {info.path.name}, {info.article_count} articles, {info.indexed_words} words indexed, {info.size_bytes} bytes, {info.build_seconds * 1000:.1f} ms")
    index.remove_stale(PATHS, keep)


def _reindex(args: argparse.Namespace) -> None:
    from newsearch.engine import pipeline
    from newsearch.benchmarks import report

    print(report.pipeline_markdown(pipeline.reindex(PATHS, network=not args.offline)))


def _serve(args: argparse.Namespace) -> None:
    import uvicorn

    # access_log is off on purpose: uvicorn's access line contains the raw query string.
    # The application emits one structured line per search instead (see api.py).
    print(f"newsearch on http://{args.host}:{args.port}", file=sys.stderr)
    uvicorn.run("newsearch.surfaces.api:create_app", factory=True, host=args.host, port=args.port, workers=1, access_log=False, log_level="warning")


def _serve_rust(args: argparse.Namespace) -> None:
    import subprocess

    from newsearch.engine import rustserver

    # Experimental: the Python app stays the reference. This server answers the search endpoint only.
    print(f"newsearch, Rust search server (experimental: /api/search and /api/health only) on http://{args.host}:{args.port}", file=sys.stderr)
    sys.exit(subprocess.call(rustserver.command(PATHS, args.host, args.port, args.workers)))


def _search(args: argparse.Namespace) -> None:
    from newsearch.engine import index, retrieval

    variant = config.VARIANTS[args.variant]
    result = retrieval.search(index.open_arm(PATHS, variant.columns), args.query, variant, args.limit)
    print(f"{result.variant.id} @ {result.corpus_version} (index {result.index_id}) in {result.retrieval_ms:.2f} ms")
    for hit in result.hits:
        matched = [k["text"] for k in hit.keywords if k["matched"]]
        print(f"{hit.rank}. [{hit.score:.3f}] {hit.title} ({hit.source}, {hit.id})" + (f"  keywords matched: {matched}" if matched else ""))


def _pending(_: argparse.Namespace) -> None:
    from newsearch.benchmarks import evaluation

    for pair in evaluation.pending(PATHS):
        print(json.dumps(pair, ensure_ascii=False))


def _judge(args: argparse.Namespace) -> None:
    from newsearch.benchmarks import evaluation

    if args.from_file:
        with open(args.from_file, encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
    else:
        if not (args.query_id and args.article_id and args.label):
            sys.exit("usage: newsearch judge QUERY_ID ARTICLE_ID {relevant,not_relevant} [--note TEXT]")
        rows = [{"query_id": args.query_id, "article_id": args.article_id, "label": args.label, "note": args.note}]
    written, kept = evaluation.record(rows, args.judge, PATHS.judgments)
    print(f"{written} judgment(s) written as '{args.judge}', {kept} human judgment(s) left untouched")


def _eval(_: argparse.Namespace) -> None:
    from newsearch.benchmarks import evaluation, report

    print(report.quality_markdown(evaluation.run(PATHS)))


def _bench(_: argparse.Namespace) -> None:
    from newsearch.benchmarks import perf, report

    print(report.perf_markdown(perf.run(PATHS)))


def _agent_bench(args: argparse.Namespace) -> None:
    from newsearch.benchmarks import agentbench, report

    try:
        result = agentbench.run(PATHS, only=set(args.only.split(",")) if args.only else None)
    except agentbench.AgentUnavailable as reason:
        sys.exit(f"newsearch agent-bench: {reason}")
    print(report.agent_markdown(result))


def _followup(args: argparse.Namespace) -> None:
    from newsearch.benchmarks import agentbench, followup

    try:
        if args.step == "build":
            for corpus in followup.CORPORA.values():
                built = followup.build(corpus)
                if corpus.feeds:  # the original snapshot keeps its own reindex.json
                    followup.snapshot.write_atomic(corpus.results / "build.json", (json.dumps(built, indent=1) + "\n").encode("utf-8"))
                print(f"{corpus.name}: " + ", ".join(f"{arm} {info['articles']} articles, {info['size_bytes'] / 1e6:.2f} MB" for arm, info in built["indexes"].items()))
        elif args.step == "pilot":
            # The committed pilot questions, re-scored: both rounds, the three needs then screening alone.
            for corpus in followup.CORPORA.values():
                for split, name in (("pilot", "pilot.json"), ("screen", "pilot-screening.json")):
                    result = followup.pilot(corpus, split)
                    recorded = json.loads((corpus.results / name).read_text(encoding="utf-8")) if (corpus.results / name).exists() else {}
                    followup.snapshot.write_atomic(corpus.results / name, (json.dumps({**recorded, **result}, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
                    for need, found in result["summary"].items():
                        if found["questions"] and need != "body":
                            print(f"{corpus.name} {need}: source article found by a reworded search, " + " / ".join(f"{arm} {found[arm]['rewritten']}" for arm in followup.ARMS) + f" of {found['questions']}")
        elif args.step == "bench":
            decided = followup.bench()["verdict"]
            print("the case holds" if decided["holds"] else "the case does not hold")
            for item in decided["checks"]:
                print(f"  {'pass' if item['passed'] else 'FAIL'}  {item['name']}: {item['detail']}")
        else:
            sys.exit(followup.report(check_only=args.check))
    except agentbench.AgentUnavailable as reason:
        sys.exit(f"newsearch followup {args.step}: {reason}")


def _tune(args: argparse.Namespace) -> None:
    from newsearch.benchmarks import agentbench, tuning

    if not args.check:
        try:
            decision = tuning.run()["decision"]
        except agentbench.AgentUnavailable as reason:
            sys.exit(f"newsearch tune: {reason}")
        print(("change to " + decision["chosen_on_dev"]) if decision["adopt"] else "keep the shipped configuration")
        for item in decision["checks"]:
            print(f"  {'pass' if item['passed'] else 'FAIL'}  {item['name']}: {item['detail']}")
    sys.exit(tuning.report(check_only=args.check))


def _mcp(args: argparse.Namespace) -> None:
    from newsearch.surfaces import mcp_server

    if (args.index is None) != (args.budget is None):
        sys.exit("newsearch mcp: --index and --budget go together (one index, a bounded number of tool calls)")
    mcp_server.main(only=args.index, budget=args.budget)


def _report(args: argparse.Namespace) -> None:
    from newsearch.benchmarks import report

    sys.exit(report.sync_readme(PATHS, check=args.check))


def main() -> None:
    parser = argparse.ArgumentParser(prog="newsearch", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="run the app on the shipped snapshot (builds missing indexes)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(run=_serve)

    rust = commands.add_parser("serve-rust", help="EXPERIMENTAL: answer /api/search from the Rust search server (same contract, same index files)")
    rust.add_argument("--host", default="127.0.0.1")
    rust.add_argument("--port", type=int, default=8001)
    rust.add_argument("--workers", type=int, help="ranking threads (default: one per core)")
    rust.set_defaults(run=_serve_rust)

    commands.add_parser("ingest", help="NETWORK: refresh the snapshot from the RSS feeds").set_defaults(run=_ingest)
    commands.add_parser("crawl", help="NETWORK: fetch article pages (polite, resumable) and extract their prose").set_defaults(run=_crawl)
    commands.add_parser("enrich", help="OLLAMA: have the small LLM write keywords for each article (cached)").set_defaults(run=_enrich)
    commands.add_parser("index", help="rebuild one index per arm from local inputs").set_defaults(run=_index)
    reindex = commands.add_parser("reindex", help="crawl, prune, enrich and index, with per-stage timings -> eval/results/reindex.json")
    reindex.add_argument("--offline", action="store_true", help="skip the crawl requests and reuse the page cache")
    reindex.set_defaults(run=_reindex)

    search = commands.add_parser("search", help="run one query from the terminal")
    search.add_argument("query")
    search.add_argument("--variant", choices=sorted(config.VARIANTS), default=config.EXPERIMENT[0])
    search.add_argument("--limit", type=int, default=config.DEFAULT_LIMIT)
    search.set_defaults(run=_search)

    commands.add_parser("pending", help="print unjudged (query, article) pairs, blind and shuffled, as JSONL").set_defaults(run=_pending)

    judge = commands.add_parser("judge", help="record a relevance judgment (human by default)")
    judge.add_argument("query_id", nargs="?")
    judge.add_argument("article_id", nargs="?")
    judge.add_argument("label", nargs="?", choices=["relevant", "not_relevant"])
    judge.add_argument("--note", default="")
    judge.add_argument("--judge", choices=["human", "agent"], default="human")
    judge.add_argument("--from-file", help="JSONL of {query_id, article_id, label, note}")
    judge.set_defaults(run=_judge)

    commands.add_parser("eval", help="run the relevance benchmark and write eval/results/quality.json").set_defaults(run=_eval)
    commands.add_parser("bench", help="run the performance benchmark and write eval/results/perf*.json").set_defaults(run=_bench)

    agent = commands.add_parser("agent-bench", help="CLAUDE: an agent answers every benchmark query through each index, a judge grades the answers -> eval/results/agent.json")
    agent.add_argument("--only", help="comma-separated query ids: a smoke test; the result file is marked partial")
    agent.set_defaults(run=_agent_bench)

    follow = commands.add_parser("followup", help="the follow-up benchmark on other corpora (followup/PROTOCOL.md): where does a full-text index pay for itself?")
    follow.add_argument("step", choices=["build", "pilot", "bench", "report"], help="build: NETWORK the first time; pilot and bench: CLAUDE, paid; report: rewrite followup/README.md")
    follow.add_argument("--check", action="store_true", help="with report: exit 1 if followup/README.md is out of date, write nothing")
    follow.set_defaults(run=_followup)

    tune = commands.add_parser("tune", help="CLAUDE (paid, small): try other tokenizers and weights against a rule fixed in tuning.py -> eval/results/tuning.json, docs/tuning.md")
    tune.add_argument("--check", action="store_true", help="exit 1 if docs/tuning.md is out of date, run nothing")
    tune.set_defaults(run=_tune)

    mcp = commands.add_parser("mcp", help="serve the engine as MCP tools over stdio, for an agent session")
    mcp.add_argument("--index", choices=sorted(config.VARIANTS), help="lock the server to one index: only `search` and `disclose`, the index is not named (agent benchmark)")
    mcp.add_argument("--budget", type=int, help="with --index: the number of tool calls allowed in the session")
    mcp.set_defaults(run=_mcp)

    report = commands.add_parser("report", help="regenerate the README results section from the result files")
    report.add_argument("--check", action="store_true", help="exit 1 if the README is out of date, write nothing")
    report.set_defaults(run=_report)

    args = parser.parse_args()
    from newsearch.engine.index import ArmUnavailable

    try:
        args.run(args)
    except ArmUnavailable as reason:
        # An operating condition, not a bug: say what is missing and how to get it.
        sys.exit(f"newsearch {args.command}: an arm of the experiment cannot be built here. {reason}")


if __name__ == "__main__":
    main()
