"""`newsearch` command line. Each subcommand is a thin call into one module."""

import argparse
import json
import sys

from newsearch import config


def _ingest(_: argparse.Namespace) -> None:
    from newsearch import index, ingest

    report = ingest.refresh(config.ARTICLES_PATH, config.MANIFEST_PATH)
    failed = [f["key"] for f in report["feeds"] if f["error"]]
    index.ensure(config.ARTICLES_PATH, config.INDEX_DIR)
    print(f"snapshot {report['snapshot_id']}: {report['article_count']} articles (+{report['added']})")
    print(f"sources: {report['sources']}")
    if failed:
        print(f"feeds that failed this run: {failed}", file=sys.stderr)


def _index(_: argparse.Namespace) -> None:
    from newsearch import index

    info = index.build(config.ARTICLES_PATH, config.INDEX_DIR)
    index.ensure(config.ARTICLES_PATH, config.INDEX_DIR)
    print(f"index {info.path.name}: {info.article_count} articles, {info.size_bytes} bytes, {info.build_seconds * 1000:.1f} ms")


def _serve(args: argparse.Namespace) -> None:
    import uvicorn

    # access_log is off on purpose: uvicorn's access line contains the raw query string.
    # The application emits one structured line per search instead (see api.py).
    print(f"newsearch on http://{args.host}:{args.port}", file=sys.stderr)
    uvicorn.run("newsearch.api:create_app", factory=True, host=args.host, port=args.port, workers=1, access_log=False, log_level="warning")


def _search(args: argparse.Namespace) -> None:
    from newsearch import index, retrieval

    snapshot_id = index.ensure(config.ARTICLES_PATH, config.INDEX_DIR)
    result = retrieval.search(
        index.open_index(config.INDEX_DIR, snapshot_id), args.query, config.VARIANTS[args.variant], args.limit
    )
    print(f"{result.variant.id} @ {result.corpus_version} in {result.retrieval_ms:.2f} ms")
    for hit in result.hits:
        print(f"{hit.rank}. [{hit.score:.3f}] {hit.title} ({hit.source}, {hit.id})")


def _pending(_: argparse.Namespace) -> None:
    from newsearch import evaluation

    for pair in evaluation.pending():
        print(json.dumps(pair, ensure_ascii=False))


def _judge(args: argparse.Namespace) -> None:
    from newsearch import evaluation

    if args.from_file:
        with open(args.from_file, encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
    else:
        if not (args.query_id and args.article_id and args.label):
            sys.exit("usage: newsearch judge QUERY_ID ARTICLE_ID {relevant,not_relevant} [--note TEXT]")
        rows = [{"query_id": args.query_id, "article_id": args.article_id, "label": args.label, "note": args.note}]
    written, kept = evaluation.record(rows, judge=args.judge)
    print(f"{written} judgment(s) written as '{args.judge}', {kept} human judgment(s) left untouched")


def _eval(_: argparse.Namespace) -> None:
    from newsearch import evaluation, report

    result = evaluation.run()
    print(report.quality_markdown(result))


def _bench(_: argparse.Namespace) -> None:
    from newsearch import perf, report

    print(report.perf_markdown(perf.run()))


def _report(args: argparse.Namespace) -> None:
    from newsearch import report

    sys.exit(report.sync_readme(check=args.check))


def main() -> None:
    parser = argparse.ArgumentParser(prog="newsearch", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="run the app on the shipped snapshot (builds the index if missing)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(run=_serve)

    commands.add_parser("ingest", help="NETWORK: refresh the snapshot from the feeds, then rebuild the index").set_defaults(run=_ingest)
    commands.add_parser("index", help="rebuild the index from the local snapshot").set_defaults(run=_index)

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

    report = commands.add_parser("report", help="regenerate the README results section from the result files")
    report.add_argument("--check", action="store_true", help="exit 1 if the README is out of date, write nothing")
    report.set_defaults(run=_report)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
