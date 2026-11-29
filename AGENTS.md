# AGENTS.md

Operational source of truth for coding agents and engineers working in this repo.
`README.md` explains the product and its results; `docs/architecture.md` explains why it is
built this way. If this file and the code disagree, the code wins and this file must be fixed.

## Code map

All code is in `src/newsearch/`. One module per boundary; no module below imports one above it.

| File | Owns | Notes |
| --- | --- | --- |
| `config.py` | Paths, request bounds, `TOKENIZER`, `VARIANTS`, `EXPERIMENT` | The experiment is defined here and nowhere else |
| `snapshot.py` | Canonical JSONL, `snapshot_id = sha256(file)[:12]`, atomic writes | |
| `ingest.py` | Feeds → normalized articles → snapshot | **Only module that uses the network** |
| `index.py` | Snapshot → `data/index/news-<snapshot_id>.sqlite` (FTS5) | Index files are immutable |
| `retrieval.py` | `tokenize`, `match_expression`, `search()` | **Only place that ranks** |
| `evaluation.py` | Blind pool, judgments, metrics, `quality.json` | Metrics are pure functions |
| `perf.py` | Performance benchmark, `perf-raw.json` → `perf.json` | |
| `report.py` | Formats result files for the README and the Evaluation screen | |
| `api.py` | `/api/health`, `/api/search`, `/api/benchmark`, static files | One structured log line per search |
| `cli.py` | `newsearch <command>` | Thin dispatch |
| `static/` | `index.html`, `app.js`, `styles.css` | No build step, no external asset |

Request path: `GET /api/search` → `api.search_endpoint` → `retrieval.search` → one SQL statement.

## Commands

```sh
uv sync                              # install (Python 3.12, dev group included)
uv run pytest                        # must pass before any review
uv run newsearch serve --port 8000   # offline, shipped snapshot
uv run newsearch eval                # relevance benchmark  -> eval/results/quality.json
uv run newsearch bench               # performance benchmark -> eval/results/perf.json, perf-raw.json
uv run newsearch report              # rewrite the README results block from those files
uv run newsearch report --check      # exit 1 if the README block is out of date
uv run newsearch pending             # unjudged pairs (JSONL, blind order)
uv run newsearch judge QID AID relevant|not_relevant [--note TEXT] [--judge agent] [--from-file F]
uv run newsearch index               # rebuild the index from the local snapshot
uv run newsearch ingest              # NETWORK: refresh snapshot + index. Invalidates results.
```

## Invariants

Ranking
- Variants differ **only** by `(title_weight, summary_weight)`. Snapshot, tokenizer, query
  construction and tie-break are shared. A variant that needs more is a schema change to
  `Variant` and must keep the rest shared.
- `bm25()` is negative; best is most negative. Order is `score ASC, id ASC`, decided in SQL. Never re-rank in Python.
- FTS5 column order is `title, summary` first: `bm25(articles, w_title, w_summary)` is positional.
- User text never reaches `MATCH` as syntax: it is reduced to letter/digit tokens, each quoted,
  joined with `OR`, and bound as a parameter.
- Bounds (`MAX_QUERY_CHARS`, `MAX_QUERY_TOKENS`, `MAX_LIMIT`, `MAX_OFFSET`) are enforced in
  `retrieval.search` and raise `InvalidQuery` (HTTP 422). Nothing is silently truncated.

Data
- `article.id = sha256(canonical_url)[:16]`. Dedup is by id only. Two publishers covering the
  same event are two articles.
- `merge` is first-seen-wins on content: judgments were made on that title and summary.
- `articles.jsonl` is sorted by id with canonical JSON. `snapshot_id` is the hash of its bytes.
  `manifest.json` is descriptive; no code path trusts it.
- An index file is never modified after it is renamed into place.

Evaluation
- Every comparison uses one snapshot and one eligible query set for both variants.
- An unjudged result is `None`, never "not relevant". Unknown ranks are `incomplete`.
- A `human` judgment is never overwritten by an `agent` one.
- No recall, and no metric over more than the judged depth (`EVAL_DEPTH = 5`).
- Every result file carries `snapshot_id`; the UI flags results whose snapshot is not the one served.

Operations
- Raw query text is not logged. `NEWSEARCH_LOG_QUERIES=1` enables it for local debugging.
  Keep uvicorn's access log off: it prints the query string.

## Benchmark protocol

Relevance (`evaluation.py`)
1. `newsearch pending` lists the union of both variants' top 5 per query, deduplicated, ordered by
   `sha256(query_id:article_id)`. It shows intent, title, summary and source; not variant, rank or score.
2. Judge each pair against the query's `intent`. Add a `note` when the call is ambiguous.
3. `newsearch judge --judge agent --from-file <jsonl>` for an agent pass; plain `newsearch judge` for a human correction.
4. `newsearch eval`. Queries are split `dev` / `holdout` / `out_of_corpus` in `eval/queries.json`;
   do not edit a query after looking at its results, add a new one instead.

Performance (`perf.py`, constants at the top of the file)
- Same 14 queries, 50 warm-ups, 100 repetitions, variants interleaved (ABBA under load).
- Engine time is measured in-process around `retrieval.search`; API time from a localhost client;
  the two are reported separately. Load levels: 1 and 8 clients, 2,000 requests per variant each.
- RSS and CPU are those of the single server process (psutil). Without psutil they are reported as `unavailable` with the reason.
- Do not compare numbers across machines; `perf.json` records the machine and versions.

## Generated files

| File | Written by | Commit it? |
| --- | --- | --- |
| `data/snapshot/articles.jsonl`, `manifest.json` | `newsearch ingest` | yes |
| `data/index/news-*.sqlite` | `serve`, `index`, `eval`, `bench` | no (gitignored) |
| `eval/judgments.jsonl` | `newsearch judge` | yes |
| `eval/results/quality.json` | `newsearch eval` | yes |
| `eval/results/perf.json`, `perf-raw.json` | `newsearch bench` | yes |
| README block between `<!-- results:start/end -->` | `newsearch report` | yes, never by hand |

## Adding a variant

1. Register it in `config.VARIANTS` and point `config.EXPERIMENT` at `(control, candidate)`.
2. `uv run newsearch pending`: judge the newly pooled pairs, blind.
3. `uv run newsearch eval && uv run newsearch bench && uv run newsearch report`.
4. If it needs more than column weights, extend `Variant` and `retrieval._SQL` together and add a
   test next to `test_title_weight_is_the_only_thing_that_changes_the_order`.

The UI and both benchmarks read `EXPERIMENT`; nothing else needs to change.

## Ready for review

- `uv run pytest` passes.
- If `config.py`, `retrieval.py`, `index.py` or the snapshot changed: `eval` and `bench` were
  re-run and `uv run newsearch report --check` passes.
- No number in a doc or comment was typed by hand; no claim goes beyond what a result file shows.
- New bounds are named constants; new failure paths are logged with `request_id`, not swallowed.
- Commands quoted in `README.md` and here were run as written.
