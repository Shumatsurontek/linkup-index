# AGENTS.md

Operational source of truth for coding agents and engineers working in this repo.
`README.md` explains the product and its results; `docs/architecture.md` explains why it is
built this way. If this file and the code disagree, the code wins and this file must be fixed.

## Code map

Two languages, one boundary: **files**. The indexing stages are a Rust binary; everything that
answers a query is Python. They share no code, only the files under `data/` and their layout
(`config.Paths` in Python, `store::Paths` in Rust).

Rust, `indexer/src/` — one module per stage, one subcommand each, a JSON report on stdout:

| File | Owns | Notes |
| --- | --- | --- |
| `store.rs` | Paths, hashing, atomic writes, canonical JSONL | Mirrors `config.Paths` and `snapshot.py` |
| `crawl.rs` | Stage 2: article URL → `data/pages/<id>.html.gz` | Network. Polite, bounded, resumable |
| `prune.rs` | Stage 3: HTML → prose in `data/bodies/`, summary in `data/snapshot/crawl.jsonl` | No model. Deterministic cascade |
| `enrich.rs` | Stage 4: small LLM → `data/snapshot/keywords.jsonl` | Ollama. The only code that calls a model at indexing time |
| `index.rs` | Stage 5: one FTS5 file per set of indexed columns | Index files are immutable |
| `main.rs` | Argument parsing, exit codes (3 = an arm's inputs are missing) | |

Python, `src/newsearch/`:

| File | Owns | Notes |
| --- | --- | --- |
| `config.py` | `Paths`, request bounds, `TOKENIZER`, `VARIANTS`, `EXPERIMENT`, `DECISION` | The experiment and its decision rule are defined here and nowhere else |
| `snapshot.py` | Canonical JSONL, `snapshot_id = sha256(file)[:12]`, atomic writes | |
| `ingest.py` | Stage 1: feeds → `data/snapshot/articles.jsonl` | Network |
| `indexer.py` | Runs the Rust binary (builds it when its sources are newer), reads its report | **No stage logic here** |
| `index.py` | Opening, naming and garbage-collecting index files | The read side of stage 5 |
| `retrieval.py` | Stage 6: `query_terms` (request focusing), `match_expression`, `search()` | **Only place that ranks** |
| `disclosure.py` | Stage 7: levels L0 to L3, passage selection, token estimates | |
| `pipeline.py` | `reindex()` (orders and times stages 2 to 5), `trace()` | Writes `eval/results/reindex.json` |
| `evaluation.py` | Runs, blind pool, judgments, metrics, bootstrap, `decide()` | Metrics are pure functions |
| `agentqueries.py` | Benchmark requests written by a second model | Run once per benchmark extension |
| `perf.py` | Query-side benchmark, `perf-raw.json` → `perf.json` | |
| `report.py` | Formats result files for the README and the UI; `unit_costs` for the simulator | |
| `api.py` | JSON endpoints and static files | One structured log line per search |
| `mcp_server.py` | The same engine as MCP tools (stdio) | Calls the modules the API calls |
| `cli.py` | `newsearch <command>` | Thin dispatch |
| `static/` | `index.html`, `app.js`, `styles.css`, `fonts/` | No build step, no external asset |

Request path: `GET /api/search` → `api.search_endpoint` → `retrieval.search` → one SQL statement.
Every function that reads or writes files takes a `config.Paths`; tests pass a temp root.

## Commands

```sh
uv sync                                # install (Python 3.12, dev group included)
cargo build --release --manifest-path indexer/Cargo.toml   # optional: `indexer.py` does it on first use
uv run pytest                          # Python tests + `cargo test`; local servers only, no network, no Ollama
uv run newsearch serve --port 8000     # offline; builds the indexes whose inputs are present
uv run newsearch mcp                   # the engine as MCP tools over stdio (see .mcp.json)
uv run newsearch reindex               # NETWORK + OLLAMA: crawl, prune, enrich, index -> reindex.json
uv run newsearch reindex --offline     # same, from the local page cache
uv run newsearch crawl                 # NETWORK: stages 2 and 3 only
uv run newsearch enrich                # OLLAMA: stage 4 only (cached per article, prompt and model)
uv run newsearch index                 # stage 5 only
uv run newsearch eval                  # relevance benchmark  -> eval/results/quality.json
uv run newsearch bench                 # performance benchmark -> eval/results/perf.json, perf-raw.json
uv run newsearch report                # rewrite the README results block
uv run newsearch report --check        # exit 1 if the README block is out of date
uv run newsearch pending               # unjudged pairs (JSONL, blind order)
uv run newsearch judge QID AID relevant|not_relevant [--note TEXT] [--judge agent] [--from-file F]
uv run newsearch ingest                # NETWORK: refresh the snapshot. Invalidates everything derived.
```

`enrich` needs Ollama running with the model named in `indexer/src/enrich.rs` (`MODEL`).
A Rust toolchain is required: there is no Python fallback for stages 2 to 5.
`eval` and `bench` need all three arms, hence the local prose cache (`crawl`).

## Invariants

Two languages
- A stage has exactly one implementation. Do not re-implement stage logic in `indexer.py` or
  anywhere in Python; change the Rust and its tests.
- The file layout is the contract. A change to it is made in `config.Paths` and `store::Paths` together.
- `TOKENIZER` exists on both sides; `index.open_index` asserts they agree.

Arms and ranking
- An arm is `(columns, weights)`. Arms share the snapshot, tokenizer, query construction and
  tie-break, and differ only by which text is indexed.
- **One physical index per column set.** Never implement an arm as a zero weight on a shared
  table: FTS5 still returns rows that match only in that column, and document length spans all
  indexed columns.
- The control arm must reproduce `tests/golden_control.json` exactly, ranks and scores.
- `bm25()` is negative; best is most negative. Order is `score ASC, id ASC`, decided in SQL. Never re-rank in Python.
- Indexed columns come first in the FTS5 table, in the arm's order: `bm25()` weights are positional.
- User text never reaches `MATCH` as syntax: it is reduced to letter/digit tokens, each quoted,
  joined with `OR`, and bound as a parameter.
- A query of `REQUEST_MIN_WORDS` or more is a written request: `retrieval.focus` drops its
  exclusion clauses and request vocabulary before ranking. Rules only, no model at query time,
  shared by every arm. Shorter queries are ranked as typed.
- Bounds (`MAX_QUERY_CHARS`, `MAX_QUERY_TOKENS`, `MAX_LIMIT`, `MAX_OFFSET`) are enforced in
  `retrieval.search` and raise `InvalidQuery` (HTTP 422). Nothing is silently truncated.

Data
- `article.id = sha256(canonical_url)[:16]`. Dedup is by id only. `merge` is first-seen-wins.
- `snapshot_id` is the hash of `articles.jsonl`. `index_id` hashes the snapshot, the columns, the
  tokenizer and the exact inputs of those columns (`keywords.jsonl`, `crawl.jsonl`).
- **Publishers' full text is never committed.** `data/pages/` and `data/bodies/` are gitignored
  caches. `crawl.jsonl` commits only status, sizes and a hash of each body.
- An arm whose inputs are missing raises `ArmUnavailable` with the command that fixes it. It is
  never served as an empty index.
- An index file is never modified after it is renamed into place.

Crawl
- `robots.txt` is honoured; one connection per host with a pause; a request has a total deadline.
- A refusal (401, 403, 451) is final: no retry, no other User-Agent, no headless browser.
- Every article ends with a recorded status. A host that keeps timing out is dropped for the run.

Enrich
- Every sampling and budget parameter is named in `enrich.rs` and sent on each call.
- `PROMPT_VERSION` changes whenever the prompt changes. **Do not tune the prompt on benchmark
  results**; a new prompt is a new experiment and needs a new relevance run.
- A failed article is stored with `error` set and counted. Keywords are never silently empty.

Evaluation
- The decision metric is Recall@10: of the articles judged relevant for a query, the share in
  the ten results an agent is shown. It is a lower bound (see below) and is labelled as one.
- A run (what each arm returned) is data; scoring is a pure function of a run and the judgments.
  `run-previous.json` is the system before the last change, re-scored at every `eval`.
- Every rate is computed on the queries determined for all arms: same set for every arm.
- An unjudged result is `None`, never "not relevant". Unknown ranks are `incomplete`.
- A `human` judgment is never overwritten by an `agent` one.
- Articles are judged to depth `EVAL_DEPTH = 5`; recall is read at `RECALL_DEPTH = 10` against
  the judged-relevant set. An unjudged result in ranks 6 to 10 counts for nothing, either way.
- `config.DECISION` is fixed before a run. `evaluation.decide` applies it; a missing measurement fails its check.
- Every result file carries the snapshot and index ids; the UI flags any mismatch with what is served.

Operations
- Raw query text is not logged. `NEWSEARCH_LOG_QUERIES=1` enables it for local debugging.
  Keep uvicorn's access log off: it prints the query string.

## Benchmark protocol

Relevance (`evaluation.py`)
1. Queries live in `eval/queries.json` with a `split` (`dev`, `holdout`, `out_of_corpus`) and a
   `kind` (`keyword`, `natural`, `paraphrase`, `long`, `agent`). Write new ones from titles and
   summaries, before looking at keywords or results. Never edit a query after seeing its results.
   `agent` queries are written by a second model (`agentqueries.draft`), never by the model that
   writes keywords.
   Before changing an arm, `evaluation.freeze_run(paths, note)` so the change has a "before".
2. `newsearch pending` lists the union of every arm's top 5 per query, deduplicated, ordered by
   `sha256(query_id:article_id)`. It shows intent, source, title, summary and the lead of the
   prose; not the arm, rank, score or keywords.
3. Judge each pair against the query's `intent`. Add a `note` when the call is ambiguous.
4. `newsearch judge --judge agent --from-file <jsonl>` for an agent pass; plain `newsearch judge` for a human correction.
5. `newsearch eval`. Intervals are a paired bootstrap over queries (`DECISION.bootstrap_draws`, fixed seed).

Performance (`perf.py`, constants at the top of the file)
- All benchmark queries, 50 warm-ups, 50 repetitions in-process and 20 over HTTP, arms rotated.
- Engine time is measured around `retrieval.search` and kept per query, to read it against query
  length. API time, load (1 and 8 clients), CPU and RSS are measured on a separate server process.
- Indexing cost is measured by `pipeline.reindex`, per stage. The crawl is network-bound and the
  LLM is GPU-bound, so both report wall time and CPU time separately.
- Do not compare numbers across machines; the result files record the machine and versions.

## Generated files

| File | Written by | Commit it? |
| --- | --- | --- |
| `data/snapshot/articles.jsonl`, `manifest.json` | `ingest` | yes |
| `data/snapshot/crawl.jsonl` | `crawl`, `reindex` | yes |
| `data/snapshot/keywords.jsonl` | `enrich`, `reindex` | yes |
| `data/pages/`, `data/bodies/`, `data/index/` | `crawl`, `index`, `serve` | **no** (gitignored) |
| `eval/judgments.jsonl` | `judge` | yes |
| `eval/results/reindex.json` | `reindex` | yes |
| `eval/results/run-previous.json` | `evaluation.freeze_run` | yes |
| `indexer/target/` | `cargo build` | **no** (gitignored) |
| `eval/results/quality.json` | `eval` | yes |
| `eval/results/perf.json`, `perf-raw.json` | `bench` | yes |
| README block between `<!-- results:start/end -->` | `report` | yes, never by hand |

## Adding an arm

1. Register a `Variant` in `config.VARIANTS` and add it to `config.EXPERIMENT` (control first).
   A new column needs a loader in `indexer/src/index.rs` (`load_rows`, `INDEXABLE`) and must be
   listed in `config.INDEXABLE_COLUMNS`.
2. `uv run newsearch index`, then `uv run newsearch pending`: judge the newly pooled pairs, blind.
3. `uv run newsearch eval && uv run newsearch bench && uv run newsearch report`.
4. Add a case to `test_each_arm_only_sees_its_own_text`.

The UI, both benchmarks and the verdict read `EXPERIMENT`; nothing else needs to change.

## Ready for review

- `uv run pytest` passes.
- If `config.py`, `retrieval.py`, anything under `indexer/src/` or any file under
  `data/snapshot/` changed: `eval` and `bench` were re-run and `uv run newsearch report --check` passes.
- No measured number in a doc or comment was typed by hand; no claim goes beyond what a result file shows.
- New bounds are named constants; new failure paths are recorded or logged, not swallowed.
- Commands quoted in `README.md` and here were run as written.
