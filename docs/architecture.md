# Architecture

![How newsearch is built: surfaces, engine, files, indexing, and the benchmarks beside them](architecture.png)

A query is one SQL statement on a local file. Everything expensive (crawling, extracting, the
LLM) happens before, in a Rust binary that only writes files; Python only reads them. The code is
in three layers, imports only flow down, and a test enforces it. The figure's source is
[`figures/architecture.html`](figures/architecture.html).

## Layers

| Layer | Package | Owns | May import |
| --- | --- | --- | --- |
| 0 | `newsearch/config.py` | `Paths`, request bounds, `TOKENIZER`, the three arms, the decision rule | nothing |
| 1 | `newsearch/engine/` | Ingest, the Rust bridge, index files, ranking, disclosure, reindex | config |
| 2 | `newsearch/benchmarks/` | Relevance, performance, agent, follow-up and tuning benchmarks; reports | engine, config |
| 3 | `newsearch/surfaces/` | HTTP API and UI, MCP tools, CLI | everything below |
| — | `indexer/` (Rust) | Crawl, prune, enrich, index; the experimental search server and load generator | files only |

`tests/test_architecture.py` fails if a module imports a layer above its own, or if anything
outside `surfaces/` imports FastAPI, uvicorn or MCP. The engine knows nothing of HTTP, MCP or how
it is scored; a benchmark that needs a surface (the agent benchmark needs the MCP server) starts
it as a command, so the agent gets exactly the tools a user would.

## The two paths

![The pipeline end to end, and the default disclosure level of each surface](pipeline.gif)

How `plus_prose` turns one article into a row, and how a request finds it: [`plus-prose.png`](plus-prose.png).

**A query** (milliseconds, no network, no model)

1. A surface receives it: `GET /api/search`, the MCP `search` tool, or `newsearch search`.
2. `engine/retrieval.py` reduces a long written request to what it asks for (exclusion clauses
   and request vocabulary dropped, by rules), quotes every word, and runs one FTS5 statement:
   BM25 with the arm's column weights, ties broken by article id, in SQL.
3. `engine/disclosure.py` returns cards (L0) or cards with summaries (L1). A caller asks for one
   article's passages (L2) or full text (L3) only when it wants to read it.

**An index** (minutes, network and a local LLM, before any query)

1. `engine/ingest.py` reads the RSS feeds into `data/snapshot/articles.jsonl`; its hash is the
   corpus version.
2. The Rust binary, one subcommand per stage: `crawl` (polite, robots.txt honoured, a refusal is
   final) → `prune` (HTML to paragraphs, no model) → `enrich` (a small local LLM writes keywords)
   → `index` (one FTS5 file per arm).
3. Each stage reads files and writes files, cached and resumable. An index file is named by a
   hash of everything it contains, written to a temp file and renamed: never modified afterwards,
   which is what lets both servers map it into memory.

## Decisions

Each one: what was decided, why, what it costs, when to revisit.

| # | Decision | Why | Cost | Revisit when |
| --- | --- | --- | --- | --- |
| 1 | Indexing is a separate Rust process; the boundary with Python is the files | Batch stages need no binding layer, run and are timed alone, and the CPU-bound one uses every core | The file layout exists twice (`config.Paths`, `store::Paths`); a Rust toolchain is required | A stage must share state with the query side, e.g. an index updated in place |
| 2 | The LLM works at indexing time, never at query time | A query stays one SQL statement: no model latency, cost or outage on the hot path; its output can be read and evaluated first | No query-time rewriting or reranking | The remaining misses are vocabulary the article never contained |
| 3 | One physical index per arm, named by a hash of its inputs | The only way the control stays the control: FTS5 matches zero-weight columns, and length spans every column | Storage grows with the number of arms | An arm ships: it becomes the only index |
| 4 | Publishers' text stays in a local cache; only what was derived from it is committed | Feed summaries are syndicated, article bodies are not | `plus_prose` must be re-crawled after a clone | The corpus comes from a licensed source |
| 5 | Recall@10 on literal queries decides, by a rule written before the run | The caller reads ten cards; a rule fixed in advance keeps the control when the data is not decisive | Recall is a lower bound, and it measures the request as written, which an LLM caller rewords | The callers are people (Hit@3), or real agent traffic provides labels |
| 6 | Python ranks in production; the Rust search server stays an experiment | It serves one endpoint; disclosure, MCP and evaluation run on `retrieval.py`. Its gain exists only under concurrent load | Two implementations to keep equal: a parity test on every benchmark query | Sustained concurrent traffic, and the Rust server also backs `disclose` and MCP |
| 7 | Weights and tokenizer were tuned once, on dev, and left alone | Nothing beat the shipped setting on both dev and held-out ([`tuning.md`](tuning.md)) | — | The corpus or the callers change |

## Benchmarks

One dataset (`eval/queries.json`: requests with their intent, a dev, a held-out and an
out-of-corpus split), several questions. Each writes a result file; `report` turns result files
into the README, [`results.md`](results.md) and the Evaluation screen, and tests fail if those
are out of date.

| Benchmark | Question | How | Result file |
| --- | --- | --- | --- |
| Relevance | Does the index put the right articles in ten cards? | Recall@10, judgments made blind to the index, paired bootstrap; `decide()` applies the rule | `quality.json` |
| Performance | What does a query cost, and which server? | Ranking in-process; Python (1 and 8 processes) and Rust servers under one compiled load generator | `perf.json` |
| Agent | Does a better index give the agent a better answer? | One agent per index through MCP, same model, prompt and budget; a second model grades blind; control run twice | `agent.json` |
| Follow-up | Where does full text pay for itself? | Other corpora, a protocol written before the run; screening a name the body alone mentions | `followup.json` |
| Tuning | Would other weights or tokenizers rank better? | A rule in code before the run; chosen on dev, confirmed on held-out and on known-item questions | `tuning.json` |

## Practices, and where each is enforced

| Practice | Enforced by |
| --- | --- |
| Imports only flow down the layers | `test_architecture.py` |
| The control never moves: same ranks, same scores | `test_the_control_arm_reproduces_the_shipped_baseline_exactly` |
| One ranking definition, two servers that agree | `test_the_rust_search_server_returns_the_same_cards_on_every_benchmark_query` |
| An index file is never written twice | `test_concurrent_builds_publish_one_complete_file_and_never_touch_it_again` |
| User text never reaches FTS5 as syntax | `test_punctuation_and_fts_syntax_never_reach_the_index_as_syntax` |
| A missing input is an error with its fix, never an empty index | `ArmUnavailable`; `test_an_arm_without_its_inputs_is_unavailable_not_empty` |
| Bounds are named and fail loudly | `MAX_QUERY_CHARS` and friends raise `InvalidQuery` (HTTP 422); nothing is truncated |
| An unjudged result is unknown, not irrelevant; a human judgment beats an agent's | `test_unjudged_results_are_never_counted_as_not_relevant`, `test_human_corrections_survive_later_agent_passes` |
| Decision rules are written before the run | `config.DECISION`, `followup/PROTOCOL.md`, the rule in `tuning.py`; result files record their hash |
| No number in a doc is typed by hand | `report --check`, `followup report --check`, `tune --check` |
| Every model call names its model, budget and timeout | constants at the top of `enrich.rs`, `agentbench.py`, `followup.py`, `tuning.py` |

## Growth

| Scenario | Watch | First change if it hurts |
| --- | --- | --- |
| Corpus ×10 and beyond | Crawl and enrich time per reindex; ranking p95, which grows with the number of matching articles | Enrich only new articles (cached per article); rank ids first, then load rows; a minimum-match rule |
| Traffic ×10 | p95 at 8+ clients; CPU per 1,000 requests per server | Worker processes (indexes are read-only: no coordination); then the Rust server |
| More frequent refresh | Stage times against the refresh interval; age of the benchmark against what is served | Reload indexes on a signal instead of a restart; move the caches off the working tree |

The Evaluation screen has a cost simulator for these: it multiplies the measured cost of one
article and one query by a corpus size, an ingest rate, a rebuild rate and a traffic.

`AGENTS.md` is the single policy (code map, commands, invariants, review bar) for any agent or
engineer; `CLAUDE.md` imports it and adds only what is specific to Claude Code.
