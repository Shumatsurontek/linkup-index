# newsearch

A news search engine over a frozen snapshot of 795 articles from 12 English-language
publishers, built to compare three ways of indexing the same articles for a caller that is an
agent:

| Index | What is indexed | Extra work at indexing time |
| --- | --- | --- |
| `summary_only` (control) | title + RSS summary | none |
| `plus_prose` | + the article text, crawled and extracted | crawl, extraction |
| `plus_keywords` | + search terms written by a small local LLM | crawl, extraction, LLM |

```
feeds ─▶ crawl ─▶ prune ─▶ enrich (small LLM) ─▶ index ─▶ search ─▶ disclose
Python   └──────────── Rust binary ───────────────────┘   └──── Python ────┘
```

An agent sends a request, gets ten result cards, and asks for the text of an article only when
it wants to read it. Search is BM25 in SQLite FTS5: one SQL statement on a local file, no
network and no model at query time. The LLM (`gemma4-e2b`, through Ollama) runs at indexing
time only.

What is in the repository:

- the indexing pipeline (`indexer/`, Rust) and the committed snapshot it produced;
- the search engine, as an HTTP API with a four-screen UI and as MCP tools (`src/newsearch/`, Python);
- three benchmarks, their result files, and the rule that picks an index from them;
- an experimental Rust server for the search endpoint, measured against the Python one.

## Run it

Requires [uv](https://docs.astral.sh/uv/) and a Rust toolchain ([rustup](https://rustup.rs)).
The first command that needs an index compiles the indexer (about a minute, once).

```sh
uv sync
uv run newsearch serve          # http://127.0.0.1:8000, offline
uv run pytest                   # no network, no model
```

After a clone, `summary_only` and `plus_keywords` build from committed files. Article text is
never committed, so `plus_prose` and the two deepest disclosure levels are reported as
unavailable until you fetch it:

```sh
uv run newsearch crawl          # NETWORK: ~2 min, polite, resumable; honours robots.txt and refusals
```

Screens: **Search**, **Compare** (the three indexes on one request), **Pipeline** (one article
followed from its feed to what a caller receives) and **Evaluation** (the verdict, the
benchmarks, a cost simulator).

As MCP tools: a Claude Code session opened in this repository gets the `newsearch` server from
`.mcp.json` (`search`, `compare_indexes`, `disclose`, `benchmark`).

## Reproduce the benchmarks

All three read `eval/queries.json` (60 queries: 52 answered by the corpus, 8 that are not) and
need the three indexes, hence `crawl` first. Each writes a file under `eval/results/`;
`uv run newsearch report` regenerates the Results section below from those files.

**1. Relevance** — does the index put the right articles in the ten cards?

```sh
uv run newsearch eval           # offline, seconds -> eval/results/quality.json
```

Scores each index on Recall@10 against the judgments in `eval/judgments.jsonl`, with a paired
bootstrap interval. To extend the judgments: `uv run newsearch pending` lists unjudged
(query, article) pairs without saying which index returned them; `uv run newsearch judge` records one.

**2. Serving performance, Python and Rust** — what does a search cost?

```sh
uv run newsearch bench          # offline, ~1 min -> eval/results/perf.json, perf-raw.json
```

Measures ranking time in-process, then starts three servers that answer the same
`/api/search` and drives them in turn with one compiled load generator, at 1 and 8 clients:
the Python app in one process (what `serve` runs), the same app in 8 worker processes, and the
Rust server. Reports throughput, p50/p95, server CPU per 1,000 requests and memory.
`uv run pytest -k rust_search_server` checks that the Rust server returns exactly what the
Python API returns on every benchmark query. Numbers depend on the machine; the result file
records it.

**3. Agent answers, through MCP** — does a better index change what the agent answers?

```sh
uv run newsearch agent-bench    # NETWORK, PAID MODEL: ~10 min -> eval/results/agent.json
```

Needs the [Claude Code](https://claude.com/claude-code) command line, logged in. For each query
and each index, a headless agent (`claude -p`, built-in tools off) is attached to
`newsearch mcp --index <index> --budget 6`: two tools, `search` and `disclose`, six calls at
most, and no way to tell which index it is on. `disclose` returns the same article text
whatever the index. A second model grades every answer against the query's intent and against
what the agent retrieved, without knowing the index. The control is run twice, so that a
difference between two indexes can be compared with the difference between two runs of the
same one. That is 240 agent sessions and 240 grades; the cost per answer is in the results
table, the judge's total in `agent.json`. Finished runs are cached in `data/agent/` (gitignored:
transcripts quote the articles), so an interrupted run resumes and a second run costs nothing.
`--only q01,p06` runs a few queries as a smoke test. Model names, prompts and budgets are
constants at the top of `src/newsearch/agentbench.py`.

**Re-running the indexing pipeline** (not needed for the benchmarks above):

```sh
uv run newsearch reindex            # NETWORK + OLLAMA: crawl, prune, enrich, index (~15 min) -> eval/results/reindex.json
uv run newsearch reindex --offline  # same, from the local page cache
```

## Commands

| Command | What it does |
| --- | --- |
| `uv run newsearch serve [--port 8000]` | The app; builds any index whose inputs are present |
| `uv run newsearch serve-rust [--port 8001]` | **Experimental.** `/api/search` and `/api/health` from the Rust server |
| `uv run newsearch mcp` | The engine as MCP tools over stdio |
| `uv run newsearch mcp --index plus_prose --budget 6` | The same, locked to one index and a number of tool calls |
| `uv run newsearch search "tariffs" --variant plus_keywords` | One query from the terminal |
| `uv run newsearch crawl` / `enrich` / `index` | One indexing stage (each is cached and resumable) |
| `uv run newsearch eval` / `bench` / `agent-bench` | The three benchmarks |
| `uv run newsearch report [--check]` | Regenerate the Results section (`--check`: verify only) |
| `uv run newsearch pending` / `judge` | List unjudged pairs, record a judgment |
| `uv run newsearch ingest` | **Network.** Refresh the snapshot from the feeds (invalidates everything derived) |

## Results

<!-- results:start -->
<!-- generated by `uv run newsearch report`; do not edit by hand -->

**Verdict: ship `plus_prose`** — plus_prose passes every check and is the cheapest to index of those that do.

The rule, fixed in `config.py` before the run. A candidate replaces the control only if:
- the 95% interval of its Recall@10 gain over the control, on all in-corpus queries, is entirely above zero
- its Recall@10 on the held-out queries is not below the control's
- its engine p95 stays under 10 ms
- if several arms pass, the one that is cheapest to index wins; if none passes, the control stays

| Arm | Check | Result | Measured |
| --- | --- | --- | --- |
| `plus_prose` | Recall@10 gain, all in-corpus queries | pass | +10.6 pt, interval [+3.8, +18.2] |
| `plus_prose` | Recall@10 on held-out queries | pass | 97% vs 87% on 24 queries |
| `plus_prose` | Engine p95 under the ceiling | pass | 2.18 ms, ceiling 10 ms |
| `plus_keywords` | Recall@10 gain, all in-corpus queries | pass | +6.9 pt, interval [+2.2, +12.5] |
| `plus_keywords` | Recall@10 on held-out queries | pass | 94% vs 87% on 24 queries |
| `plus_keywords` | Engine p95 under the ceiling | pass | 1.22 ms, ceiling 10 ms |

**Indexing pipeline** — full reindex of snapshot `6f1d24c647e2`, run 2026-12-01T11:31:51Z, 890 s end to end.

| Stage | Output | Cost | Conditions |
| --- | --- | --- | --- |
| 1 feeds | 795 articles, 12 publishers | — | snapshot `6f1d24c647e2`, unchanged |
| 2 crawl | 609 ok, 155 refused, 17 robots, 14 timeout | 104 s wall, 4.5 s CPU | 795 requested this run, 251 MB of HTML; one connection per host, robots.txt honoured, refusals never retried |
| 3 prune | 529 of 795 articles have prose (476,848 words, median 838) | 2.1 s CPU, 3.98 ms per page | keeps 1.4% of the HTML characters; extractor used: 1 density, 4 document, 524 semantic |
| 4 enrich | 12843 keywords for 795 articles, 0 failed | 785 s wall, 212 s CPU in Ollama | `gemma4-e2b-q4:latest`, prompt `kw-v2`; 795 generated this run, 0 from cache; 626,090 prompt + 123,087 output tokens, 4 concurrent requests; written from 529 prose and 266 summary; GPU time is not in the CPU figure |
| 5 index `summary_only` | 38,870 words in title, summary | 8.8 ms build (10.6 ms CPU) | 0.93 MB on disk; extra indexing cost over the control: 0.0 s |
| 5 index `plus_prose` | 515,718 words in title, summary, body | 72.0 ms build (72.6 ms CPU) | 7.40 MB on disk; extra indexing cost over the control: 103.8 s |
| 5 index `plus_keywords` | 76,544 words in title, summary, keywords | 11.5 ms build (13.3 ms CPU) | 1.04 MB on disk; extra indexing cost over the control: 888.9 s |

**Relevance** — snapshot `6f1d24c647e2` (795 articles, 529 with crawled prose), run 2026-12-01T12:51:16Z. Recall@10 = of the articles judged relevant for a query, the share among the ten results an agent is shown; 52 in-corpus queries, 126 relevant articles. An article is judged only if it reached the top 5 of some arm, so this is a lower bound on true recall. 496 judged (query, article) pairs: 496 by the agent, 0 by a human, 0 unjudged. Intervals are paired bootstrap over queries.

| Queries | n | Recall@10 summary_only | Recall@10 plus_prose | Recall@10 plus_keywords | Δ plus_prose vs control, 95% interval | Δ plus_keywords vs control, 95% interval | Hit@3 (summary_only / plus_prose / plus_keywords) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| All in-corpus | 52 | 86% | 97% | 93% | +10.6 pt [+3.8, +18.2] | +6.9 pt [+2.2, +12.5] | 47 / 50 / 50 of 52 |
| Development | 28 | 86% | 97% | 92% | +11.3 pt [+3.2, +20.8] | +6.7 pt [+1.7, +12.8] | 26 / 28 / 28 of 28 |
| Held out | 24 | 87% | 97% | 94% | +9.9 pt [-0.7, +22.9] | +7.1 pt [+0.0, +17.1] | 21 / 22 / 22 of 24 |
| Kind: agent | 16 | 100% | 98% | 100% | -2.1 pt [-6.2, +0.0] | +0.0 pt [+0.0, +0.0] | 16 / 16 / 16 of 16 |
| Kind: keyword | 6 | 91% | 100% | 100% | +8.9 pt [+0.0, +20.0] | +8.9 pt [+0.0, +20.0] | 6 / 6 / 6 of 6 |
| Kind: long | 6 | 83% | 100% | 100% | +16.7 pt [+0.0, +50.0] | +16.7 pt [+0.0, +50.0] | 5 / 5 / 6 of 6 |
| Kind: natural | 9 | 95% | 95% | 96% | +0.4 pt [-9.3, +8.5] | +1.0 pt [-3.7, +6.7] | 9 / 9 / 9 of 9 |
| Kind: paraphrase | 15 | 65% | 94% | 78% | +28.6 pt [+12.3, +46.7] | +13.0 pt [+3.3, +24.0] | 11 / 14 / 13 of 15 |

Before and after — the previous system (Round 1: raw query, plus_prose weights (1, 1, 1), keywords from prompt kw-v1) re-scored on the same queries and judgments:

| Arm | Recall@10 before | Recall@10 now | Hit@3 before | Hit@3 now |
| --- | --- | --- | --- | --- |
| `summary_only` | 86% | 86% | 90% | 90% |
| `plus_prose` | 93% | 97% | 98% | 96% |
| `plus_keywords` | 91% | 93% | 92% | 96% |

Queries where an arm finds more or fewer relevant articles than the control (15 of 52):

| id | split | kind | query | relevant found in 10 cards (summary_only / plus_prose / plus_keywords) | of |
| --- | --- | --- | --- | --- | --- |
| q01 | dev | natural | Trump intervention to reinstate Nvidia CEO | 8 / 5 / 7 | 9 |
| q04 | dev | natural | what happens to Poundland stores and staff | 4 / 5 / 5 | 5 |
| q06 | dev | natural | Israel unity government talks outcome | 5 / 6 / 5 | 6 |
| p01 | dev | paraphrase | quake damage in southern California | 3 / 4 / 4 | 5 |
| p02 | dev | paraphrase | deadly virus epidemic in central Africa death toll | 1 / 2 / 1 | 2 |
| p03 | dev | paraphrase | boats full of asylum seekers reach a Greek island | 3 / 4 / 4 | 4 |
| p04 | dev | paraphrase | South Atlantic sovereignty row over offshore petroleum exploration | 2 / 4 / 4 | 4 |
| p05 | dev | paraphrase | anti-government demonstrations turn violent in a Balkan capital | 2 / 3 / 2 | 3 |
| p06 | dev | paraphrase | motorcycle racing great quits the sport | 0 / 2 / 1 | 2 |
| p07 | holdout | paraphrase | Washington raises import duties on Beijing and Brussels | 1 / 2 / 2 | 2 |
| p10 | holdout | paraphrase | Islamabad deploys soldiers to protect the Gulf kingdom | 0 / 1 / 0 | 1 |
| k01 | dev | keyword | Rosebank oil field | 2 / 3 / 3 | 3 |
| k06 | holdout | keyword | DWP cyber attack | 4 / 5 / 5 | 5 |
| l05 | holdout | long | We are updating a regional risk assessment for central Europe. Plea… | 0 / 1 / 1 | 1 |
| a02 | holdout | agent | Find recent news reports about a British royal family member, speci… | 3 / 2 / 3 | 3 |

| Out-of-corpus queries | summary_only | plus_prose | plus_keywords |
| --- | --- | --- | --- |
| results in the top 5 | 40 | 40 | 40 |
| judged relevant | 0 | 0 | 0 |

Bias check — share of top-5 results from articles without crawled prose: `summary_only` 30%, `plus_prose` 14%, `plus_keywords` 30%. 266 of 795 articles have none.

**Query-side performance** — snapshot `6f1d24c647e2`, run 2026-12-01T12:51:56Z on Apple M5 Max (18 cores, 64 GB), Python 3.12.13, SQLite 3.50.4 (Python) and 3.54.1 (Rust), FastAPI 0.165.0, uvicorn 0.55.0. Localhost reference point, not a capacity promise.

| Measure | summary_only | plus_prose | plus_keywords | Conditions |
| --- | --- | --- | --- | --- |
| Index size on disk | 0.93 MB | 7.40 MB | 1.04 MB | 795 articles; includes the stored text of the indexed columns |
| Engine latency, p50 / p95 | 0.51 / 0.91 ms | 1.00 / 2.18 ms | 0.66 / 1.22 ms | n = 3000 per arm (60 queries x 50), after 50 warm-ups; monotonic clock around retrieval.search only, in-process |
| Engine p50 / p95, agent queries | 0.70 / 0.96 ms | 1.61 / 2.21 ms | 0.95 / 1.32 ms | 16 queries of that kind |
| Engine p50 / p95, keyword queries | 0.10 / 0.33 ms | 0.20 / 0.68 ms | 0.14 / 0.46 ms | 6 queries of that kind |
| Engine p50 / p95, long queries | 0.78 / 1.06 ms | 2.05 / 2.87 ms | 1.14 / 1.36 ms | 6 queries of that kind |
| Engine p50 / p95, natural queries | 0.33 / 0.55 ms | 0.72 / 1.10 ms | 0.45 / 0.71 ms | 17 queries of that kind |
| Engine p50 / p95, paraphrase queries | 0.51 / 0.71 ms | 0.96 / 1.46 ms | 0.63 / 0.87 ms | 15 queries of that kind |
| Engine CPU for the whole query set | 1.48 s | 3.30 s | 1.99 s | sum of the 3000 in-process ranking calls of one arm |
| Engine, first call on a new connection | 0.55 ms | 1.14 ms | 0.68 ms | median of 20 fresh connections; the file is in the OS page cache, so this is not a cold-disk figure |
| python server: request end to end, p50 / p95 | 1.09 / 1.57 ms | 1.63 / 2.86 ms | 1.27 / 1.92 ms | n = 1200 per arm, one keep-alive client on localhost, clock stops when the full body is received; uvicorn, 1 process, sync endpoint in the default thread pool, structured log on |
| python server: HTTP + JSON overhead, p50 | 0.57 ms | 0.65 ms | 0.61 ms | request p50 minus the ranking time the server reports in the same responses |
| python server, 1 client: throughput · p95 · errors | 889 req/s · 1.57 ms · 0 | 568 req/s · 2.86 ms · 0 | 760 req/s · 1.92 ms · 0 | 1200 requests per arm; load generator: newsearch-indexer load: Rust threads, one keep-alive connection each, same machine; the two servers take turns |
| python server, 1 client: CPU per 1,000 requests | 0.99 CPU-s | 1.62 CPU-s | 1.17 CPU-s | user + system CPU seconds of the server process, divided by the requests it answered |
| python server, 8 clients: throughput · p95 · errors | 1,253 req/s · 10.64 ms · 0 | 684 req/s · 19.58 ms · 0 | 1,390 req/s · 9.87 ms · 0 | 1200 requests per arm; load generator: newsearch-indexer load: Rust threads, one keep-alive connection each, same machine; the two servers take turns |
| python server, 8 clients: CPU per 1,000 requests | 1.94 CPU-s | 7.78 CPU-s | 2.32 CPU-s | user + system CPU seconds of the server process, divided by the requests it answered |
| python server: memory (RSS), idle to peak | 54 to 170 MB | 54 to 170 MB | 54 to 170 MB | all processes of that server, serving all arms; idle = started, before the first search; peak sampled every 50 ms across the whole run; a memory-mapped index is counted once per connection that maps it, although the pages are shared |
| python_workers server: request end to end, p50 / p95 | 1.07 / 1.54 ms | 1.55 / 2.72 ms | 1.20 / 1.80 ms | n = 1200 per arm, one keep-alive client on localhost, clock stops when the full body is received; the same app in 8 uvicorn worker processes |
| python_workers server: HTTP + JSON overhead, p50 | 0.56 ms | 0.59 ms | 0.58 ms | request p50 minus the ranking time the server reports in the same responses |
| python_workers server, 1 client: throughput · p95 · errors | 923 req/s · 1.54 ms · 0 | 600 req/s · 2.72 ms · 0 | 811 req/s · 1.80 ms · 0 | 1200 requests per arm; load generator: newsearch-indexer load: Rust threads, one keep-alive connection each, same machine; the two servers take turns |
| python_workers server, 1 client: CPU per 1,000 requests | 0.96 CPU-s | 1.54 CPU-s | 1.11 CPU-s | user + system CPU seconds of the server process, divided by the requests it answered |
| python_workers server, 8 clients: throughput · p95 · errors | 3,738 req/s · 2.86 ms · 0 | 2,822 req/s · 4.20 ms · 0 | 3,441 req/s · 3.63 ms · 0 | 1200 requests per arm; load generator: newsearch-indexer load: Rust threads, one keep-alive connection each, same machine; the two servers take turns |
| python_workers server, 8 clients: CPU per 1,000 requests | 1.26 CPU-s | 2.12 CPU-s | 1.48 CPU-s | user + system CPU seconds of the server process, divided by the requests it answered |
| python_workers server: memory (RSS), idle to peak | 470 to 613 MB | 470 to 613 MB | 470 to 613 MB | all processes of that server, serving all arms; idle = started, before the first search; peak sampled every 50 ms across the whole run; a memory-mapped index is counted once per connection that maps it, although the pages are shared |
| rust server: request end to end, p50 / p95 | 0.65 / 0.99 ms | 1.10 / 2.29 ms | 0.78 / 1.29 ms | n = 1200 per arm, one keep-alive client on localhost, clock stops when the full body is received; newsearch-indexer serve, experimental: 1 process, tiny_http, one ranking thread per core, structured log on; answers /api/search only |
| rust server: HTTP + JSON overhead, p50 | 0.17 ms | 0.18 ms | 0.19 ms | request p50 minus the ranking time the server reports in the same responses |
| rust server, 1 client: throughput · p95 · errors | 1,534 req/s · 0.99 ms · 0 | 810 req/s · 2.29 ms · 0 | 1,245 req/s · 1.29 ms · 0 | 1200 requests per arm; load generator: newsearch-indexer load: Rust threads, one keep-alive connection each, same machine; the two servers take turns |
| rust server, 1 client: CPU per 1,000 requests | 0.55 CPU-s | 1.13 CPU-s | 0.70 CPU-s | user + system CPU seconds of the server process, divided by the requests it answered |
| rust server, 8 clients: throughput · p95 · errors | 8,861 req/s · 1.46 ms · 0 | 4,950 req/s · 2.85 ms · 0 | 7,671 req/s · 1.65 ms · 0 | 1200 requests per arm; load generator: newsearch-indexer load: Rust threads, one keep-alive connection each, same machine; the two servers take turns |
| rust server, 8 clients: CPU per 1,000 requests | 0.72 CPU-s | 1.45 CPU-s | 0.89 CPU-s | user + system CPU seconds of the server process, divided by the requests it answered |
| rust server: memory (RSS), idle to peak | 7 to 171 MB | 7 to 171 MB | 7 to 171 MB | all processes of that server, serving all arms; idle = started, before the first search; peak sampled every 50 ms across the whole run; a memory-mapped index is counted once per connection that maps it, although the pages are shared |
| Tokens disclosed per result: L0 card · L1 summary · L2 passages · L3 full text | 73 · 140 · 260 · 1380 | 73 · 140 · 260 · 1380 | 73 · 140 · 260 · 1380 | mean over 296 top-5 results of the query set (203 with prose for L2 and L3); estimated as characters / 4 |
| External calls per search | 0 network · 0 model | 0 network · 0 model | 0 network · 0 model | the LLM runs at indexing time only; a search is one SQL statement on a local file |

**Agent answers** — snapshot `6f1d24c647e2`, run 2026-12-01T13:10:36Z. An agent (`claude-sonnet-5-5`, effort medium, prompt `agent-answer-v1`) answers each benchmark query through the MCP server locked to one index: at most 6 `search` or `disclose` calls, 120 words, the same access to article text for every index. `claude-opus-5-5` grades each answer against the query's intent and against what the agent retrieved, without knowing the index (prompt `agent-judge-v1`). Answer score: yes = 1, partly = 0.5, no = 0, mean x 100. One run per cell; `control_again` is the control run a second time, so its difference with the control is what run-to-run noise alone produces. 0 failed runs; 0 answers graded on truncated evidence.

| Index | Answer score, 52 in-corpus queries | yes / partly / no | Δ vs control, 95% interval | Supported by the evidence (n = 52) | Cites a judged-relevant article (n = 52) | Relevant articles cited per answer | First search adds words that are not in the request | Out of corpus: says so | Tool calls per answer | Tokens in / out | Tokens the index disclosed | Cost per answer | Latency p50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `summary_only` | 96.2 | 48 / 4 / 0 | — | 96% | 100% | 2.12 | 69% | 8 of 8 | 1.46 (1.06 search, 0.40 disclose) | 10,486 / 464 | 1,327 | $0.020 | 4.0 s |
| `plus_prose` | 94.2 | 46 / 6 / 0 | -1.9 pt [-4.8, +0.0], 0 better / 2 worse | 94% | 100% | 2.13 | 71% | 8 of 8 | 1.44 (1.06 search, 0.38 disclose) | 10,293 / 466 | 1,489 | $0.024 | 4.2 s |
| `plus_keywords` | 94.2 | 46 / 6 / 0 | -1.9 pt [-5.8, +1.9], 1 better / 3 worse | 98% | 100% | 2.21 | 71% | 8 of 8 | 1.42 (1.06 search, 0.37 disclose) | 10,464 / 465 | 1,442 | $0.024 | 4.4 s |
| `control_again` | 94.2 | 46 / 6 / 0 | -1.9 pt [-6.7, +2.9], 2 better / 4 worse | 96% | 100% | 2.10 | 73% | 8 of 8 | 1.46 (1.08 search, 0.38 disclose) | 10,346 / 462 | 1,345 | $0.023 | 3.8 s |

Queries where an index got a different grade than the control: 5 of 52, 2 of them where the control agreed with itself.

| id | kind | query | grade (summary_only / plus_prose / plus_keywords / control_again) | control agreed with itself |
| --- | --- | --- | --- | --- |
| p09 | paraphrase | number of people moving to Britain drops to a multi-decade low | yes / yes / partly / partly | no |
| l03 | long | Our team is tracking where computing capacity for artificial intell… | partly / partly / yes / yes | no |
| a05 | agent | I need recent news coverage of the federal regulators shutting down… | yes / partly / partly / partly | no |
| a07 | agent | Find recent news coverage regarding the health impacts of night shi… | yes / partly / yes / yes | yes |
| a09 | agent | I need recent news coverage about a specific borrower who successfu… | yes / yes / partly / yes | yes |

<!-- results:end -->

### Reading the results

**Which index.** Two benchmarks, two answers, and they should be read together.

- *The rule says `plus_prose`.* On Recall@10 with each request sent as written, both candidates
  beat the control and the prose index is the cheaper of the two to build. The rule was fixed
  before the run, so that is the verdict printed above.
- *The agent benchmark does not confirm that the gain reaches the caller.* With the same agent
  on each index, the answer scores are within run-to-run noise: the control run twice differs
  from itself as much as either index differs from the control. Claims supported by the
  evidence, relevant articles cited, tool calls, tokens and latency do not separate the indexes
  either.
- *Why.* The agent rewords its search. In most runs its first search contains words that are not
  in the request it was given (a country for its capital, a synonym for a verb): the vocabulary
  gap that the prose and the keywords are indexed to close. The ranking benchmark sends the
  request as written, so it credits the index for work this agent does by itself, at query time.
- *What that does not show.* The agent benchmark is saturated (almost every answer is already
  right on the control), each cell ran once, and one relevant article is enough to answer most
  of these queries. A caller that sends text as typed (a search box, a smaller model) or a task
  that needs every relevant article is what the Recall@10 result still speaks to.
- *So.* For an LLM caller of this class, the evidence for paying for the crawl, a larger index
  and more CPU per query is weaker than Recall@10 alone suggests. The decision rule is left as
  written; changing it after seeing this would be the mistake the rule exists to prevent.

**The LLM keywords** beat the control on Recall@10 by less than the prose they were written
from, are by far the most expensive indexing stage, and do not change the agent's answers.
Their one advantage is at query time: an index barely larger than the control's.

**Python or Rust for serving.** The Rust server returns exactly what the Python API returns
and does more per core, including against the Python app run as several worker processes,
which is the fair comparison under concurrent clients. For one request at a time the
difference is a fraction of a millisecond, which no agent loop will notice. It answers one
endpoint and is not hardened, so it stays an experiment (`docs/architecture.md`, decision 0b,
says what would change that). Two things found while profiling it were not about the language
and are in the default path: index files are memory-mapped by both servers, and a race between
concurrent index builds is fixed. Read the single-process Python row under 8 clients with
care: its threads queue on a lock inside SQLite, which is why its CPU per request rises.

**Rust for indexing** bought CPU where there was CPU to buy: extraction. The crawl is bound by
the network and by politeness, the enrichment by the model.

### Limits

- **Judgments are a model's.** Relevance judgments are marked `agent` in `eval/judgments.jsonl`;
  answers are graded by a model too. `newsearch judge` records a human correction, which a later
  agent pass never overwrites.
- **Recall@10 is a lower bound.** An article is judged only if it reached the top 5 of some index.
- **Small benchmarks.** 52 in-corpus queries; the intervals say how much that is worth. The agent
  benchmark ran each cell once.
- **The arms were tuned by someone who had read the queries.** The body weight and the keyword
  prompt were changed after a first round, on the development queries; the held-out rows are the
  least contaminated evidence. The metric was changed from Hit@3 to Recall@10 after that first round.
- **A third of the articles have no prose**: four publishers refuse or block the crawler, and a
  refusal is final.
- **`plus_prose` is not reproducible byte for byte.** Pages change and the prose is not
  committed. The UI flags any index that no longer matches the committed results.
- **The cost simulator extrapolates** from 795 articles and one machine.
- **The agent benchmark depends on a hosted model** that can change, and on one prompt.

## Where things are

[`AGENTS.md`](AGENTS.md): code map, commands, invariants, benchmark protocols.
[`docs/architecture.md`](docs/architecture.md): data flow, the decisions that are expensive to
change, what to measure as the corpus or the traffic grows.

The interface follows the `gr-` design system of the Gorgias engineering blog figures. Inter
and Red Hat Mono are bundled under the SIL Open Font License. The display face, Feature Deck, is
licensed and not in this repository; drop `FeatureDeck-Regular-Web.woff2` in
`src/newsearch/static/fonts/local/` to use it, otherwise a system serif is used.
