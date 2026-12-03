# newsearch

A news search engine over a frozen snapshot of 795 articles from 12 publishers, built to answer
one question with measurements: for a caller that is an agent, what is worth indexing?

| Index | What is indexed | Extra work at indexing time |
| --- | --- | --- |
| `summary_only` (control) | title + RSS summary | none |
| `plus_prose` | + the article text, crawled and extracted | crawl, extraction |
| `plus_keywords` | + search terms written by a small local LLM | crawl, extraction, LLM |

Search is BM25 in SQLite FTS5: one SQL statement on a local file, no network and no model at
query time. A caller gets ten result cards and asks for an article's text only when it wants to
read it. The engine is exposed as an HTTP API with a UI, and as MCP tools.

## Architecture

![How newsearch is built](docs/architecture.png)

- **Indexing** is a Rust binary, one subcommand per stage, that only writes files. The files are
  the contract with Python: a committed snapshot, local caches of article text, and one
  immutable index file per arm, named by a hash of its inputs.
- **Python** is three layers: `engine/` (ranking, disclosure, index files), `benchmarks/`
  (everything that scores it) and `surfaces/` (HTTP API and UI, MCP tools, CLI). Imports only
  flow down, and `tests/test_architecture.py` enforces it.
- Decisions, the query and indexing paths, and where each practice is enforced:
  [`docs/architecture.md`](docs/architecture.md). How the shipped index works, step by step:
  [`docs/plus-prose.png`](docs/plus-prose.png); the whole pipeline, animated, with the default
  disclosure level of each surface: [`docs/pipeline.gif`](docs/pipeline.gif).

## Run it

Requires [uv](https://docs.astral.sh/uv/) and a Rust toolchain ([rustup](https://rustup.rs)).
The first command that needs an index compiles the indexer (about a minute, once).

```sh
uv sync
uv run newsearch serve          # http://127.0.0.1:8000, offline
uv run pytest                   # no network, no model
uv run newsearch crawl          # NETWORK, ~2 min: article text, needed by plus_prose and by the benchmarks
```

Article text is never committed. Until `crawl` has run, `plus_prose` is reported as unavailable
and the other two indexes work. A Claude Code session opened here gets the engine as MCP tools
from `.mcp.json` (`search`, `compare_indexes`, `disclose`, `benchmark`).

What the app shows, besides the benchmark:

- **Search** follows the typing: the word still being typed is matched as a beginning of word,
  and Enter ranks the query as written. A finished query ranks the same either way. *Inspect*
  shows what the index did with the query: the terms it ranked on, how many articles each
  matches, and what each brings to every result's score.
- **Map** draws the corpus by topic, from each article's title and feed summary, and says which
  publisher covers what. A topic opens on what it is made of: how tight it is, the articles at
  its heart and those at its edge, where a wrong grouping shows first. Which vectors it is built on was decided by measurement, against
  vectors that need no model (`uv run newsearch map-bench`, `eval/results/map-quality.json`).
- **Pipeline** shows what each publisher answered the crawler, including what its robots.txt
  said, and, for any article, the articles the index ties it to and through which terms.
- A corpus of its own can refresh itself, feeds every few minutes and article text on slower
  passes, while a server follows it without restarting:
  `NEWSEARCH_ROOT=live uv run newsearch watch --ticks 96`. Supply `live/feeds.opml` or
  `live/feeds.json` (an array of objects with `key`, `source` and `url`) to select publishers. The corpus in this repository is the
  benchmark's and never moves.
- A corpus a hundred times larger can be read from Common Crawl's news archive, which asks
  nothing of a publisher: `NEWSEARCH_ROOT=scale uv run newsearch harvest --months 2026/10,2026/11 --warcs 24`.
  What it measures is in [`docs/results.md`](docs/results.md), "At a hundred times the size".

## Benchmarks

**One dataset**, `eval/queries.json`: 60 requests. The reference for each is its `intent` and
the articles judged relevant for it (`eval/judgments.jsonl`, judged without knowing which index
returned them). Splits: `dev`, `holdout`, and `out_of_corpus` (8 requests no article answers).

**Three experiments**, each changing one thing:

| Experiment | What changes | Evaluators | Guard against chance | Command |
| --- | --- | --- | --- | --- |
| Relevance | the index | *code*: Recall@10 and Hit@k, each request sent as written | paired bootstrap over queries; held-out split | `uv run newsearch eval` (offline, seconds) |
| Agent | the index, behind one agent: same model, prompt, 6 tool calls, same article text | *single step*, code: Recall@10 of the search the agent typed · *trajectory*, code: tool calls, tokens, latency · *final response*, LLM judge blind to the index: does it answer the intent, is it supported by what was retrieved | the control is run twice | `uv run newsearch agent-bench` (paid model, ~10 min) |
| Serving | the server: Python in 1 process, Python in 8 processes, Rust | *code*: p50, p95, throughput, CPU per request, memory; a test holds the three servers' answers identical | servers take turns under one load generator | `uv run newsearch bench` (offline, ~1 min) |

`uv run newsearch report` rewrites the section below and [`docs/results.md`](docs/results.md)
from `eval/results/`. The agent experiment needs the [Claude Code](https://claude.com/claude-code)
command line, logged in: the agent is `claude -p` attached to `newsearch mcp --index <index> --budget 6`,
which exposes `search` and `disclose` and never names the index. Finished runs are cached in
`data/agent/`, so a second run costs nothing; `--only q01,p06` is a smoke test.

## Results

![The verdict, the three indexes side by side, and what the agent answered through each](docs/results.png)

<sub>The Evaluation screen (`uv run newsearch serve`, then `/evaluation`): the verdict, the three indexes with their Recall@10 and indexing cost, and the agent's answers through each. Every number below is generated from `eval/results/`.</sub>

<!-- results:start -->
<!-- generated by `uv run newsearch report`; do not edit by hand -->

**Verdict, by the rule fixed before the run: ship `plus_prose`.** The rule reads Recall@10 on literal queries, each request sent to the index exactly as written: plus_prose passes every check and is the cheapest to index of those that do.

**For the agent we tested** (`claude-sonnet-5-5`, through MCP): no index gives better answers than `summary_only`; every difference is within what running `summary_only` twice produces. No reason here to switch from `summary_only`.

| Index | Recall@10, request as written (52 queries; Δ vs control, 95% interval) | Recall@10, the agent's own first search (52 queries) | Agent answer score, 0 to 100 (Δ vs control, 95% interval) | Extra indexing time | Index size | Ranking p95 |
| --- | --- | --- | --- | --- | --- | --- |
| `summary_only` | 86.1% | 94.9% | 96.2 | none | 0.9 MB | 0.84 ms |
| `plus_prose` | 96.7% (+10.6 pt [+3.8, +18.2]) | 98.9% | 94.2 (-1.9 pt [-4.8, +0.0]) | 104 s | 7.4 MB | 2.15 ms |
| `plus_keywords` | 92.9% (+6.9 pt [+2.2, +12.5]) | 98.3% | 94.2 (-1.9 pt [-5.8, +1.9]) | 889 s | 1.0 MB | 1.17 ms |
| `summary_only`, run again | — | 96.8% | 94.2 (-1.9 pt [-6.7, +2.9]) | — | — | — |

Serving `/api/search` on `plus_prose`, one load generator for all three:

| Server | 1 client, p50 | 8 clients, throughput | 8 clients, p95 | 8 clients, CPU per 1,000 requests |
| --- | --- | --- | --- | --- |
| Python app, 1 process (`serve`) | 1.60 ms | 760 req/s | 17.28 ms | 7.18 s |
| Python app, 8 worker processes | 1.60 ms | 3,497 req/s | 3.48 ms | 2.03 s |
| Rust server, 1 process (experimental) | 1.11 ms | 5,279 req/s | 2.71 ms | 1.33 s |

Snapshot `6f1d24c647e2`, 795 articles. Intervals are paired bootstraps over queries. Every table, each query and the conditions of each measurement: [`docs/results.md`](docs/results.md).

<!-- results:end -->

**How to read this.**

- **On literal queries, `plus_prose` wins.** Sent to the index as written, a request finds more
  of its relevant articles when the article text is indexed. That is the rule, it was fixed
  before the run, and the verdict stands.
- **For the agent we tested, there is no reason to switch from `summary_only`.** The agent does
  not send the request as written: it rewords it, and its own search already finds on the
  control most of what the richer indexes add (the *agent's own first search* column). Its answers are as good on the
  control as on either candidate, within the difference between two runs of the control.
- **What would change that reading.** A caller that sends text as typed (a search box, a smaller
  model), or a task that needs every relevant article rather than one good answer. This agent
  benchmark is also saturated and ran each cell once.
- **Where full text does pay: screening a name.** A separate follow-up, on other articles and
  questions, asks about a person or organisation that only an article's body mentions. Rewording
  cannot find what the title and summary never say, and full text wins there, across languages
  and within one, by criteria fixed before the run: [`followup/README.md`](followup/README.md).
- **`plus_keywords`** costs the most to build and helps the agent no more than the control.
- **Rust serving stays an experiment.** It returns exactly what Python returns and does more per
  core, including against Python in worker processes, which is the fair comparison. It serves
  one endpoint and the gain only exists under concurrent load.

**Limits.** Relevance judgments and answer grades are a model's (`newsearch judge` records a
human correction). Recall@10 is a lower bound: only articles that reached some index's top 5
were judged. 52 in-corpus queries is small; the intervals say how small. The arms were tuned
after a first round by someone who had read the queries, so the held-out rows are the cleanest
evidence. A third of the articles have no text: their publishers refuse the crawler, and a
refusal is final. Performance numbers are from one laptop.

## Where things are

| | |
| --- | --- |
| [`docs/results.md`](docs/results.md) | every table, each query, the conditions of each measurement |
| [`docs/tuning.md`](docs/tuning.md) | other tokenizers, more weight on the prose, LLM keywords next to it: none beats the shipped configuration |
| [`followup/`](followup/README.md) | the follow-up benchmark: where a full-text index pays for itself, its protocol and its corpora |
| [`AGENTS.md`](AGENTS.md) | code map, all commands, invariants, benchmark protocols |
| [`docs/architecture.md`](docs/architecture.md) | layers, the query and indexing paths, decisions, practices and where each is enforced |
| `src/newsearch/engine/` · `benchmarks/` · `surfaces/` | ranking, index files, the index graph, the refresh loop · the benchmarks · API, UI, MCP, CLI (Python) |
| `indexer/` | crawl and robots.txt, extraction, LLM keywords, index, vectors and the topic map; the experimental search server (Rust) |

Fonts: Inter and Red Hat Mono are bundled under the SIL Open Font License. The display face,
Feature Deck, is licensed and not in this repository; a system serif is used unless you drop
`FeatureDeck-Regular-Web.woff2` in `src/newsearch/surfaces/static/fonts/local/`.
