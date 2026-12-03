# AGENTS.md

Operational source of truth for coding agents and engineers working in this repo.
`README.md` explains the product and its results; `docs/architecture.md` explains why it is
built this way. If this file and the code disagree, the code wins and this file must be fixed.

## Code map

Two languages, one boundary: **files**. The indexing stages are a Rust binary; everything that
answers a query is Python. They share no code, only the files under `data/` and their layout
(`config.Paths` in Python, `store::Paths` in Rust).

One experiment crosses that line: `serve.rs` answers `GET /api/search` from Rust. It is not the
default and decides nothing (see "Two serving paths" below).

Rust, `indexer/src/` — one module per stage, one subcommand each, a JSON report on stdout:

| File | Owns | Notes |
| --- | --- | --- |
| `store.rs` | Paths, hashing, atomic writes, canonical JSONL | Mirrors `config.Paths` and `snapshot.py` |
| `crawl.rs` | Stage 2: article URL → `data/pages/<id>.html.gz` | Network. Polite, bounded, resumable |
| `robots.rs` | Reading robots.txt (RFC 9309): which group applies, which rule decides; `data/snapshot/robots.jsonl` | Used by `crawl`; `robots` reads every host without crawling |
| `prune.rs` | Stage 3: HTML → prose in `data/bodies/`, summary in `data/snapshot/crawl.jsonl` | No model. Deterministic cascade |
| `enrich.rs` | Stage 4: small LLM → `data/snapshot/keywords.jsonl` | Ollama. With `embed.rs`, the only code that calls a model at indexing time |
| `embed.rs` | One vector per article (title + summary) → `data/embeddings/` | `lexical` needs no model; `ollama:<model>` calls Ollama. Sources are a closed list |
| `map.rs` | The topic map: seeded k-means, positions → `data/snapshot/map.jsonl`, `map.json` | No randomness at run time. Also nearest neighbours, for `map-bench` |
| `harvest.rs` | A corpus from Common Crawl's news archive: WARC files → articles, bodies, crawl lines, `meta.jsonl` | Network, Common Crawl only: asks nothing of a publisher. Every refusal counted by reason. Resumable |
| `index.rs` | Stage 5: one FTS5 file per set of indexed columns | Index files are immutable; each build has its own temp file |
| `serve.rs` | **Experimental.** `GET /api/search` and `/api/health`, same contract as `api.py` | Rules come from a config file written by `rustserver.py` |
| `load.rs` | Load generator for `/api/search` | Drives every server in `bench`, so the client is not what is compared |
| `main.rs` | Argument parsing, exit codes (3 = an arm's inputs are missing) | |

Python, `src/newsearch/`, in four layers. **Imports only flow down** (`tests/test_architecture.py`):

`config.py` (layer 0), read by every layer:

| File | Owns | Notes |
| --- | --- | --- |
| `config.py` | `Paths`, request bounds, `TOKENIZER`, `VARIANTS`, `EXPERIMENT`, `DECISION` | The experiment and its decision rule are defined here and nowhere else |

`engine/` (layer 1): what answers a query, and what builds what it reads. Imports only `config`.

| File | Owns | Notes |
| --- | --- | --- |
| `snapshot.py` | Canonical JSONL, `snapshot_id = sha256(file)[:12]`, atomic writes | |
| `ingest.py` | Stage 1: feeds → `data/snapshot/articles.jsonl` | Network. Conditional requests and retention only for a corpus that refreshes itself |
| `indexer.py` | Runs the Rust binary (builds it when its sources are newer), reads its report | **No stage logic here** |
| `index.py` | Opening (memory-mapped), naming and garbage-collecting index files | The read side of stage 5 |
| `retrieval.py` | Stage 6: `query_terms` (request focusing), `live_prefix`, `match_expression`, `search()`, `explain()` | **Defines the ranking.** `focus_rules()` exports its rules as data. `explain` runs `search` unchanged, then takes each score apart |
| `catalog.py` | One article looked up by id, without reading the corpus: a SQLite read model of the snapshot files | Decides nothing. Rebuilt when an input file changes; a local cache |
| `harvest.py` | Runs the `harvest` stage with the URL rules of `ingest.py` | Refuses a benchmark corpus, like `live` |
| `rustserver.py` | Writes the Rust server's config from `config.py` and `retrieval.py`, starts it | No rule of its own |
| `disclosure.py` | Stage 7: levels L0 to L3, passage selection, token estimates | |
| `pipeline.py` | `reindex()` (orders and times stages 2 to 5), `trace()`, `stats()` | Writes `eval/results/reindex.json` |
| `graph.py` | The index graph around one article: its terms, the articles that share them | From `keywords.jsonl`. Bounded by `GRAPH_MAX_NODES`; what is left out is counted |
| `topicmap.py` | Reads the topic map the indexer wrote: `overview` (bounded sample), `topic` (one topic opened) | Selects and counts, computes nothing about the map. A map of another snapshot is refused |
| `live.py` | `tick()` and `watch()`: a corpus that refreshes itself, at two speeds | Refuses a benchmark corpus. Writes the pointer last |

`benchmarks/` (layer 2): uses the engine as a caller would, writes `eval/results/`. Imports `engine` and `config`.

| File | Owns | Notes |
| --- | --- | --- |
| `evaluation.py` | Runs, blind pool, judgments, metrics, bootstrap, `decide()` | Metrics are pure functions |
| `agentqueries.py` | Benchmark requests written by a second model | Run once per benchmark extension |
| `agentbench.py` | An agent answers each query through each index, a judge grades it blind | Calls the `claude` CLI; `agent.json` |
| `followup.py` | The follow-up benchmark: other corpora under `followup/`, question drafting and its checks, retrieval pilot, agent benchmark against `WIN` | Reuses `agentbench`; writes nothing under `eval/` except `followup.json` |
| `tuning.py` | Other tokenizers, a weight grid, LLM keywords next to the prose; a rule fixed before the run | Scratch indexes in `data/index/tuning/`; its judgments in `eval/tuning/` |
| `scalebench.py` | The benchmark on a harvested corpus: model-written questions whose answer is a known article; `config.SCALE_RULE`, `scale.json` | Paid writer, within a budget measured by a pilot. Never touches the judged benchmark |
| `mapbench.py` | Which vectors the topic map is built on: `config.MAP_RULE`, `map-quality.json` | The only place PyTorch may be loaded, for the reference model, and never by import at module level |
| `perf.py` | Query-side benchmark: engine in-process, then three servers under one load generator | `perf-raw.json` → `perf.json` |
| `report.py` | Formats result files: a short block for the README, every table in `docs/results.md`; `unit_costs` for the simulator | |

`surfaces/` (layer 3): how people and agents reach it. The only layer that may import FastAPI, uvicorn or MCP.

| File | Owns | Notes |
| --- | --- | --- |
| `api.py` | JSON endpoints and static files | One structured log line per search. One `Serving` state read per request |
| `mcp_server.py` | The same engine as MCP tools (stdio); `build(only=, budget=)` locks it to one index | Calls the modules the API calls |
| `cli.py` | `newsearch <command>` | Thin dispatch |
| `static/` | `index.html`, `app.js`, `styles.css`, `fonts/` | No build step, no external asset |

Request path: `GET /api/search` → `api.search_endpoint` → `retrieval.search` → one SQL statement.
Screens: Search (results follow the typing; Inspect shows how the index read the query and what
each term brings to each score), Compare, Map (the corpus by topic; a topic opens on its heart,
its edge and its sub-topics), Pipeline (stages, what a harvest kept and left out, what each
publisher answered, one article with its index graph), Evaluation.
Every function that reads or writes files takes a `config.Paths`; tests pass a temp root.

## Commands

```sh
uv sync                                # install (Python 3.12, dev group included)
cargo build --release --manifest-path indexer/Cargo.toml   # optional: `indexer.py` does it on first use
uv run pytest                          # Python tests + `cargo test`; local servers only, no network, no Ollama
uv run newsearch serve --port 8000     # offline; builds the indexes whose inputs are present
uv run newsearch serve-rust --port 8001  # EXPERIMENTAL: /api/search from the Rust server, same contract
uv run newsearch mcp                   # the engine as MCP tools over stdio (see .mcp.json)
uv run newsearch mcp --index plus_prose --budget 6   # one index, `search` + `disclose` only, N calls
uv run newsearch reindex               # NETWORK + OLLAMA: crawl, prune, enrich, index -> reindex.json
uv run newsearch reindex --offline     # same, from the local page cache
uv run newsearch crawl                 # NETWORK: stages 2 and 3 only
uv run newsearch robots                # NETWORK (one request per host): read every robots.txt -> data/snapshot/robots.jsonl
uv run newsearch robots URL            # NETWORK: the crawler's verdict for one URL, nothing written
uv run newsearch enrich                # OLLAMA: stage 4 only (cached per article, prompt and model)
uv run newsearch index                 # stage 5 only
uv run newsearch embed                 # one vector per article for the topic map (OLLAMA only if --source is a model)
uv run newsearch map                   # clusters and positions -> data/snapshot/map.jsonl, map.json
uv run newsearch map-bench             # which vectors group the articles of a same query best -> eval/results/map-quality.json
uv run newsearch eval                  # relevance benchmark  -> eval/results/quality.json
uv run newsearch bench                 # performance benchmark -> eval/results/perf.json, perf-raw.json
uv run newsearch agent-bench           # CLAUDE (paid): agent answers + blind grades -> eval/results/agent.json
uv run newsearch followup build        # NETWORK the first time: feeds, crawl and the two indexes of each follow-up corpus
uv run newsearch followup pilot        # CLAUDE (paid, small): retrieval pilot on every follow-up corpus
uv run newsearch followup bench        # CLAUDE (paid): the follow-up benchmark -> eval/results/followup.json
uv run newsearch followup report       # rewrite followup/README.md (`--check` to verify only)
uv run newsearch tune                  # CLAUDE (paid, small): tokenizers and weights -> eval/results/tuning.json, docs/tuning.md
uv run newsearch report                # rewrite the README results block and docs/results.md
uv run newsearch report --check        # exit 1 if either is out of date
uv run newsearch pending               # unjudged pairs (JSONL, blind order)
uv run newsearch judge QID AID relevant|not_relevant [--note TEXT] [--judge agent] [--from-file F]
uv run newsearch ingest                # NETWORK: refresh the snapshot. Invalidates everything derived.
NEWSEARCH_ROOT=live uv run newsearch watch --ticks 96   # NETWORK: a corpus of its own, refreshed every 15 min (crawl every 4th)
NEWSEARCH_ROOT=scale uv run newsearch harvest --months 2026/10,2026/11 --warcs 24   # NETWORK (Common Crawl only): a large corpus of its own
NEWSEARCH_ROOT=scale uv run newsearch scale-bench pilot   # CLAUDE (paid, small): the first questions, to measure what one costs
NEWSEARCH_ROOT=scale uv run newsearch scale-bench draft   # CLAUDE (paid): every question, refused if it would pass the budget
NEWSEARCH_ROOT=scale uv run newsearch scale-bench score   # free: every question through every index -> eval/results/scale.json
```

`harvest` refuses the repository's corpus, like `watch`. A harvested corpus has no LLM keywords
(`plus_keywords` is unavailable there) and is never committed: only `eval/results/scale.json`,
which holds numbers and no article text.

`watch` refuses the repository's corpus and any corpus that has judgments: it rewrites the snapshot.
Both `ingest` and `watch` read the root's `feeds.json` or `feeds.opml` when present. A list is bounded
by `ingest.MAX_FEEDS`. Feeds on one host are read in sequence, and merge order follows the list.
Serve what it refreshes with `NEWSEARCH_ROOT=live uv run newsearch serve --port 8010`.
The reference model of `map-bench` is embedded with
`uv run --with torch --with transformers newsearch map-bench --embed clipstral` (NETWORK the first
time, then CPU): PyTorch is brought in for that command only and is not a dependency.

`NEWSEARCH_ROOT=followup/crosslang uv run newsearch search "..."` (or `serve`, `mcp`) points any
command at another corpus with the same layout; unset, every command works on the repository's own.
`enrich` needs Ollama running with the model named in `indexer/src/enrich.rs` (`MODEL`).
A Rust toolchain is required: there is no Python fallback for stages 2 to 5.
`eval`, `bench` and `agent-bench` need all three arms, hence the local prose cache (`crawl`).
`agent-bench` needs the Claude Code command line, logged in; finished runs are cached under `data/agent/`.

## Invariants

Two languages
- A stage has exactly one implementation. Do not re-implement stage logic in `indexer.py` or
  anywhere in Python; change the Rust and its tests.
- The file layout is the contract. A change to it is made in `config.Paths` and `store::Paths` together.
- `TOKENIZER` exists on both sides; `index.open_index` asserts they agree. `index --tokenizer` accepts
  only the strings in `index.rs` `TOKENIZERS`, for experiments; a server refuses any other file.

Layers
- `config` ← `engine` ← `benchmarks` ← `surfaces`: a module never imports a layer above its own,
  and nothing outside `surfaces/` imports FastAPI, uvicorn or MCP. `tests/test_architecture.py`
  fails otherwise. A benchmark that needs a surface starts it as a command (`agentbench` runs
  `python -m newsearch.surfaces.cli mcp`), never by import.
- Tests are split the same way: `test_engine.py`, `test_benchmarks.py`, `test_surfaces.py`,
  plus `test_e2e.py` (offline, through every layer) and `test_architecture.py`.

Two serving paths
- `retrieval.search` behind `api.py` is the reference: the UI, the MCP tools, `eval`, the
  engine latency of the decision rule and the agent benchmark all go through it.
- `serve.rs` is an experiment and stays one until it serves disclosure and the MCP tools too.
  It defines nothing: arms, weights, bounds and focusing patterns reach it in
  `data/index/search-server.json`, written by `rustserver.server_config`. Never add a rule in Rust.
- `test_the_rust_search_server_*` compare the two servers on every benchmark query, arm and level,
  and on every refusal. A change to `retrieval.py` or `api.search_endpoint` that the Rust server
  does not follow fails there.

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
  joined with `OR`, and bound as a parameter. The one operator ever in the expression is the
  `*` that `match_expression` writes after the quoted last word in `live` mode.
- `live` (search as you type) is off unless asked for: the word still being typed is matched as
  a beginning of word instead of as a word. Nothing else differs, a finished query ranks the
  same with or without it, and no benchmark, golden rank or MCP tool uses it. Both servers
  implement it; the parity tests send half-typed benchmark queries to both.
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
- An index file is never modified after it is renamed into place. Both servers map it into
  memory and rely on that. A build writes a temp file of its own, then renames it: a shared temp
  name let two concurrent builders publish each other's half-written file
  (`test_concurrent_builds_publish_one_complete_file_and_never_touch_it_again`).

Crawl
- `robots.txt` is honoured; one connection per host with a pause; a request has a total deadline.
- A robots.txt that cannot be read (5xx, 429, no answer) means nothing is requested on that host,
  and is not the publisher forbidding anything: the host's line in `robots.jsonl` says which.
  The status `robots` in `crawl.jsonl` means "not requested because of robots.txt"; the reason
  (the rule as written, or that the file was unreadable) is in `robots.jsonl`, never guessed in Python.
- `robots` is not a final status: the file is read again at each crawl.
- A group applies to this crawler only if it names its product token (`newsearch`) or `*`.
  A declared `Crawl-delay` is honoured as written up to `MAX_CRAWL_DELAY`; above it the host is
  not requested and the record says so.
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

Serving
- A request reads one `Serving` state (which index file per arm) and answers from it alone.
  On the repository's corpus it is resolved once, at startup.
- On a corpus that refreshes itself, `live.tick` writes `data/index/current.json` last, after
  every index it names exists. A server reads it at most every `RELOAD_CHECK_S` and switches only
  once every file it names opens; otherwise it keeps answering from the files it has.
  The Rust server and MCP sessions do not follow the pointer: they serve what they started with.
- `live.tick` refuses the repository root, `followup/` and any corpus with judgments.
  Articles are bounded by `live.RETENTION`, caches by what the snapshot still holds, index files
  to `GENERATIONS_KEPT`, the log of ticks to `RUNS_MAX_LINES`. `watch` ends after its `--ticks`.

Harvest
- A harvested corpus comes from an archive (CC-NEWS). The stage requests nothing from a
  publisher, keeps no raw page, and records which record of which file each article came from.
- A page is kept or counted: every page seen is in the corpus or in exactly one refusal reason
  (`harvest.json`; a test holds the sum). Bounds: `MIN_BODY_WORDS`, one copy of a story (SimHash
  within `SIMHASH_MAX_DISTANCE`), `max_per_host`, `target`, `max_warcs`.
- Files are admitted in the order of their names, whatever order they finish downloading in:
  the same files give the same corpus. A file that fails gives nothing and is read again.
- What makes two URLs one article is defined in `ingest.py` and passed to the stage. An article
  has one id whichever stage saw it first (`test_a_corpus_is_harvested_...` compares the two).
- The length rule counts unspaced scripts by character: a corpus of "all languages" must not
  drop Chinese or Thai for having no spaces.

Lookups and debugging views
- No endpoint reads a whole snapshot file to answer for one article: `catalog.get`.
- `retrieval.explain` never changes what `search` returns; its parts add up to the score, and
  beyond `EXPLAIN_MAX_HITS` and `EXPLAIN_MAX_TERMS` it says what it left unexplained.
- What a topic is (cohesion, words, heart, edge, sub-topics) is written by `map.rs`. Python
  and the UI select and count; they do not measure similarity.
- The map shows up to `MAX_TOPICS`; a topic of more than `SUBTOPIC_MEAN_SIZE` articles per
  sub-topic is cut again. `/api/map` returns a bounded sample of points and says so; counts
  are of the corpus, not of the sample.

Graph and map
- The index graph draws what BM25 has: two articles are tied by a term the model wrote for
  both, weighted by rarity. It is not a knowledge graph and is never called one.
- Vectors are stored as 32-bit floats, one file per source (`embed.rs` defines the format).
- Vectors (`data/embeddings/`) are a local cache keyed by the exact text and the exact source;
  a cache that does not match the corpus is refused, never drawn. Only `map.jsonl` and
  `map.json` are committed.
- The text embedded, the hash that pins it and the similarity are defined in Rust only. An
  `external:` source is embedded elsewhere from `embed --inputs` and read back in the same format.
- `config.MAP_SOURCE` is the verdict of `map-bench`; a test fails if the committed map, the
  verdict and the constant disagree. The control uses no model.
- The map is a drawing: positions say which topics are close, not how far. `map.json` says so
  in `layout`, and the UI repeats it.
- Same vectors, same map: the seed is a constant in `map.rs`.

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
- All benchmark queries, 50 warm-ups, 50 repetitions in-process, arms rotated.
- Engine time is measured around `retrieval.search` and kept per query, to read it against query length.
- Serving is measured on three servers that answer the same request: `python` (what `serve`
  runs), `python_workers` (the same app in several processes) and `rust`. They are all up at once
  and take turns under one load generator (`newsearch-indexer load`), at 1 and 8 clients. CPU and
  RSS are read on each server's processes; CPU per request counts the warm-up requests it answered.
- Compare Rust with `python_workers`, not with `python`, on anything concurrent: threads of one
  Python process queue on a lock inside SQLite that processes do not share.

Agent (`agentbench.py`, constants at the top of the file)
- The agent sees one index through `newsearch mcp --index ARM --budget N`: two tools, no index
  name, and the same `disclose` (same article text) whatever the index. Model, effort, prompt,
  tool budget and answer length are constants; built-in tools are off; sessions start in an
  empty directory outside the repository so that this file is not in the agent's context.
- Evaluators at three levels. Single step, code: Recall@10 of the first search the agent typed,
  against `judgments.jsonl` (`agentbench.step`; a card nobody judged counts for nothing). Trajectory,
  code: tool calls, tokens, latency. Final response: the judge's grades, and whether a cited
  article is judged relevant. All are pure functions of a transcript: adding one re-scores the
  cached runs, it does not re-run the agent.
- One run per (query, arm), plus the control a second time (`control_again`): the noise floor.
  Read every difference with the control against the control's difference with itself.
- The judge is another model. It sees the request, the intent, the answer and what the agent
  retrieved; not the index. A failed run is an answer not given, and is counted.
- **Do not tune the agent or judge prompt on the results.** A new prompt is a new
  `*_PROMPT_VERSION` and a full re-run. The agent benchmark does not enter `config.DECISION`.

Follow-up (`followup.py`, `followup/PROTOCOL.md`)
- A separate question on separate articles: is there a need for which the body must be indexed?
  It never changes `eval/queries.json`, `judgments.jsonl`, `config.DECISION` or the README verdict.
- Each corpus is a root under `followup/` with the layout of `config.Paths`. The same-language
  control reads the original snapshot in place and keeps its transcripts under `followup/news/`.
- A question is kept only if `followup.check` can show, word for word, where its decisive passage
  is. **Do not hand-edit `followup-questions.json`**, and do not loosen a check to keep a question.
- `followup.WIN` and `PROTOCOL.md` are fixed before `bench` runs; the result file records the
  protocol's hash. Changing a criterion after a run is a new protocol and a new run.
- The agent prompt of the follow-up tells the agent the language of the articles and to reword:
  title + summary must get its fair shot. It is the same prompt for both arms.

Map (`mapbench.py`, `config.MAP_RULE`)
- The question: which vectors put the articles that answer one query next to each other?
  For each query with at least two relevant articles, and each of them: the share of its 10
  nearest articles that are relevant to the same query. Paired bootstrap against the control.
- `MAP_RULE` is fixed before a run: a control that needs no model, candidates that can ship
  (served by Ollama), and a reference that is measured and never the verdict.
- It scores the vectors, not the clusters or the drawing. Judgments were pooled from BM25
  results, which favours the lexical control: the rule is conservative towards adding a model.
- `eval` also records `typing` in `quality.json`: how steady the list is while a query is typed.
  It uses no judgment and decides nothing.

Scale (`scalebench.py`, `config.SCALE_RULE`)
- Another corpus and another question than the judged benchmark: on a harvested corpus, a
  model writes one question per sampled article; an index is scored on whether it returns
  that article in ten results. It never touches `eval/queries.json`, `judgments.jsonl`,
  `config.DECISION` or the README verdict.
- A question is kept only if the passage it cites is in the article, word for word. **Do not
  loosen `scalebench.check` to keep a question, and do not tune the writer prompt on results**:
  a new prompt is a new `WRITER_VERSION`.
- The writer is paid. `pilot` measures the cost per article; `draft` refuses to start if the
  whole sample would pass `SCALE_RULE.budget_usd`, and stops if the money spent does.
- The rule: the candidate replaces the control at scale only if its gain is beyond chance and
  its ranking p95 is under `p95_ceiling_ms`. Results are given per language.
- Known bias, written in the result: a question written from the text favours the index that
  holds the text.

Indexing cost
- Indexing cost is measured by `pipeline.reindex`, per stage. The crawl is network-bound and the
  LLM is GPU-bound, so both report wall time and CPU time separately.
- Do not compare numbers across machines; the result files record the machine and versions.

## Generated files

| File | Written by | Commit it? |
| --- | --- | --- |
| `data/snapshot/articles.jsonl`, `manifest.json` | `ingest` | yes |
| `data/snapshot/crawl.jsonl` | `crawl`, `reindex` | yes |
| `data/snapshot/keywords.jsonl` | `enrich`, `reindex` | yes |
| `data/snapshot/robots.jsonl` | `crawl`, `robots` | yes |
| `data/snapshot/map.jsonl`, `map.json` | `map` | yes |
| `data/pages/`, `data/bodies/`, `data/index/` | `crawl`, `index`, `serve` | **no** (gitignored) |
| `data/embeddings/` | `embed`, `map`, `map-bench` (vectors, neighbours, what `map --assign` needs) | **no** (gitignored) |
| `live/` | `watch` (a whole corpus root: snapshot, caches, indexes, `data/runs.jsonl`) | **no** (gitignored) |
| `scale/` | `harvest`, `scale-bench` (a whole corpus root, its questions and the writer's sessions) | **no** (gitignored) |
| `eval/results/scale.json` | `scale-bench score` (numbers only) | yes |
| `data/index/catalog-*.sqlite` | any lookup by id (`catalog.py`) | **no** (gitignored) |
| `data/agent/` | `agent-bench` (transcripts quote the articles) | **no** (gitignored) |
| `eval/judgments.jsonl` | `judge` | yes |
| `eval/results/reindex.json` | `reindex` | yes |
| `eval/results/run-previous.json` | `evaluation.freeze_run` | yes |
| `indexer/target/` | `cargo build` | **no** (gitignored) |
| `eval/results/quality.json` | `eval` | yes |
| `eval/results/perf.json`, `perf-raw.json` | `bench` | yes |
| `eval/results/agent.json` | `agent-bench` | yes |
| `eval/results/map-quality.json` | `map-bench` | yes |
| `eval/tuning/judgments.jsonl`, `eval/results/tuning.json`, `docs/tuning.md` | `tune` | yes; kept apart from `eval/judgments.jsonl` |
| `eval/results/followup.json`, `followup/README.md` | `followup bench`, `followup report` | yes, never by hand |
| `followup/<corpus>/data/snapshot/`, `eval/followup-questions.json`, `eval/results/` | `followup build`, `pilot`, `bench` | yes |
| `followup/<corpus>/data/{pages,bodies,index,agent}/`, `followup/<corpus>/local/` | same (article text, transcripts, copied passages) | **no** (gitignored) |
| README block between `<!-- results:start/end -->`, `docs/results.md` | `report` | yes, never by hand |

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
- If `config.py`, `engine/retrieval.py`, anything under `indexer/src/` or any file under
  `data/snapshot/` changed: `eval` and `bench` were re-run and `uv run newsearch report --check` passes.
- If an arm, the MCP tools or an agent prompt changed: `agent-bench` was re-run (it calls a paid model; not otherwise).
- If `embed.rs`, `map.rs`, `config.MAP_RULE` or the snapshot changed: `embed`, `map-bench` and `map` were re-run,
  and `config.MAP_SOURCE` is the recorded verdict.
- No measured number in a doc or comment was typed by hand; no claim goes beyond what a result file shows.
- New bounds are named constants; new failure paths are recorded or logged, not swallowed.
- Commands quoted in `README.md` and here were run as written.
