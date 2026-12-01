# newsearch

A small news search engine built to answer one question with evidence: **when the caller is
an agent, what is worth indexing: the feed summary, the crawled article, or keywords written
by a small LLM?**

The corpus is a frozen snapshot of 795 real articles from 12 English-language publishers. The
indexing pipeline has five stages, and the experiment compares three ways of ending it:

```
feeds ─▶ crawl ─▶ prune ─▶ enrich (small LLM) ─▶ index
         └────────── Rust indexer ───────────┘    ├─ summary_only   title + feed summary        control
                                                  ├─ plus_prose     + crawled article prose     crawl, no LLM
                                                  └─ plus_keywords  + LLM-written search terms  the LLM arm
```

`plus_prose` is there on purpose: without it, a gain from the keywords could not be told apart
from the gain of having crawled the page at all.

The caller this is built for is an agent harness. It sends a written request, reads **ten
compact cards**, and asks for more of an article only when it wants to read it (progressive
disclosure). So the metric that decides is **Recall@10**: of the articles known to be
relevant, how many are in those ten cards.

Four screens: **Search**, **Compare** (the three indexes side by side), **Pipeline** (each
stage, and one article followed from the feed to what a caller receives) and **Evaluation**
(the verdict, the three indexes on one row, and a cost simulator). The same engine is exposed
to an agent session as **MCP tools**.

Stack: the indexing stages are a Rust binary (`indexer/`: ureq, scraper, rusqlite); search,
disclosure, evaluation and the API are Python 3.12 (FastAPI, SQLite FTS5); the UI is vanilla
HTML/CSS/JS. The LLM (`gemma4-e2b`, local, through Ollama) runs at indexing time only: no
network or model call happens on the search path.

## Quickstart (offline, on the shipped snapshot)

Requires [uv](https://docs.astral.sh/uv/) and a Rust toolchain ([rustup](https://rustup.rs)).
The first command that needs an index builds the indexer (about a minute, once). After
`uv sync` and that build, nothing below touches the network.

```sh
uv sync
uv run newsearch serve          # http://127.0.0.1:8000
```

After a fresh clone two of the three indexes build from committed files (`summary_only` and
`plus_keywords`). The prose of the articles is never committed, so `plus_prose` and the two
deepest disclosure levels show as unavailable, with the command that fixes it:

```sh
uv run newsearch crawl          # NETWORK: fetches the pages politely, then extracts their prose
```

Five-minute demo:

1. **Search** `footballer suspended for skipping drug checks`, then **Compare the three indexes**.
   The control does not find the article; both candidates rank it first. The purple chips are
   what the LLM wrote; the filled ones matched the query.
2. **Pipeline → Follow one article**: type a few words of a headline, or use a shortcut. Each
   stage shows what it did with that article; the four level cards show what a caller receives
   as it asks for more, with the token cost of each.
3. **Evaluation**: the verdict, three cards (what each index finds and costs), then move the
   sliders: articles in the index, new articles a day, rebuilds a day, queries a second, cores
   per server.
4. In a Claude Code session opened in this repository, the `newsearch` MCP server gives the
   agent `search`, `compare_indexes`, `disclose` and `benchmark`. Ask it to compare the indexes
   on a request of yours.

## Commands

| Command | What it does |
| --- | --- |
| `uv run newsearch serve [--port 8000]` | Run the app; builds any index whose inputs are present |
| `uv run newsearch mcp` | The engine as MCP tools over stdio (configured in `.mcp.json`) |
| `uv run pytest` | Python tests, the Rust unit tests, and an offline end-to-end run on a local site and a fake LLM |
| `uv run newsearch reindex` | **Network + Ollama.** Crawl, prune, enrich, index; writes `eval/results/reindex.json` |
| `uv run newsearch reindex --offline` | Same, reusing the local page cache instead of crawling |
| `uv run newsearch crawl` / `enrich` / `index` | One stage at a time (each is cached and resumable) |
| `uv run newsearch eval` | Relevance benchmark, writes `eval/results/quality.json` |
| `uv run newsearch bench` | Query-side performance benchmark (~30 s), writes `eval/results/perf.json` |
| `uv run newsearch report` | Regenerate the results section below (`--check` to verify only) |
| `uv run newsearch search "tariffs" --variant plus_keywords` | One query from the terminal |
| `uv run newsearch pending` | Unjudged (query, article) pairs, blind and shuffled, as JSONL |
| `uv run newsearch judge p11 <article_id> not_relevant --note "why"` | Record a **human** correction, then re-run `eval` |
| `uv run newsearch ingest` | **Network.** Refresh the snapshot from the RSS feeds (invalidates everything derived) |

`eval` and `bench` need all three arms, so they need the prose cache (`crawl`) first.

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
| `plus_prose` | Engine p95 under the ceiling | pass | 2.52 ms, ceiling 10 ms |
| `plus_keywords` | Recall@10 gain, all in-corpus queries | pass | +6.9 pt, interval [+2.2, +12.5] |
| `plus_keywords` | Recall@10 on held-out queries | pass | 94% vs 87% on 24 queries |
| `plus_keywords` | Engine p95 under the ceiling | pass | 1.08 ms, ceiling 10 ms |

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

**Relevance** — snapshot `6f1d24c647e2` (795 articles, 529 with crawled prose), run 2026-12-01T11:36:08Z. Recall@10 = of the articles judged relevant for a query, the share among the ten results an agent is shown; 52 in-corpus queries, 126 relevant articles. An article is judged only if it reached the top 5 of some arm, so this is a lower bound on true recall. 496 judged (query, article) pairs: 496 by the agent, 0 by a human, 0 unjudged. Intervals are paired bootstrap over queries.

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

**Query-side performance** — snapshot `6f1d24c647e2`, run 2026-12-01T11:33:40Z on Apple M5 Max (18 cores, 64 GB), Python 3.12.13, SQLite 3.50.4, FastAPI 0.165.0, uvicorn 0.55.0. Localhost reference point, not a capacity promise.

| Measure | summary_only | plus_prose | plus_keywords | Conditions |
| --- | --- | --- | --- | --- |
| Index size on disk | 0.93 MB | 7.40 MB | 1.04 MB | 795 articles; includes the stored text of the indexed columns |
| Engine latency, p50 / p95 | 0.46 / 0.77 ms | 1.40 / 2.52 ms | 0.58 / 1.08 ms | n = 3000 per arm (60 queries x 50), after 50 warm-ups; monotonic clock around retrieval.search only, in-process |
| Engine p50 / p95, agent queries | 0.62 / 0.84 ms | 1.98 / 2.54 ms | 0.86 / 1.20 ms | 16 queries of that kind |
| Engine p50 / p95, keyword queries | 0.09 / 0.29 ms | 0.25 / 1.06 ms | 0.12 / 0.41 ms | 6 queries of that kind |
| Engine p50 / p95, long queries | 0.65 / 0.90 ms | 2.34 / 3.07 ms | 1.04 / 1.13 ms | 6 queries of that kind |
| Engine p50 / p95, natural queries | 0.30 / 0.49 ms | 1.14 / 1.50 ms | 0.41 / 0.64 ms | 17 queries of that kind |
| Engine p50 / p95, paraphrase queries | 0.46 / 0.61 ms | 1.37 / 1.84 ms | 0.57 / 0.74 ms | 15 queries of that kind |
| Engine CPU for the whole query set | 1.30 s | 4.27 s | 1.76 s | sum of the 3000 in-process ranking calls of one arm |
| Engine, first call on a new connection | 0.53 ms | 1.36 ms | 0.65 ms | median of 20 fresh connections; the file is in the OS page cache, so this is not a cold-disk figure |
| API end to end, p50 / p95 | 1.18 / 1.64 ms | 2.17 / 3.39 ms | 1.31 / 1.92 ms | n = 1200 per arm, one keep-alive client on localhost, clock stops when the full body is received |
| HTTP + JSON overhead, p50 | 0.69 ms | 0.70 ms | 0.70 ms | API p50 minus the retrieval time reported by the server in the same responses |
| 1 concurrent client: throughput · p95 · errors | 887 req/s · 1.56 ms · 0 | 456 req/s · 3.33 ms · 0 | 782 req/s · 1.81 ms · 0 | 1200 requests per arm; Python threads with httpx keep-alive clients, same machine, so throughput is a lower bound |
| Server CPU per 1,000 requests, 1 client | 0.88 CPU-s | 1.92 CPU-s | 1.03 CPU-s | user + system CPU seconds of the single server process, divided by successful requests |
| 8 concurrent clients: throughput · p95 · errors | 1613 req/s · 8.03 ms · 0 | 701 req/s · 16.91 ms · 0 | 1452 req/s · 9.10 ms · 0 | 1200 requests per arm; Python threads with httpx keep-alive clients, same machine, so throughput is a lower bound |
| Server CPU per 1,000 requests, 8 clients | 1.69 CPU-s | 8.38 CPU-s | 2.23 CPU-s | user + system CPU seconds of the single server process, divided by successful requests |
| Server memory (RSS), idle to peak | 54 to 102 MB | 54 to 102 MB | 54 to 102 MB | one uvicorn process serving all arms; idle = started, before the first search; peak sampled every 50 ms across the whole run |
| Tokens disclosed per result: L0 card · L1 summary · L2 passages · L3 full text | 73 · 140 · 260 · 1380 | 73 · 140 · 260 · 1380 | 73 · 140 · 260 · 1380 | mean over 296 top-5 results of the query set (203 with prose for L2 and L3); estimated as characters / 4 |
| External calls per search | 0 network · 0 model | 0 network · 0 model | 0 network · 0 model | the LLM runs at indexing time only; a search is one SQL statement on a local file |

<!-- results:end -->

### Reading the results

**`plus_prose` is the one to ship, by a rule written before the run.** Both candidates clear
the bar on Recall@10; the prose arm is the cheaper of the two to index, so it wins.

- **Crawling is what pays.** Indexing the article itself finds almost every relevant article
  an agent needs in its ten cards, and the gain is concentrated on paraphrases: requests that
  describe an event without the words of its headline.
- **The LLM keywords help, less, for more.** They beat the control too, but by less than the
  prose they were written from, and they are by far the most expensive stage of the pipeline.
  Their one clear advantage is at query time: an index barely larger than the control's and
  a fraction of the prose arm's CPU per query. If query cost were the binding constraint
  they would be the choice; the simulator shows at what scale that happens.
- **Agent-written requests were already easy.** The requests written by a second model keep
  the names of people and places, so plain BM25 on titles and summaries finds their article.
  What changed for them is cost: a request is now reduced to what it asks for (its exclusion
  clauses and its request vocabulary are dropped), which roughly halved ranking time on long
  requests, and cut it further for the prose index.
- **Rust bought CPU where there was CPU to buy.** Extraction costs about a third of what the
  Python version did and produces the same paragraphs for every article. The crawl is bound by
  the network and by politeness, and the enrichment by the model: a faster language changes
  neither. The model's stage is most of a reindex.

### What changed between the two rounds, and how much to trust it

The first round compared the arms on Hit@3 and kept the control. Three things changed after it:

1. **The metric.** The caller is an agent reading ten cards, so the rule now reads Recall@10.
   This was decided before any Recall@10 number was computed, but after the Hit@3 results were
   known. Scored with the new metric, the first-round system already had the keyword arm above
   the control; the "before" column above is that system, re-scored on today's judgments.
2. **The arms.** The body weight of the prose arm was lowered (tuned on the development
   queries only), the keyword prompt was rewritten to stick to the article's main story and to
   add descriptions and questions, and long requests are focused before ranking.
3. **The benchmark.** Sixteen requests written by a second model were added.

The changes in 2 were designed by someone who had read every benchmark query, including the
held-out ones. The before / after gain is therefore an upper estimate; the held-out rows are
the least contaminated evidence, and a fresh set of queries from real agent traffic is what
would settle it.

### Limits

- **Judgments are the agent's.** Every one is marked `agent` in `eval/judgments.jsonl`, with a
  note on the ambiguous calls. Correct any with `newsearch judge`; a human row is never
  overwritten by a later agent pass.
- **Recall@10 is a lower bound.** An article is judged only if it reached the top 5 of some
  arm, in either round. Relevant articles nobody surfaced are not counted for anyone.
- **A small benchmark.** A few dozen queries; the intervals say how much that is worth.
- **A third of the articles have no prose**: four publishers refuse or block the crawler. The
  bias check shows the prose arm still favours the articles it has prose for, less than before.
- **`plus_prose` is not reproducible byte for byte.** Pages change and the prose is not
  committed. The committed result files are those of the run; the UI flags any index that no
  longer matches them.
- **The cost simulator extrapolates.** Unit costs are measured on 795 articles and one
  machine; volumes, refresh rates and traffic are multiplied in. It is a model for a decision.
- **One model, two prompts, localhost numbers.**

### Next experiment

A day on scale rather than on relevance: the simulator says that this engine, which scores
every article matching any word of a request, stops fitting on one node well before a million
articles. The next step is to measure that instead of extrapolating it (a corpus of a few
hundred thousand articles), then to rank in two steps: a cheap first pass over titles,
summaries and keywords, and the prose only for the candidates it returns.

## Where things are

[`AGENTS.md`](AGENTS.md) has the code map, invariants and how to add an arm.
[`docs/architecture.md`](docs/architecture.md) has the data flow, the decisions that are
expensive to change, and what to measure as the corpus or traffic grows.

The interface follows the `gr-` design system of the Gorgias engineering blog figures. Inter
and Red Hat Mono are bundled under the SIL Open Font License. The display face, Feature Deck, is
licensed and not in this repository; drop `FeatureDeck-Regular-Web.woff2` in
`src/newsearch/static/fonts/local/` to use it, otherwise a system serif is used.
