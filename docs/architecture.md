# Architecture

One serving process, one indexing binary, a few SQLite files, four screens. The design goal is
that a change to how articles are indexed can be reindexed, compared, costed and decided in an
afternoon, for a caller that is an agent reading ten result cards.

Three benchmarks answer three different questions, and only the first one decides:
relevance (`eval`: does the index put the right articles in the ten cards), performance
(`bench`: what a query and a reindex cost), and the agent benchmark (`agent-bench`: does the
agent's answer actually change).

## Flow

```
            indexing time                                              query time
┌───────────────────────────────────────────────────────────────┐   ┌──────────────────────────────┐
 Python      └────────── Rust: newsearch-indexer ──────────────┘     Python: API and MCP tools
 1 feeds ──▶ 2 crawl ──▶ 3 prune ──▶ 4 enrich ──▶ 5 index           6 search ──▶ 7 disclose
 RSS         pages       prose       keywords      one FTS5 file     one SQL       L0 card
 articles    (cache)     (cache)     (small LLM)   per arm           statement     L1 summary
 .jsonl                  crawl.jsonl keywords.jsonl                               L2 passages
                                                                                   L3 full text
└───────────────────────────────────────────────────────────────┘   └──────────────────────────────┘
        eval/queries.json + eval/judgments.jsonl ──▶ evaluation ──▶ quality.json ─┐
        pipeline.reindex ──▶ reindex.json            perf ──▶ perf.json ──────────┼──▶ decide() ──▶ verdict
        agent (claude -p) ──MCP, one index──▶ answers ──▶ blind judge ──▶ agent.json   (reported, does not decide)
```

- **Feeds** (`ingest.py`): 25 RSS feeds, 12 publishers. The snapshot is one sorted JSONL file
  whose hash is the corpus version.
- **Crawl** (`crawl.rs`): fetches each article page once, politely, into a local cache.
- **Prune** (`prune.rs`): turns a page into paragraphs under their headings with a cascade of
  deterministic extractors (semantic container, then text density, then the whole document). The
  approach follows [dompruner](https://github.com/dong7812/dompruner-py); the code is ours, with
  no model. It was first written in Python; the Rust port returned the same paragraphs for
  every article before the Python was deleted.
- **Enrich** (`enrich.rs`): a 4.6B-parameter local model reads the title, the summary and the
  lead of the prose and writes, as schema-constrained JSON, keywords for the article's main
  story, descriptions of its actors for a caller who does not know the names, and the questions
  it answers.
- **Index** (`index.rs` builds, `index.py` opens): one FTS5 file per arm, named after a hash of
  everything it contains. A build writes its own temp file and renames it; nothing writes to a
  published file again, so servers map it into memory.
- **Search** (`retrieval.py`): a short query is ranked as typed; a written request is first
  reduced to what it asks for. Either becomes an `OR` of quoted terms, ranked by one SQL statement.
- **Disclose** (`disclosure.py`): a result starts as a card and grows only when asked.

Stages 2 to 4 are cached and resumable. Only stages 1, 2 and 4 leave the machine or call a model,
and none of them is on the query path.

## Decisions that are expensive to change

**0. The indexing stages are a separate Rust process; the boundary with Python is the files.**
Why: the stages are batch jobs that read files and write files, so a process per stage needs no
binding layer, can be run, timed and killed on its own, and uses every core for the one stage
that is CPU-bound (pruning). The query side stays in Python, where the ranking is one SQL
statement and iteration speed matters more than CPU.
Cost of changing: the file layout is duplicated in `config.Paths` and `store::Paths`, a Rust
toolchain is needed to run anything, and tests reach the stages through local HTTP servers
instead of in-process fakes.
Reconsider when: a stage needs to share state with the query side (an incremental index updated
in place), or when the toolchain requirement costs more than the CPU it saves. Today pruning is
about a third of its Python cost; the crawl and the model dominate a reindex and are unaffected.

**0b. The search endpoint has a second, experimental implementation in Rust; Python stays the reference.**
Why it exists: to measure what the query path costs outside Python. `serve.rs` answers
`/api/search` on the same index files, with the arms, bounds and focusing patterns written for
it by Python (`rustserver.server_config`), and a test holds its answers equal to Python's on
every benchmark query.
What the measurement showed (figures in the README, `perf.json`): for one request at a time it
removes most of the HTTP and JSON overhead, which is a fraction of a millisecond; under
concurrent clients it does more per core than the Python app, including against that app run as
several worker processes, which is the fair comparison. Two of the gains found on the way were
not about the language and were given to Python too: mapping the index file into memory, and
the build race described above. One was not transferable: SQLite counts allocations under a
process-wide lock that the standard `sqlite3` module cannot turn off, so threads of one Python
process queue there; Python's answer is processes.
Why it is not the default: it serves one endpoint. Disclosure, the MCP tools (the agent's real
entry point), evaluation and the decision rule all run on `retrieval.search`, so adopting it
today would mean two implementations of the ranking in production for a gain that only exists
under load this project does not have. It is also not hardened: no bound on open connections,
no timeout on a slow client, no reload.
Adopt it when (this bar was written after the measurement, which is a weakness): sustained
concurrent traffic makes CPU per request a real cost; the server also answers `disclose` and
backs the MCP tools, so that Python no longer ranks in production; parity is still exact; and it
has the bounds above. Until then: `newsearch serve-rust`, the benchmark, and the parity test.

**1. The LLM works at indexing time, never at query time.**
Why: a query stays one SQL statement on a local file, with no model latency, cost or failure mode.
The model's output is a file that can be read, diffed and evaluated before it serves anything.
Cost of changing: query-time rewriting or reranking would put a model on the hot path and make
latency, cost and availability depend on it.
Reconsider when: an indexing-time arm clearly beats the control and the remaining misses are
query-side (vocabulary the article never contained).

**2. Arms are separate physical indexes, identified by a hash of their inputs.**
Why: it is the only way the control stays exactly the control. In FTS5 a zero-weight column still
matches, and document length spans every indexed column. A content hash also means an index can
never be served against inputs it was not built from.
Cost of changing: index storage grows with the number of arms; today that is three small files.
Reconsider when: an arm is shipped. Then it becomes the single index and the others are deleted.

**3. Publishers' text stays in a local cache; the repository commits what was derived from it.**
Why: feed summaries are published for syndication, article bodies are not. Keywords, sizes and
hashes are enough to rebuild two of the three arms and to verify the third.
Cost of changing: committing the prose would make every arm reproducible from a clone, and would
redistribute copyrighted text.
Reconsider when: the corpus comes from a licensed source.

**4. The crawler takes no for an answer.**
Why: a 403 is the publisher's decision. Rotating User-Agents or driving a browser to get past it
would change what this project is. The price is visible in the results: a third of the corpus
has no prose, and the prose arm favours the rest.
Reconsider when: there is an agreement with the publisher, or an official API.

**5. The metric that decides is Recall@10, judged on the pooled top 5 of the compared arms, and
the decision rule is written before the run.**
Why: the caller is an agent that is shown ten cards and opens the ones it needs, so what matters
is whether the right articles are among the ten, not which is first. Judging only what some arm
ranked in its top 5 keeps the work to a few hundred labels; the rule keeps the control when the
benchmark is not decisive.
Cost of changing: recall is a lower bound (relevant articles nobody surfaced are unknown), and
metrics are only valid for the arms that fed the pool. A run is kept as data so a past system
can be re-scored when the labels grow.
Reconsider when: the callers are people reading three results (then Hit@3, which is still
reported), or when real agent traffic gives labels for free: what an agent opened after a
search is a relevance judgment.
Known weakness, measured: Recall@10 is computed on the request as written, and an LLM caller
does not send it as written. In the agent benchmark the agent reworded most of its searches, and
Recall@10 scored on those searches (`agentbench.step`) leaves the control close to the
candidates; its answers were as good on the control as on either. The rule is kept: it was
fixed before the run, and it is right for a caller that sends text as typed. Before another
indexing arm is built on this metric, decide which caller it is for, and make the agent tasks
hard enough not to be saturated.

## Growth scenarios

Limits marked **observed** come from the result files in `eval/results/`; **hypothesis** means
not measured here.

| Scenario | Watch | Test to run | First change if it hurts |
| --- | --- | --- | --- |
| **Corpus ×10 and beyond** | Crawl and enrich wall time per reindex; engine p95 and CPU per query, which the cost simulator extrapolates in proportion to the index; index size | `newsearch ingest` over several days, then `newsearch reindex` and `newsearch bench` | Enrich only new articles (already cached per article); rank ids first and load the five rows in a second statement; a minimum-match rule to shrink the matched set |
| **Traffic ×10** | p95 at 8+ clients; CPU-seconds per 1,000 requests per arm and per server; errors | Raise `perf.LOAD_LEVELS`: the load generator is compiled and drives all three servers | Worker processes (measured: indexes are immutable and read-only, so they need no coordination); then the Rust server if CPU per request is what costs |
| **More frequent refresh** | Stage wall times against the refresh interval; share of articles without prose; age of the benchmark against what is served | Run `reindex` on a schedule against a running server and check `/api/health` | Reload indexes on a signal instead of a restart; a retention rule (the snapshot merge never drops articles); move the caches off the working tree |

The Evaluation screen has a cost simulator for these scenarios: it multiplies the measured cost
of one article and one query by a corpus size, an ingest rate, a rebuild rate and a traffic.

**Observed** (figures in the README): enrichment dominates a full reindex and the crawl comes
second, while pruning and index builds are negligible; the prose arm costs more query CPU and
index size than the other two; keywords add little at query time; focusing a written
request cuts its ranking time; a running server keeps serving its indexes through a reindex and
needs a restart to pick up new ones. On the serving side: one Python process gains little
throughput from more clients and spends several times the CPU per request under contention;
worker processes fix that at the price of memory; the Rust server does more per core than either. An index larger than a connection's page cache was read from the file
again for every matched row until the file was memory-mapped.

**Hypothesis**: that ranking time grows in proportion to the index (this engine scores every
article that matches one word of the query; it was measured at one size only); that enrichment
time grows linearly with the corpus and can be spread over several model instances; that
throughput keeps growing with workers beyond the eight clients measured; that a body weight
below the title's removes the prose arm's bias toward crawled publishers. One earlier hypothesis
was wrong and is recorded as such: the Python load generator was not what limited the 8-client
figures, a lock inside SQLite was.

Day-one infrastructure is one process and a few files because day-one traffic is one user.

## Why both `AGENTS.md` and `CLAUDE.md`

`AGENTS.md` is the single policy: the code map, commands, invariants and review bar, read by any
agent or engineer. `CLAUDE.md` is only Claude Code's entry point; it imports `AGENTS.md` and adds
the few things that are specific to that tool, so there is one policy to maintain and no second copy to drift.
