# Architecture

One serving process, one indexing binary, a few SQLite files, four screens. The design goal is
that a change to how articles are indexed can be reindexed, compared, costed and decided in an
afternoon, for a caller that is an agent reading ten result cards.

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
  everything it contains.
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

## Growth scenarios

Limits marked **observed** come from the result files in `eval/results/`; **hypothesis** means
not measured here.

| Scenario | Watch | Test to run | First change if it hurts |
| --- | --- | --- | --- |
| **Corpus ×10 and beyond** | Crawl and enrich wall time per reindex; engine p95 and CPU per query, which the cost simulator extrapolates in proportion to the index; index size | `newsearch ingest` over several days, then `newsearch reindex` and `newsearch bench` | Enrich only new articles (already cached per article); rank ids first and load the five rows in a second statement; a minimum-match rule to shrink the matched set |
| **Traffic ×10** | p95 at 8+ clients; CPU-seconds per 1,000 requests per arm; errors | Add levels to `perf.LOAD_LEVELS` and drive them with a compiled load generator | More uvicorn workers: indexes are immutable and read-only, so workers need no coordination |
| **More frequent refresh** | Stage wall times against the refresh interval; share of articles without prose; age of the benchmark against what is served | Run `reindex` on a schedule against a running server and check `/api/health` | Reload indexes on a signal instead of a restart; a retention rule (the snapshot merge never drops articles); move the caches off the working tree |

The Evaluation screen has a cost simulator for these scenarios: it multiplies the measured cost
of one article and one query by a corpus size, an ingest rate, a rebuild rate and a traffic.

**Observed** (figures in the README): enrichment dominates a full reindex and the crawl comes
second, while pruning and index builds are negligible; the prose arm costs several times the
query CPU and index size of the other two; keywords add little at query time; focusing a written
request cuts its ranking time; a running server keeps serving its indexes through a reindex and
needs a restart to pick up new ones.

**Hypothesis**: that ranking time grows in proportion to the index (this engine scores every
article that matches one word of the query; it was measured at one size only); that enrichment
time grows linearly with the corpus and can be spread over several model instances; that the Python load generator, whose threads share one interpreter
lock, limits the 8-client figures; that workers scale throughput linearly; that a body weight
below the title's removes the prose arm's bias toward crawled publishers.

Day-one infrastructure is one process and a few files because day-one traffic is one user.

## Why both `AGENTS.md` and `CLAUDE.md`

`AGENTS.md` is the single policy: the code map, commands, invariants and review bar, read by any
agent or engineer. `CLAUDE.md` is only Claude Code's entry point; it imports `AGENTS.md` and adds
the few things that are specific to that tool, so there is one policy to maintain and no second copy to drift.
