# Architecture

One process, one SQLite file, three screens. The design goal is that a ranking change can be
compared, measured and explained in an afternoon.

## Flow

```
feeds ──ingest──▶ data/snapshot/articles.jsonl ──index──▶ data/index/news-<id>.sqlite
 (network)         canonical JSONL                         FTS5, immutable, gitignored
                   snapshot_id = sha256(file)[:12]                   │
                                                                     ▼
                        eval/queries.json ─┐            retrieval.search(index, query, variant)
                        eval/judgments.jsonl ├─▶ evaluation ◀────────┤
                                            │   quality.json         ├─▶ api  ─▶ Search / Compare
                                            └─▶ perf ◀───────────────┘        ─▶ Evaluation
                                                perf.json
```

- **Ingestion** (`ingest.py`) reads 25 RSS feeds from 12 publishers, keeps title, feed summary,
  date, canonical URL and provenance, and merges into the existing snapshot. It is the only step
  that needs the network and the only one that changes the corpus.
- **Snapshot** (`snapshot.py`) is a single sorted JSONL file. Its hash is the corpus version
  reported by every search response and every benchmark result.
- **Index** (`index.py`) is built from the snapshot into a temp file and renamed to
  `news-<snapshot_id>.sqlite`. A server resolves the snapshot id once at start and only opens
  that file, so it serves one corpus version until it restarts, and an interrupted build or
  refresh cannot damage what is being served.
- **Retrieval** (`retrieval.py`) turns free text into an `OR` of quoted terms and runs one SQL
  statement. The API, the relevance benchmark and the performance benchmark call the same function.
- **Evaluation** (`evaluation.py`, `perf.py`) writes JSON result files; `report.py` formats them
  for the README and the UI, so a number has one source.

## Decisions that are expensive to change

**1. The corpus version is the hash of a canonical file, and judgments are keyed by
`(query_id, article_id)` with `article_id = sha256(canonical URL)`.**
Why: results stay reproducible across machines and refreshes, and a judgment survives a
refresh. Content is first-seen-wins so the text that was judged does not change.
Cost of changing: every stored judgment and result refers to these ids.
Reconsider when: publishers' corrections must be reflected (needs versioned articles and
re-judging), or the snapshot outgrows git (around 100 MB; move the file to object storage keyed
by the same id).

**2. SQLite FTS5 is the index, with ranking expressed as `bm25()` column weights.**
Why: zero services, sub-millisecond queries at this size, and FTS5 was verified present in the
target Python. The whole engine is one file that can be rebuilt in milliseconds.
Cost of changing: `retrieval._SQL`, the tokenizer and the tie-break assume FTS5. The boundary is
the signature `search(index, query, variant, limit, offset) -> SearchResult`; a replacement
engine implements that and inherits both benchmarks and the UI.
Reconsider when: ranking needs signals FTS5 cannot express (per-field length normalization,
recency, embeddings), or serving needs more than one machine.

**3. Queries are an `OR` of stemmed words: no stop-word list, no phrase or proximity, no minimum match.**
Why: natural-language queries on short documents return nothing under `AND`; BM25's IDF already
discounts common words. Stemming (`porter`) is part of the shared tokenizer.
Cost of changing: it shifts every ranking, so all pooled judgments must be extended.
Reconsider when: observed today. Out-of-corpus queries return five results, and about 40% of
in-corpus top-5 slots are not relevant. A minimum-match rule is the next experiment.

**4. Relevance is judged on the pooled top 5 of the compared variants, with binary labels.**
Why: 79 judgments instead of thousands, and enough to say which of two rankings is better at the
top.
Cost of changing: metrics are only valid for the variants that fed the pool. A new variant adds
unjudged articles, which show as `incomplete` until judged.
Reconsider when: observed today. Hit@3 is 12/12 on both sides, so the benchmark cannot separate
variants; it needs harder queries before it needs graded labels.

## Growth scenarios

Limits marked **observed** come from `eval/results/perf.json` on this repo; **hypothesis** means
not measured here.

| Scenario | Watch | Test to run | First change if it hurts |
| --- | --- | --- | --- |
| **Corpus ×10** (8k articles) | Engine p95; index build time and size; share of the corpus a query matches | `newsearch ingest` over several days (the merge accumulates), then `newsearch bench` | Rank ids first, then load the five rows in a second statement. Then a minimum-match rule to shrink the matched set |
| **Traffic ×10** | p95 at 8+ clients; CPU-seconds per 1,000 requests; errors | Add levels to `perf.LOAD_LEVELS` and drive them with a compiled load generator, since the Python one may itself be the ceiling | More uvicorn workers. The index is immutable and read-only, so workers need no coordination |
| **More frequent refresh** | Build time versus refresh interval; snapshot size in git; age of benchmark results versus served snapshot | Run `ingest` on a schedule against a running server and check `/api/health` | Reload the index on a signal instead of a restart; add a retention rule (the merge never drops old articles); move the snapshot out of git |

What is **observed** today (figures in the README results table): engine latency is
sub-millisecond and smaller than the HTTP and JSON overhead around it; going from 1 to 8 clients
raises throughput and also raises CPU per request; the index build is negligible next to a
network refresh. A running server keeps serving its snapshot through a refresh and needs a
restart to pick up the new one (covered by `test_interrupted_build_leaves_the_previous_index_usable`).

What is **hypothesis**: that latency grows linearly with corpus size (it depends on how many
articles a query matches, and `OR` with common words matches many); that the two-statement
query helps (a one-off check on 10,000 synthetic documents during design went from 4.4 to 2.8 ms
p50, but that script is not in this repo); that the Python load generator, whose threads share
one interpreter lock, limits the 8-client figure; that workers scale throughput linearly; and
that the build stays negligible at 10× or 100×.

Day-one infrastructure is one process and one file because day-one traffic is one user.

## Why both `AGENTS.md` and `CLAUDE.md`

`AGENTS.md` is the single policy: the code map, commands, invariants and review bar, read by any
agent or engineer. `CLAUDE.md` is only Claude Code's entry point; it imports `AGENTS.md` and adds
the few things that are specific to that tool, so there is one policy to maintain and no second copy to drift.
