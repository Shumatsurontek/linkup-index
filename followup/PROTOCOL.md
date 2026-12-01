# Follow-up: where does a full-text index pay for itself?

Written before the benchmark ran. `eval/results/followup.json` records the hash of this file.
The original benchmark (`eval/`, the README's Results) is not touched by anything here.

## Why

On the original snapshot, an agent answered as well on title + summary as on full text: it
rewords its searches, and that closes the gap. Rewording works when the title or the summary is
*about* what is asked. The follow-up looks for the case where it is not.

## Candidates, and how one was chosen

Three kinds of need were fixed before any article was read (`followup.NEEDS`):

| Need | The reader | Where the decisive passage is |
| --- | --- | --- |
| `screening` | tracks a person, company, product or identifier and does not know which story mentions it | body only |
| `fact_check` | follows the story the article covers and needs one figure, name or date | body only |
| `gist` | wants to know what happened | title or summary |

Three corpora: French-language press with questions asked in English (`crosslang`, the
cross-language candidate), vendor security notices and engineering posts (`technical`), and the
original English snapshot (`news`, the same-language control). Only feeds whose summary is a
few dozen words: a feed that carries the whole article has nothing left for the body to add.

A retrieval pilot (no agent, no judge; `pilot.json`, `pilot-screening.json`) gave each index the
same three reworded searches per question, written in the corpus language by the agent's model.
It showed where to look: for `fact_check` and `gist`, title + summary found the article as often
as full text, in every corpus; for `screening`, it did not, in every corpus. The need creates
the gap, not the language. After the first pilot, a check was added to hold screening questions
to their definition: a question that shares a content word with the title or summary names the
story, and is rejected.

**Chosen use case: entity screening** (due diligence, adverse-media monitoring, "is this name or
identifier mentioned anywhere, and what is said"). **Chosen corpus: the cross-language one.**
The pilot cannot rank the three corpora (about 20 questions each). `crosslang` is the candidate
that was asked for, its questions are the closest to a real analyst's, and its pilot gap was
the smallest of the three, so it is the hardest of the three for full text to win on.
`technical` is not benchmarked further: half of it is one publisher, and the writer discarded
most of its drafts for naming the story.

## The benchmark

- **Dataset.** New questions (`split: bench`), from articles used by no pilot: 30 `screening`
  and 10 `fact_check` on `crosslang`; 20 `screening` on `news`. Each has a reference answer.
  A writer model that is neither the agent nor the judge instantiates the need on a sampled
  article; code checks, word for word, that the evidence and the tracked name are in the body
  and not in the title or summary, that a screening question names the tracked entity, shares
  no content word with the title or summary, and that the entity is in at most two articles.
- **Arms.** `summary_only` and `plus_prose` on the same articles and questions, plus
  `summary_only` a second time (the noise floor).
- **Same for both arms.** The agent (`claude-sonnet-5-5`, effort medium, 6 tool calls, 120
  words), and one prompt that says what language the articles are in and tells the agent to
  search in that language and to reword a search that did not work. `disclose` returns the same
  article text whatever the index. The agent cannot tell which index it is on.
- **Evaluators.** Final response, LLM judge (`claude-opus-5-5`), blind to the index: does the
  answer state the reference fact (yes 1, partly 0.5, no 0), is it supported by what was
  retrieved. Code: was the source article among the cards of any search; was it cited.
- **One run per cell.** Paired bootstrap over questions for every difference.

## What counts as a win (all five, on `crosslang` screening)

1. **Size.** Answer score with `plus_prose` at least **20 points** above `summary_only`, and the
   95% interval of the difference entirely above zero.
2. **Beyond chance.** The lower bound of that interval is above the absolute difference between
   the two `summary_only` runs.
3. **Unreachable otherwise.** For at least **20%** of the questions, the `summary_only` agent
   never had the source article among its cards, in either run, and the `plus_prose` agent
   had it and answered correctly. Rewording, with six tool calls, did not get there.
4. **No harm where the body should not matter.** On `fact_check`, `plus_prose` is not more than
   10 points below `summary_only`.
5. **Affordable at query time.** Ranking p95 on the full-text index stays under the original
   rule's ceiling (10 ms), measured on the searches the agents typed.

If one fails, the case does not hold, and the report says which.

Not part of the verdict, reported next to it:
- **Same-language stratum** (`news` screening). If its gain is of the same order as the
  cross-language one, the gain is the body's, not translation's.
- **What it costs**: crawl time, bytes and CPU, index size, ranking time, for the same
  articles; and the share of articles whose publisher refuses the crawler, since questions are
  drawn only from articles that have a body. The gain measured here is conditional on having it.

## Known limits, before running

- The question writer read the body: the tracked name is spelled as the body spells it, which
  suits a word-matching index. A real watchlist has other spellings.
- Reference answers and grades are a model's.
- One run per cell, one agent, one prompt, a few hundred articles per corpus.
- Screening questions carry what an analyst knows about who they track (a role, a country),
  not the story. Whatever of that is in a title helps `summary_only`: the test leans its way.
