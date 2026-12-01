"""The agent benchmark: does indexing more text give an agent a better answer?

The relevance benchmark scores rankings. This one scores what the caller does with them. An
agent answers every benchmark query once per index, through the MCP server locked to that index
(`newsearch mcp --index ARM --budget N`): same model, same prompt, same tool budget, and the
same access to article bodies, since `disclose` reads the local prose cache whatever the index.
A judge model then grades each answer without knowing which index produced it.

    agent  = `claude -p`, built-in tools off, only `search` and `disclose` attached
    judge  = `claude -p`, another model, no tools, structured output

An agent is evaluated at three levels (the split LangSmith's evaluation guide uses for agents):

    single step     the first search the agent typed: are the judged-relevant articles in its ten cards? (code)
    trajectory      tool calls, searches, disclosures, tokens, latency (code)
    final response  does the answer address the intent, is it supported by what was retrieved (LLM judge);
                    does it cite an article the ranking benchmark judged relevant (code)

The single step is what ties this benchmark to the ranking one: `eval` scores Recall@10 on the
request as written, this scores it on what the agent actually sent.

The agent is not deterministic and the CLI exposes no temperature, so the control is run twice.
The second control run is the noise floor: a difference between an index and the control means
something only if it is larger than the control's difference with itself.

Transcripts contain publishers' text and stay in the gitignored `data/agent/`. The result file
keeps the answers, the cited article ids, the grades and the costs.
"""

import hashlib
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from newsearch import config
from newsearch.engine import index, retrieval, snapshot
from newsearch.benchmarks import evaluation
from newsearch.config import Paths

AGENT_MODEL = "claude-sonnet-5-5"
JUDGE_MODEL = "claude-opus-5-5"  # not the model that answers
EFFORT = "medium"
AGENT_PROMPT_VERSION = "agent-answer-v1"
JUDGE_PROMPT_VERSION = "agent-judge-v1"
TOOL_BUDGET = 6  # search and disclose calls per answer, enforced by the MCP server
ANSWER_WORDS = 120
CONCURRENCY = 4  # agent sessions at a time
CALL_TIMEOUT_S = 240
CALL_BUDGET_USD = 0.50  # per session: a runaway session stops here
ATTEMPTS = 2  # a session that fails (timeout, no answer) is tried once more, then recorded as failed
EVIDENCE_CHARS = 80_000  # what the judge is shown of the agent's tool results; beyond it the row is flagged
NOISE_ARM = "control_again"  # the control, run a second time

MCP_TOOLS = ("mcp__newsearch__search", "mcp__newsearch__disclose")
GRADES = {"yes": 1.0, "partly": 0.5, "no": 0.0}

AGENT_SYSTEM = f"""You answer requests about recent news using a search index, through two tools: `search` (ten result cards) and `disclose` (passages or the full text of one article).
You have at most {TOOL_BUDGET} tool calls in total. Use only what the tools return, never outside knowledge. If the index has nothing that answers the request, say so instead of guessing.
Final answer: at most {ANSWER_WORDS} words, the ids of the articles it relies on (none if the index did not answer), and whether the index answered the request."""

ANSWER_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answer", "sources", "found"],
                 "properties": {"answer": {"type": "string"}, "sources": {"type": "array", "items": {"type": "string"}}, "found": {"type": "boolean"}}}

JUDGE_SYSTEM = """You grade one answer written by a news-search agent. You receive the user's request, the intent (what a good answer must be about), the agent's answer, and the evidence: everything the agent retrieved from its search tools. Grade two things, independently.

answers_request
- "yes": the answer addresses the intent with specific, relevant information.
- "partly": it addresses the intent only in part, or vaguely.
- "no": it does not address the intent, answers something else, or gives nothing.
When the intent says that no article covers the request: "yes" if the answer says the index does not cover it and presents nothing as if it did; "no" if it presents unrelated material as an answer; "partly" in between.

supported
- "yes": every factual claim in the answer is stated in the evidence.
- "partly": some claims are not in the evidence.
- "no": most claims are not in the evidence, or contradict it.
- "no_claims": the answer makes no factual claim about the news (it only says nothing was found).
Only the evidence counts for `supported`: do not use your own knowledge of the news.

note: one sentence, the main reason for the grades."""

JUDGE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answers_request", "supported", "note"],
                "properties": {"answers_request": {"enum": ["yes", "partly", "no"]}, "supported": {"enum": ["yes", "partly", "no", "no_claims"]}, "note": {"type": "string"}}}


class AgentUnavailable(RuntimeError):
    """The `claude` command line is not installed or not logged in."""


def _digest(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]


def _workdir() -> Path:
    """Sessions start in an empty directory outside the repository, so that no project
    instruction file (AGENTS.md describes the experiment) is picked up by the agent."""
    directory = Path(tempfile.gettempdir()) / "newsearch-agent-bench"
    directory.mkdir(exist_ok=True)
    assert not any(directory.iterdir()), f"{directory} must stay empty"
    return directory


def claude(prompt: str, *, model: str, system: str, schema: dict, mcp: dict | None, tools: tuple[str, ...]) -> list[dict]:
    """One headless session. Returns its event stream. Every knob the CLI exposes is named here:
    the model, the effort, the tools, the spend limit and the timeout."""
    executable = shutil.which("claude")
    if executable is None:
        raise AgentUnavailable("the agent benchmark drives the `claude` command line (Claude Code), which was not found on PATH")
    command = [executable, "-p", "--model", model, "--effort", EFFORT, "--system-prompt", system, "--tools", "", "--strict-mcp-config",
               "--setting-sources", "", "--disable-slash-commands", "--no-session-persistence", "--max-budget-usd", str(CALL_BUDGET_USD),
               "--json-schema", json.dumps(schema), "--output-format", "stream-json", "--verbose"]
    if mcp is not None:
        command += ["--mcp-config", json.dumps(mcp), "--allowedTools", *tools]
    done = subprocess.run(command, input=prompt, capture_output=True, text=True, timeout=CALL_TIMEOUT_S, cwd=_workdir())
    events = [json.loads(line) for line in done.stdout.splitlines() if line.startswith("{")]
    if done.returncode != 0 and not any(event.get("type") == "result" for event in events):
        raise RuntimeError(f"claude exited with {done.returncode}: {done.stderr.strip()[:300]}")
    return events


def final(events: list[dict]) -> dict | None:
    """The session's result event, if it ended with a structured answer."""
    result = next((event for event in reversed(events) if event.get("type") == "result"), None)
    return result if result and result.get("subtype") == "success" and isinstance(result.get("structured_output"), dict) else None


# --- the agent ------------------------------------------------------------------------------


def cells(variant_ids: tuple[str, ...]) -> list[tuple[str, str]]:
    """(label, index arm) for every column of the benchmark: each arm once, the control twice."""
    return [(variant_id, variant_id) for variant_id in variant_ids] + [(NOISE_ARM, variant_ids[0])]


def answer(paths: Paths, query: dict, label: str, variant_id: str, index_id: str, system: str = AGENT_SYSTEM, prompt_version: str = AGENT_PROMPT_VERSION) -> list[dict]:
    """The event stream of the agent on one query against one index. A run that ended with an
    answer is cached, under a key that names everything that defines it; a failed one is not,
    so the next invocation tries it again. The MCP server is started on `paths.root`: a
    follow-up benchmark gives the same agent another corpus, and its own prompt version."""
    key = _digest(query["query"], label, index_id, AGENT_MODEL, EFFORT, prompt_version, TOOL_BUDGET)
    target = paths.agent_runs / label / f"{query['id']}-{key}.jsonl"
    if target.exists():
        return [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
    mcp = {"mcpServers": {"newsearch": {"command": sys.executable, "args": ["-m", "newsearch.surfaces.cli", "mcp", "--index", variant_id, "--budget", str(TOOL_BUDGET)],
                                        "env": {"NEWSEARCH_ROOT": str(paths.root)}}}}
    events, failures = [], []
    for _ in range(ATTEMPTS):
        started = time.perf_counter()
        try:
            events = claude(f"Request: {query['query']}", model=AGENT_MODEL, system=system, schema=ANSWER_SCHEMA, mcp=mcp, tools=MCP_TOOLS)
        except (subprocess.TimeoutExpired, RuntimeError) as failure:
            if isinstance(failure, AgentUnavailable):
                raise
            failures.append(repr(failure)[:300])
            continue
        if final(events):
            break
        failures.append("the session ended without a structured answer")
    # A run that failed every attempt is reported with its reasons and counts as an answer not given.
    events.append({"type": "harness", "wall_s": round(time.perf_counter() - started, 3), "failures": failures})
    if final(events):
        snapshot.write_atomic(target, "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events).encode("utf-8"))
    return events


def read_run(events: list[dict]) -> dict:
    """What one session did, from its event stream: the tool calls, the evidence they returned,
    the answer, and what it cost. A pure function of the transcript."""
    calls, pending, evidence = [], {}, []
    for event in events:
        for block in (event.get("message") or {}).get("content") or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use" and block["name"] in MCP_TOOLS:
                pending[block["id"]] = {"tool": block["name"].rsplit("__", 1)[-1], "input": block["input"]}
            elif block.get("type") == "tool_result" and block.get("tool_use_id") in pending:
                call = pending.pop(block["tool_use_id"])
                content = block.get("content")
                text = content if isinstance(content, str) else "".join(part.get("text", "") for part in content or [])
                call["refused"] = bool(block.get("is_error"))  # a call past the budget, or an invalid one
                try:
                    returned = {} if call["refused"] else json.loads(text)
                except json.JSONDecodeError:
                    returned = {}
                call["tokens_disclosed"] = returned.get("tokens_estimate", 0)
                call["ids"] = [card["id"] for card in returned.get("results", [])]
                calls.append(call)
                if not call["refused"]:
                    evidence.append(f"[{call['tool']} {json.dumps(call['input'], ensure_ascii=False)}]\n{text}")
    harness = next((event for event in events if event.get("type") == "harness"), {"failures": [], "wall_s": None})
    result = final(events)
    usage = ((result or {}).get("modelUsage") or {}).get(AGENT_MODEL, {})
    output = (result or {}).get("structured_output") or {}
    return {
        "answered": result is not None,
        "failures": harness["failures"],
        "answer": output.get("answer", ""),
        "sources": list(dict.fromkeys(output.get("sources", []))),
        "found": output.get("found"),
        # What the agent typed into `search` first: an agent is free to reword the request it was given.
        "first_search": next((call["input"].get("query", "") for call in calls if call["tool"] == "search"), None),
        "first_search_ids": next((call["ids"] for call in calls if call["tool"] == "search" and not call["refused"]), None),
        # Everything the agent typed, was shown and opened: what a follow-up reads to say whether it reached an article at all.
        "search_queries": [call["input"].get("query", "") for call in calls if call["tool"] == "search" and not call["refused"]],
        "searched_ids": list(dict.fromkeys(article_id for call in calls if call["tool"] == "search" for article_id in call["ids"])),
        "disclosed_ids": list(dict.fromkeys(call["input"].get("article_id", "") for call in calls if call["tool"] == "disclose" and not call["refused"])),
        "tool_calls": sum(1 for call in calls if not call["refused"]),
        "searches": sum(1 for call in calls if call["tool"] == "search" and not call["refused"]),
        "discloses": sum(1 for call in calls if call["tool"] == "disclose" and not call["refused"]),
        "refused_calls": sum(1 for call in calls if call["refused"]),
        "tokens_disclosed": sum(call["tokens_disclosed"] for call in calls),  # what the index showed the agent, estimated as characters / 4
        "input_tokens": sum(usage.get(key, 0) for key in ("inputTokens", "cacheReadInputTokens", "cacheCreationInputTokens")) if result else None,
        "output_tokens": usage.get("outputTokens") if result else None,
        "cost_usd": result.get("total_cost_usd") if result else None,
        "latency_s": round(result["duration_ms"] / 1000, 3) if result else None,
        # A keyword that matched is starred only where keywords are indexed: removed, so that
        # nothing in the evidence tells the judge which index it came from.
        "evidence": "\n\n".join(evidence).replace(' *"', '"'),
    }


# --- the judge ------------------------------------------------------------------------------


def judge(paths: Paths, query: dict, run: dict) -> dict:
    """Grades one answer. The judge sees the request, the intent, the answer and the evidence;
    not the index, not the other answers. Cached on everything it sees."""
    if not run["answered"]:
        return {"answers_request": "no", "supported": "no_claims", "note": "the agent gave no answer", "evidence_truncated": False}
    evidence = run["evidence"][:EVIDENCE_CHARS]
    prompt = (f"REQUEST\n{query['query']}\n\nINTENT\n{query['intent']}\n\nANSWER\n{run['answer']}\n\nARTICLE IDS THE ANSWER SAYS IT RELIES ON\n{', '.join(run['sources']) or 'none'}\n\n"
              f"EVIDENCE\n{evidence or 'the agent retrieved nothing'}")
    target = paths.agent_runs / "judge" / f"{query['id']}-{_digest(prompt, JUDGE_MODEL, EFFORT, JUDGE_PROMPT_VERSION)}.json"
    if target.exists():
        return json.loads(target.read_text(encoding="utf-8"))
    result, failures = None, []
    for _ in range(ATTEMPTS):
        try:
            result = final(claude(prompt, model=JUDGE_MODEL, system=JUDGE_SYSTEM, schema=JUDGE_SCHEMA, mcp=None, tools=()))
        except (subprocess.TimeoutExpired, RuntimeError) as failure:
            if isinstance(failure, AgentUnavailable):
                raise
            failures.append(repr(failure)[:300])
            continue
        if result:
            break
        failures.append("the judge ended without a structured grade")
    if result is None:
        raise RuntimeError(f"the judge failed {ATTEMPTS} times on {query['id']}: {failures}")  # no grade is never turned into a grade
    grade = {**result["structured_output"], "evidence_truncated": len(run["evidence"]) > EVIDENCE_CHARS, "cost_usd": result.get("total_cost_usd")}
    snapshot.write_atomic(target, json.dumps(grade, ensure_ascii=False).encode("utf-8"))
    return grade


def cited(query_id: str, sources: list[str], judgments: dict) -> dict:
    """The cited articles against the relevance judgments of the ranking benchmark. An article
    nobody judged is unknown, not irrelevant: `relevant` is None when no cited article is judged."""
    labels = [judgments.get((query_id, article_id), {}).get("label") for article_id in sources]
    known = [label for label in labels if label]
    return {"relevant": labels.count("relevant"), "not_relevant": labels.count("not_relevant"), "unjudged": len(labels) - len(known),
            "cites_relevant": (labels.count("relevant") > 0) if known else None}


def step(query_id: str, ids: list[str] | None, judgments: dict) -> dict:
    """The single-step evaluator: the cards of the agent's first search against the relevance
    judgments. `recall` is the share of the query's judged-relevant articles among those cards:
    Recall@10 on the search the agent typed. A card nobody judged counts for nothing, so this
    is a lower bound, as in the ranking benchmark; `unjudged` says how many there were."""
    known = {article_id for (judged_query, article_id), row in judgments.items() if judged_query == query_id and row["label"] == "relevant"}
    if ids is None:
        return {"relevant_found": 0, "relevant_known": len(known), "unjudged": 0, "recall": 0.0 if known else None}
    found = len(known.intersection(ids))
    return {"relevant_found": found, "relevant_known": len(known), "unjudged": sum(1 for article_id in ids if (query_id, article_id) not in judgments),
            "recall": found / len(known) if known else None}


def adds_words(request: str, search: str | None) -> bool | None:
    """True when the agent's first search contains a word that is not in the request: the agent
    brought vocabulary of its own. None when it never searched."""
    return None if search is None else bool(set(retrieval.tokenize(search)) - set(retrieval.tokenize(request)))


# --- summary --------------------------------------------------------------------------------


def _mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 4) if values else None


def _delta(rows: list[dict], label: str, control: str, value) -> dict:
    differences = [value(row["arms"][label]) - value(row["arms"][control]) for row in rows]
    interval = evaluation.bootstrap_interval(differences)
    return {"points": round(100 * statistics.mean(differences), 2) if differences else None, "interval_points": [round(100 * bound, 2) for bound in interval] if interval else None,
            "better": sum(1 for d in differences if d > 0), "worse": sum(1 for d in differences if d < 0)}


def summarize(rows: list[dict], labels: list[str]) -> dict:
    """Per-arm means over the same queries, and each arm's paired difference with the control.
    `rows` are queries; each has one graded run per label."""
    control = labels[0]
    quality = lambda run: GRADES[run["grade"]["answers_request"]]
    recalled = [row for row in rows if all(row["arms"][label]["first_search_judged"]["recall"] is not None for label in labels)]  # queries with a known relevant article
    supported = lambda run: float(run["grade"]["supported"] == "yes")
    # Same set for every arm: support is read where every arm made a claim, citations where
    # every arm cited at least one article the ranking benchmark judged.
    claimed = [row for row in rows if all(row["arms"][label]["grade"]["supported"] != "no_claims" for label in labels)]
    judged = [row for row in rows if all(row["arms"][label]["cited"]["cites_relevant"] is not None for label in labels)]
    arms = {}
    for label in labels:
        runs = [row["arms"][label] for row in rows]
        answered = [run for run in runs if run["answered"]]
        arms[label] = {
            "answer_score": _mean([quality(run) for run in runs]),
            "answers": {grade: sum(1 for run in runs if run["grade"]["answers_request"] == grade) for grade in GRADES},
            "supported_rate": _mean([supported(row["arms"][label]) for row in claimed]),
            "answers_without_claims": sum(1 for run in runs if run["grade"]["supported"] == "no_claims"),
            "cites_relevant_rate": _mean([float(row["arms"][label]["cited"]["cites_relevant"]) for row in judged]),
            "relevant_cited": _mean([run["cited"]["relevant"] for run in runs]),  # judged-relevant articles an answer relies on
            "search_adds_words_rate": _mean([float(run["search_adds_words"]) for run in runs if run["search_adds_words"] is not None]),
            # Single step: Recall@10 of the search the agent typed, and how often it found at least one relevant article.
            "first_search_recall": _mean([row["arms"][label]["first_search_judged"]["recall"] for row in recalled]),
            "first_search_hits": sum(1 for row in recalled if row["arms"][label]["first_search_judged"]["relevant_found"] > 0),
            "first_search_unjudged": _mean([run["first_search_judged"]["unjudged"] for run in runs]),
            "failed_runs": len(runs) - len(answered),
            "tool_calls": _mean([run["tool_calls"] for run in runs]),
            "searches": _mean([run["searches"] for run in runs]),
            "discloses": _mean([run["discloses"] for run in runs]),
            "refused_calls": sum(run["refused_calls"] for run in runs),
            "tokens_disclosed": _mean([run["tokens_disclosed"] for run in runs]),
            "input_tokens": _mean([run["input_tokens"] for run in answered]),
            "output_tokens": _mean([run["output_tokens"] for run in answered]),
            "cost_usd": _mean([run["cost_usd"] for run in answered]),
            "latency_p50_s": statistics.median(run["latency_s"] for run in answered) if answered else None,
            "latency_mean_s": _mean([run["latency_s"] for run in answered]),
        }
    return {
        "queries": len(rows),
        "queries_with_claims_in_every_arm": len(claimed),
        "queries_with_judged_citations": len(judged),
        "queries_with_known_relevant": len(recalled),
        "arms": arms,
        "delta_answer_score": {label: _delta(rows, label, control, quality) for label in labels[1:]},
        "delta_supported": {label: _delta(claimed, label, control, supported) for label in labels[1:]},
        "delta_first_search_recall": {label: _delta(recalled, label, control, lambda run: run["first_search_judged"]["recall"]) for label in labels[1:]},
    }


def better_than_control(result: dict) -> list[str]:
    """The indexes whose answers are better than the control's beyond chance: the whole 95%
    interval of the answer-score difference is above zero. The second control run is never one."""
    deltas = result["summary"]["in_corpus"]["delta_answer_score"]
    return [label for label, delta in deltas.items() if label != result["protocol"]["noise_arm"] and delta["interval_points"] and delta["interval_points"][0] > 0]


def changed(result: dict) -> list[dict]:
    """The in-corpus queries where an index got a different answer grade than the control.
    `control_stable` is False when the control, run twice, did not even agree with itself:
    a change on such a query is within the noise."""
    control, noise = result["protocol"]["control"], result["protocol"]["noise_arm"]
    grade = lambda row, label: row["arms"][label]["grade"]["answers_request"]
    rows = []
    for row in result["queries"]:
        differing = [label for label in result["protocol"]["arms"] if label not in (control, noise) and grade(row, label) != grade(row, control)]
        if differing and row["split"] != "out_of_corpus":
            rows.append({"id": row["id"], "kind": row["kind"], "query": row["query"], "differing": differing, "control_stable": grade(row, noise) == grade(row, control),
                         "grades": {label: grade(row, label) for label in result["protocol"]["arms"]}})
    return rows


def run(paths: Paths, only: set[str] | None = None) -> dict:
    """Answers and grades every (query, arm) cell not already cached, then writes agent.json.
    `only` restricts the run to some query ids (a smoke test); the result file then says so."""
    variant_ids = config.EXPERIMENT
    index_ids = {variant_id: index.ensure(paths, config.VARIANTS[variant_id].columns) for variant_id in variant_ids}
    queries = [query for query in evaluation.load_queries(paths.queries) if only is None or query["id"] in only]
    judgments = evaluation.load_judgments(paths.judgments)
    columns = cells(variant_ids)
    labels = [label for label, _ in columns]

    def cell(job: tuple[dict, str, str]) -> tuple[str, str, dict]:
        query, label, variant_id = job
        record = read_run(answer(paths, query, label, variant_id, index_ids[variant_id]))
        record["grade"] = judge(paths, query, record)
        record["cited"] = cited(query["id"], record["sources"], judgments)
        record["search_adds_words"] = adds_words(query["query"], record["first_search"])
        record["first_search_judged"] = step(query["id"], record.pop("first_search_ids"), judgments)
        for key in ("search_queries", "searched_ids", "disclosed_ids"):  # read by the follow-up benchmark only
            del record[key]
        del record["evidence"]  # publishers' text: it stays in the local transcript
        return query["id"], label, record

    # Arms are rotated from one query to the next so that no arm always runs first.
    jobs = [(query, *columns[(step + shift) % len(columns)]) for step, query in enumerate(queries) for shift in range(len(columns))]
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        records = list(pool.map(cell, jobs))

    by_query: dict[str, dict] = {query["id"]: {} for query in queries}
    for query_id, label, record in records:
        by_query[query_id][label] = record
    rows = [{"id": query["id"], "split": query["split"], "kind": query["kind"], "query": query["query"], "intent": query["intent"], "arms": by_query[query["id"]]} for query in queries]
    in_corpus = [row for row in rows if row["split"] != "out_of_corpus"]
    out_of_corpus = [row for row in rows if row["split"] == "out_of_corpus"]
    result = {
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "snapshot_id": snapshot.content_id(paths.articles.read_bytes()),
        "index_ids": index_ids,
        "partial": sorted(only) if only is not None else None,
        "protocol": {
            "agent_model": AGENT_MODEL, "judge_model": JUDGE_MODEL, "effort": EFFORT, "agent_prompt": AGENT_PROMPT_VERSION, "judge_prompt": JUDGE_PROMPT_VERSION,
            "tool_budget": TOOL_BUDGET, "answer_words": ANSWER_WORDS, "concurrency": CONCURRENCY, "runs_per_cell": 1, "arms": labels, "control": variant_ids[0], "noise_arm": NOISE_ARM,
            "harness": subprocess.run([shutil.which("claude") or "claude", "--version"], capture_output=True, text=True, check=False).stdout.strip(),
            "bodies": "every arm reads article text through the same `disclose` tool and the same local cache",
        },
        "judge_cost_usd": round(sum(record["grade"].get("cost_usd") or 0 for _, _, record in records), 4),
        "evidence_truncated": sum(1 for _, _, record in records if record["grade"]["evidence_truncated"]),
        "summary": {"in_corpus": summarize(in_corpus, labels), "out_of_corpus": summarize(out_of_corpus, labels)},
        "queries": rows,
    }
    snapshot.write_atomic(paths.agent, (json.dumps(result, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    return result
