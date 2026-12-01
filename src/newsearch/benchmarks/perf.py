"""Query-side performance benchmark, one column per arm.

Separate measurements, never mixed: engine latency (in-process, per query so it can be read
against query length), then the two servers that answer /api/search (the Python app and the
Rust search server) driven by one compiled load generator: latency end to end, throughput,
server CPU and memory. Last, what each disclosure level costs in tokens.
Indexing cost is measured by `pipeline.reindex`, not here.
Raw samples go to perf-raw.json; perf.json is computed from them by `summarize`.
"""

import json
import math
import os
import platform
import sqlite3
import statistics
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from importlib import metadata
from pathlib import Path


from newsearch import config
from newsearch.engine import disclosure, index, indexer, retrieval, rustserver, snapshot
from newsearch.benchmarks import evaluation
from newsearch.config import Paths

try:
    import psutil
except ImportError:  # dev dependency; without it memory and CPU are reported as unavailable
    psutil = None

WARMUPS = 50
REPETITIONS = 50  # per query and arm, in-process
FRESH_CONNECTIONS = 20
LOAD_LEVELS = (1, 8)  # concurrent clients
LOAD_REQUESTS = 1200  # per server, arm and level
LOAD_WARMUPS = 20  # per connection, before the clock starts
PYTHON_WORKERS = max(LOAD_LEVELS)  # worker processes of the multi-process Python server: one per client of the highest level
SERVER_SETTLE_S = 2.0
RSS_SAMPLE_S = 0.05
REQUEST_TIMEOUT_S = 10.0


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile: always an observed sample."""
    assert values, "percentile of no samples"
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def _ms_since(started_ns: int) -> float:
    return round((time.perf_counter_ns() - started_ns) / 1e6, 4)


def _rotated(variant_ids: tuple[str, ...], step: int) -> tuple[str, ...]:
    """Rotate which arm goes first so drift (thermal, caches) is shared equally."""
    shift = step % len(variant_ids)
    return variant_ids[shift:] + variant_ids[:shift]


# --- engine, in-process ---------------------------------------------------------------------


def measure_engine(indexes: dict[str, index.Index], queries: list[dict]) -> dict[str, dict[str, list[float]]]:
    """samples[arm][query_id] = latencies in ms. The clock surrounds retrieval.search only."""
    variant_ids = tuple(indexes)
    for step in range(WARMUPS):
        for variant_id in variant_ids:
            retrieval.search(indexes[variant_id], queries[step % len(queries)]["query"], config.VARIANTS[variant_id], config.DEFAULT_LIMIT)
    samples: dict[str, dict[str, list[float]]] = {v: {q["id"]: [] for q in queries} for v in variant_ids}
    for repetition in range(REPETITIONS):
        for query in queries:
            for variant_id in _rotated(variant_ids, repetition):
                started = time.perf_counter_ns()
                retrieval.search(indexes[variant_id], query["query"], config.VARIANTS[variant_id], config.DEFAULT_LIMIT)
                samples[variant_id][query["id"]].append(_ms_since(started))
    return samples


def measure_first_call(paths: Paths, indexes: dict[str, index.Index], query: str) -> dict[str, list[float]]:
    """First search on a brand-new connection. The file is in the OS page cache: this shows
    connection and schema-load cost, not a cold disk."""
    variant_ids = tuple(indexes)
    samples: dict[str, list[float]] = {v: [] for v in variant_ids}
    for step in range(FRESH_CONNECTIONS):
        for variant_id in _rotated(variant_ids, step):
            fresh = index.open_index(paths, indexes[variant_id].index_id)
            started = time.perf_counter_ns()
            retrieval.search(fresh, query, config.VARIANTS[variant_id], config.DEFAULT_LIMIT)
            samples[variant_id].append(_ms_since(started))
            fresh.conn.close()
    return samples


def measure_disclosure(paths: Paths, idx: index.Index, variant_id: str, queries: list[dict]) -> dict:
    """Estimated tokens one result costs at each disclosure level, over the top results of
    every benchmark query. Levels 2 and 3 are averaged over the results that have prose."""
    levels: dict[str, list[int]] = {"L0": [], "L1": [], "L2": [], "L3": []}
    for query in queries:
        for hit in retrieval.search(idx, query["query"], config.VARIANTS[variant_id], config.DEFAULT_LIMIT).hits:
            levels["L0"].append(disclosure.card(hit, 0)["tokens_estimate"])
            levels["L1"].append(disclosure.card(hit, 1)["tokens_estimate"])
            try:
                blocks = disclosure.load_body(paths, hit.id)
            except disclosure.BodyUnavailable:
                continue
            levels["L2"].append(disclosure.passages(blocks, query["query"])["tokens_estimate"])
            levels["L3"].append(disclosure.body(blocks)["tokens_estimate"])
    return {
        "arm": variant_id,
        "results": len(levels["L0"]),
        "results_with_prose": len(levels["L3"]),
        "mean_tokens": {level: round(statistics.mean(values), 1) if values else None for level, values in levels.items()},
        "note": "tokens are estimated as characters / 4",
    }


# --- the two servers, one load generator ----------------------------------------------------


def running_python(paths: Paths, workers: int = 1):
    assert paths == config.PATHS, "the uvicorn factory serves the repository's own data"
    return rustserver.on_free_port(lambda port: [sys.executable, "-m", "uvicorn", "newsearch.surfaces.api:create_app", "--factory", "--host", "127.0.0.1",
                                                 "--port", str(port), "--workers", str(workers), "--no-access-log", "--log-level", "warning"], "Python")


# What answers GET /api/search. Same index files, same contract (tests/test_surfaces.py checks it).
# `python` is what `newsearch serve` runs. `python_workers` is how that app is scaled across cores:
# threads of one process queue on a lock inside SQLite (profiled), processes do not share it.
SERVERS = {"python": running_python, "python_workers": lambda paths: running_python(paths, PYTHON_WORKERS), "rust": rustserver.running}
SERVER_NOTES = {"python": "uvicorn, 1 process, sync endpoint in the default thread pool, structured log on",
                "python_workers": f"the same app in {PYTHON_WORKERS} uvicorn worker processes",
                "rust": "newsearch-indexer serve, experimental: 1 process, tiny_http, one ranking thread per core, structured log on; answers /api/search only"}


def load_run(paths: Paths, base_url: str, queries_file: Path, variant_id: str, clients: int, requests: int) -> dict:
    """`clients` keep-alive connections send `requests` in total. The generator is the Rust
    `load` subcommand for both servers, so the client is not what is being compared."""
    assert requests % clients == 0, "requests must divide evenly between clients"
    run = indexer.run("load", paths, "--base-url", base_url, "--queries", str(queries_file), "--variant", variant_id, "--clients", str(clients),
                      "--requests", str(requests), "--warmups", str(LOAD_WARMUPS), "--limit", str(config.DEFAULT_LIMIT), "--timeout-ms", str(int(REQUEST_TIMEOUT_S * 1000)))
    run["client_cpu_s"] = run.pop("cpu_s")  # what indexer.run measured is the generator, not the server
    return run


def _family(process) -> list:
    """The server process and its worker processes."""
    return [process, *process.children(recursive=True)]


def _rss(process) -> int:
    return sum(member.memory_info().rss for member in _family(process))


class _RssSampler(threading.Thread):
    def __init__(self, process) -> None:
        super().__init__(daemon=True)
        self.process, self.peak, self.stop = process, 0, threading.Event()

    def run(self) -> None:
        while not self.stop.wait(RSS_SAMPLE_S):
            self.peak = max(self.peak, _rss(self.process))


def _cpu_seconds(process) -> float:
    return sum(times.user + times.system for times in (member.cpu_times() for member in _family(process)))


def measure_servers(paths: Paths, queries: list[str], variant_ids: tuple[str, ...]) -> dict:
    """Both servers are up for the whole measurement and take turns, so drift (thermal, caches)
    is shared. A server's CPU is read only around its own runs; the other one is idle meanwhile."""
    queries_file = paths.index / "bench-queries.json"
    snapshot.write_atomic(queries_file, json.dumps(queries).encode("utf-8"))
    with ExitStack() as stack:
        started = {name: stack.enter_context(start(paths)) for name, start in SERVERS.items()}
        # The Rust binary bundles its own SQLite, which need not be the version Python links.
        rust_sqlite = rustserver.health(started["rust"][1])["sqlite"]
        monitored = {name: psutil.Process(popen.pid) if psutil else None for name, (popen, _) in started.items()}
        time.sleep(SERVER_SETTLE_S)  # worker processes finish starting
        rss_idle = {name: _rss(process) if process else None for name, process in monitored.items()}  # started, no search served yet
        # One unmeasured pass per server and arm: every worker opens its connections before the clock runs.
        for name, (_, base_url) in started.items():
            for variant_id in variant_ids:
                load_run(paths, base_url, queries_file, variant_id, max(LOAD_LEVELS), LOAD_REQUESTS // 2)
        samplers = {name: _RssSampler(process) for name, process in monitored.items() if process}
        for sampler in samplers.values():
            sampler.start()

        runs = []
        half = LOAD_REQUESTS // 2
        for clients in LOAD_LEVELS:
            for step, order in enumerate((variant_ids, tuple(reversed(variant_ids)))):  # forward then reversed: order effects cancel
                for variant_id in order:
                    for name in _rotated(tuple(SERVERS), step):
                        process, base_url = monitored[name], started[name][1]
                        cpu_before = _cpu_seconds(process) if process else None
                        run = load_run(paths, base_url, queries_file, variant_id, clients, half)
                        run["server_cpu_s"] = round(_cpu_seconds(process) - cpu_before, 4) if process else None
                        runs.append({"server": name, **run})

        for sampler in samplers.values():
            sampler.stop.set()
            sampler.join()
        return {"load": runs, "rust_sqlite": rust_sqlite, "rss_bytes": {name: {"idle": rss_idle[name], "peak": samplers[name].peak if name in samplers else None} for name in SERVERS}}


# --- summary --------------------------------------------------------------------------------


def _latency(samples: list[float]) -> dict:
    return {"n": len(samples), "p50_ms": percentile(samples, 50), "p95_ms": percentile(samples, 95)}


def _load_summary(runs: list[dict]) -> dict:
    latencies = [value for run in runs for value in run["latencies_ms"]]
    retrieval = [value for run in runs for value in run["server_retrieval_ms"]]
    ok = len(latencies)
    # The server also answered the warm-up requests while its CPU was being read.
    answered = ok + sum(run["warmup_requests"] for run in runs)
    cpu = None if any(run["server_cpu_s"] is None for run in runs) else sum(run["server_cpu_s"] for run in runs)
    p50 = percentile(latencies, 50) if ok else None
    return {
        "requests": sum(run["requests"] for run in runs),
        "ok": ok,
        "errors": sum(run["errors"] for run in runs),
        "throughput_rps": round(ok / sum(run["duration_s"] for run in runs), 1),
        "p50_ms": p50,
        "p95_ms": percentile(latencies, 95) if ok else None,
        # Ranking time as each server reports it in its responses; the rest of a request is HTTP and JSON.
        "server_retrieval_p50_ms": percentile(retrieval, 50) if ok else None,
        "server_retrieval_mean_ms": round(statistics.mean(retrieval), 4) if ok else None,
        "overhead_p50_ms": round(p50 - percentile(retrieval, 50), 4) if ok else None,
        "cpu_s_per_1k_requests": round(1000 * cpu / answered, 4) if cpu is not None and answered else None,
        "client_cpu_s_per_1k_requests": round(1000 * sum(run["client_cpu_s"] for run in runs) / answered, 4) if answered else None,
    }


def summarize(raw: dict) -> dict:
    """perf.json: every number here is derived from perf-raw.json and nothing else."""
    queries = raw["queries"]
    kinds = sorted({q["kind"] for q in queries})
    variants = {}
    for variant_id in raw["protocol"]["variants"]:
        per_query = raw["engine_ms"][variant_id]
        variants[variant_id] = {
            "index_id": raw["indexes"][variant_id]["index_id"],
            "index_size_bytes": raw["indexes"][variant_id]["size_bytes"],
            "engine": _latency([value for samples in per_query.values() for value in samples]),
            "engine_by_kind": {kind: _latency([value for q in queries if q["kind"] == kind for value in per_query[q["id"]]]) for kind in kinds},
            # One point per query: the median over its repetitions, to read latency against length.
            "engine_per_query": [{"id": q["id"], "kind": q["kind"], "words": q["words"], "median_ms": round(statistics.median(per_query[q["id"]]), 4)} for q in queries],
            "engine_total_s": round(sum(value for samples in per_query.values() for value in samples) / 1000, 4),
            "first_call": {"n": len(raw["first_call_ms"][variant_id]), "median_ms": statistics.median(raw["first_call_ms"][variant_id])},
        }
    megabytes = lambda value: None if value is None else round(value / 1e6, 1)
    serving = {}
    for server in raw["protocol"]["servers"]:
        serving[server] = {
            "rss_idle_mb": megabytes(raw["rss_bytes"][server]["idle"]),
            "rss_peak_mb": megabytes(raw["rss_bytes"][server]["peak"]),
            "variants": {variant_id: {str(clients): _load_summary([run for run in raw["load"] if (run["server"], run["variant"], run["clients"]) == (server, variant_id, clients)])
                                      for clients in raw["protocol"]["load_levels"]} for variant_id in raw["protocol"]["variants"]},
        }
    return {
        **{key: raw[key] for key in ("run_at", "snapshot_id", "article_count", "environment", "protocol", "unavailable", "disclosure")},
        "variants": variants,
        "serving": serving,
        "external_calls_per_search": {"network": 0, "model": 0},
    }


def _environment() -> dict:
    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False).stdout.strip() or cpu
    return {
        "python": platform.python_version(), "sqlite": sqlite3.sqlite_version, # Versions read from the installed packages: the benchmark launches the servers, it does not import them.
        "fastapi": metadata.version("fastapi"), "uvicorn": metadata.version("uvicorn"),
        "platform": platform.platform(), "cpu": cpu, "cores": os.cpu_count(),
        "memory_gb": round(psutil.virtual_memory().total / 2**30) if psutil else None,
    }


def run(paths: Paths) -> dict:
    variant_ids = config.EXPERIMENT
    indexes = evaluation.open_arms(paths, variant_ids)
    queries = [{"id": q["id"], "kind": q["kind"], "query": q["query"], "words": len(retrieval.words(q["query"]))} for q in evaluation.load_queries(paths.queries)]
    texts = [q["query"] for q in queries]
    control = indexes[variant_ids[0]]

    served = measure_servers(paths, texts, variant_ids)
    raw = {
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "snapshot_id": control.snapshot_id,
        "article_count": control.article_count,
        "environment": {**_environment(), "rust_sqlite": served.pop("rust_sqlite")},
        "protocol": {
            "variants": list(variant_ids),
            "columns": {v: list(config.VARIANTS[v].columns) for v in variant_ids},
            "queries": len(queries),
            "queries_by_kind": {kind: sum(1 for q in queries if q["kind"] == kind) for kind in sorted({q["kind"] for q in queries})},
            "warmups": WARMUPS, "repetitions": REPETITIONS, "fresh_connections": FRESH_CONNECTIONS,
            "load_levels": list(LOAD_LEVELS), "load_requests": LOAD_REQUESTS, "load_warmups": LOAD_WARMUPS, "limit": config.DEFAULT_LIMIT,
            "servers": list(SERVERS), "server_notes": SERVER_NOTES,
            "load_generator": "newsearch-indexer load: Rust threads, one keep-alive connection each, same machine; the two servers take turns",
        },
        "unavailable": {} if psutil else {name: "psutil is not installed (uv sync installs it with the dev group)" for name in ("server_rss", "server_cpu")},
        "queries": [{key: q[key] for key in ("id", "kind", "words")} for q in queries],
        "indexes": {v: {"index_id": indexes[v].index_id, "size_bytes": index.index_path(paths, indexes[v].index_id).stat().st_size} for v in variant_ids},
        "engine_ms": measure_engine(indexes, queries),
        "first_call_ms": measure_first_call(paths, indexes, texts[0]),
        "disclosure": measure_disclosure(paths, indexes[variant_ids[-1]], variant_ids[-1], queries),
        **served,
    }
    summary = summarize(raw)
    snapshot.write_atomic(paths.perf_raw, (json.dumps(raw, separators=(",", ":")) + "\n").encode("utf-8"))
    snapshot.write_atomic(paths.perf, (json.dumps(summary, indent=1) + "\n").encode("utf-8"))
    return summary
