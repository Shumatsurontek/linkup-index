"""Query-side performance benchmark, one column per arm.

Separate measurements, never mixed: engine latency (in-process, per query so it can be read
against query length), API latency (end to end on localhost), behaviour under concurrent
clients, server memory and CPU, and what each disclosure level costs in tokens.
Indexing cost is measured by `pipeline.reindex`, not here.
Raw samples go to perf-raw.json; perf.json is computed from them by `summarize`.
"""

import json
import math
import os
import platform
import socket
import sqlite3
import statistics
import subprocess
import sys
import threading
import time
from contextlib import contextmanager

import fastapi
import httpx
import uvicorn

from newsearch import config, disclosure, evaluation, index, retrieval, snapshot
from newsearch.config import Paths

try:
    import psutil
except ImportError:  # dev dependency; without it memory and CPU are reported as unavailable
    psutil = None

WARMUPS = 50
REPETITIONS = 50  # per query and arm, in-process
API_REPETITIONS = 20  # per query and arm, over HTTP
FRESH_CONNECTIONS = 20
LOAD_LEVELS = (1, 8)  # concurrent clients
LOAD_REQUESTS = 1200  # per arm and level
RSS_SAMPLE_S = 0.05
SERVER_START_TIMEOUT_S = 20.0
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


# --- server process -------------------------------------------------------------------------


@contextmanager
def running_server():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "newsearch.api:create_app", "--factory", "--host", "127.0.0.1",
         "--port", str(port), "--no-access-log", "--log-level", "warning"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,  # the structured search log is still produced, just discarded
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + SERVER_START_TIMEOUT_S
        while True:
            try:
                httpx.get(f"{base_url}/api/health", timeout=1.0).raise_for_status()
                break
            except httpx.HTTPError:
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("benchmark server did not start")
                time.sleep(0.05)
        yield process, base_url
    finally:
        process.terminate()
        process.wait(timeout=10)


def _get(client: httpx.Client, base_url: str, query: str, variant_id: str) -> httpx.Response:
    return client.get(f"{base_url}/api/search", params={"q": query, "variant": variant_id, "limit": config.DEFAULT_LIMIT})


def measure_api(base_url: str, queries: list[str], variant_ids: tuple[str, ...]) -> tuple[dict, dict]:
    """One keep-alive client, one request at a time. The clock stops when the full body has
    been received; the server-side retrieval time is read from the response afterwards."""
    end_to_end: dict[str, list[float]] = {v: [] for v in variant_ids}
    server_side: dict[str, list[float]] = {v: [] for v in variant_ids}
    with httpx.Client(timeout=REQUEST_TIMEOUT_S) as client:
        for step in range(WARMUPS):
            for variant_id in variant_ids:
                _get(client, base_url, queries[step % len(queries)], variant_id).raise_for_status()
        for repetition in range(API_REPETITIONS):
            for query in queries:
                for variant_id in _rotated(variant_ids, repetition):
                    started = time.perf_counter_ns()
                    response = _get(client, base_url, query, variant_id)
                    end_to_end[variant_id].append(_ms_since(started))
                    response.raise_for_status()
                    server_side[variant_id].append(response.json()["retrieval_ms"])
    return end_to_end, server_side


def load_run(base_url: str, queries: list[str], variant_id: str, clients: int, requests: int) -> dict:
    """`clients` threads, each with its own connection, send `requests` in total."""
    assert requests % clients == 0, "requests must divide evenly between clients"
    per_client = requests // clients
    latencies: list[list[float]] = [[] for _ in range(clients)]
    errors = [0] * clients
    start = threading.Barrier(clients + 1)

    def worker(slot: int) -> None:
        with httpx.Client(timeout=REQUEST_TIMEOUT_S) as client:
            start.wait()
            for step in range(per_client):
                started = time.perf_counter_ns()
                try:
                    ok = _get(client, base_url, queries[(slot + step) % len(queries)], variant_id).status_code == 200
                except httpx.HTTPError:
                    ok = False
                if ok:
                    latencies[slot].append(_ms_since(started))
                else:
                    errors[slot] += 1

    threads = [threading.Thread(target=worker, args=(slot,)) for slot in range(clients)]
    for thread in threads:
        thread.start()
    start.wait()
    started = time.perf_counter()
    for thread in threads:
        thread.join()
    return {"variant": variant_id, "clients": clients, "requests": requests, "errors": sum(errors),
            "duration_s": round(time.perf_counter() - started, 4), "latencies_ms": [value for per in latencies for value in per]}


class _RssSampler(threading.Thread):
    def __init__(self, process) -> None:
        super().__init__(daemon=True)
        self.process, self.peak, self.stop = process, 0, threading.Event()

    def run(self) -> None:
        while not self.stop.wait(RSS_SAMPLE_S):
            self.peak = max(self.peak, self.process.memory_info().rss)


def _cpu_seconds(process) -> float:
    times = process.cpu_times()
    return times.user + times.system


def measure_server(queries: list[str], variant_ids: tuple[str, ...]) -> dict:
    with running_server() as (popen, base_url):
        monitored = psutil.Process(popen.pid) if psutil else None
        rss_idle = monitored.memory_info().rss if monitored else None  # started, no search served yet
        sampler = _RssSampler(monitored) if monitored else None
        if sampler:
            sampler.start()

        api_ms, api_server_ms = measure_api(base_url, queries, variant_ids)

        runs = []
        half = LOAD_REQUESTS // 2
        for clients in LOAD_LEVELS:
            for order in (variant_ids, tuple(reversed(variant_ids))):  # forward then reversed: order effects cancel
                for variant_id in order:
                    cpu_before = _cpu_seconds(monitored) if monitored else None
                    run = load_run(base_url, queries, variant_id, clients, half)
                    run["cpu_s"] = round(_cpu_seconds(monitored) - cpu_before, 4) if monitored else None
                    runs.append(run)

        if sampler:
            sampler.stop.set()
            sampler.join()
        return {"api_ms": api_ms, "api_server_retrieval_ms": api_server_ms, "load": runs,
                "rss_idle_bytes": rss_idle, "rss_peak_bytes": sampler.peak if sampler else None}


# --- summary --------------------------------------------------------------------------------


def _latency(samples: list[float]) -> dict:
    return {"n": len(samples), "p50_ms": percentile(samples, 50), "p95_ms": percentile(samples, 95)}


def summarize(raw: dict) -> dict:
    """perf.json: every number here is derived from perf-raw.json and nothing else."""
    queries = raw["queries"]
    kinds = sorted({q["kind"] for q in queries})
    variants = {}
    for variant_id in raw["protocol"]["variants"]:
        per_query = raw["engine_ms"][variant_id]
        load = {}
        for clients in raw["protocol"]["load_levels"]:
            runs = [run for run in raw["load"] if run["variant"] == variant_id and run["clients"] == clients]
            latencies = [value for run in runs for value in run["latencies_ms"]]
            ok = len(latencies)
            cpu = None if any(run["cpu_s"] is None for run in runs) else sum(run["cpu_s"] for run in runs)
            load[str(clients)] = {
                "requests": sum(run["requests"] for run in runs),
                "ok": ok,
                "errors": sum(run["errors"] for run in runs),
                "throughput_rps": round(ok / sum(run["duration_s"] for run in runs), 1),
                "p50_ms": percentile(latencies, 50) if ok else None,
                "p95_ms": percentile(latencies, 95) if ok else None,
                "cpu_s_per_1k_requests": round(1000 * cpu / ok, 3) if cpu is not None and ok else None,
            }
        api = _latency(raw["api_ms"][variant_id])
        server_p50 = percentile(raw["api_server_retrieval_ms"][variant_id], 50)
        variants[variant_id] = {
            "index_id": raw["indexes"][variant_id]["index_id"],
            "index_size_bytes": raw["indexes"][variant_id]["size_bytes"],
            "engine": _latency([value for samples in per_query.values() for value in samples]),
            "engine_by_kind": {kind: _latency([value for q in queries if q["kind"] == kind for value in per_query[q["id"]]]) for kind in kinds},
            # One point per query: the median over its repetitions, to read latency against length.
            "engine_per_query": [{"id": q["id"], "kind": q["kind"], "words": q["words"], "median_ms": round(statistics.median(per_query[q["id"]]), 4)} for q in queries],
            "engine_total_s": round(sum(value for samples in per_query.values() for value in samples) / 1000, 4),
            "first_call": {"n": len(raw["first_call_ms"][variant_id]), "median_ms": statistics.median(raw["first_call_ms"][variant_id])},
            "api": {**api, "server_retrieval_p50_ms": server_p50, "overhead_p50_ms": round(api["p50_ms"] - server_p50, 4)},
            "load": load,
        }
    megabytes = lambda value: None if value is None else round(value / 1e6, 1)
    return {
        **{key: raw[key] for key in ("run_at", "snapshot_id", "article_count", "environment", "protocol", "unavailable", "disclosure")},
        "variants": variants,
        "server_rss_idle_mb": megabytes(raw["rss_idle_bytes"]),
        "server_rss_peak_mb": megabytes(raw["rss_peak_bytes"]),
        "external_calls_per_search": {"network": 0, "model": 0},
    }


def _environment() -> dict:
    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False).stdout.strip() or cpu
    return {
        "python": platform.python_version(), "sqlite": sqlite3.sqlite_version, "fastapi": fastapi.__version__, "uvicorn": uvicorn.__version__,
        "httpx": httpx.__version__, "platform": platform.platform(), "cpu": cpu, "cores": os.cpu_count(),
        "memory_gb": round(psutil.virtual_memory().total / 2**30) if psutil else None,
    }


def run(paths: Paths) -> dict:
    variant_ids = config.EXPERIMENT
    indexes = evaluation.open_arms(paths, variant_ids)
    queries = [{"id": q["id"], "kind": q["kind"], "query": q["query"], "words": len(retrieval.words(q["query"]))} for q in evaluation.load_queries(paths.queries)]
    texts = [q["query"] for q in queries]
    control = indexes[variant_ids[0]]

    raw = {
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "snapshot_id": control.snapshot_id,
        "article_count": control.article_count,
        "environment": _environment(),
        "protocol": {
            "variants": list(variant_ids),
            "columns": {v: list(config.VARIANTS[v].columns) for v in variant_ids},
            "queries": len(queries),
            "queries_by_kind": {kind: sum(1 for q in queries if q["kind"] == kind) for kind in sorted({q["kind"] for q in queries})},
            "warmups": WARMUPS, "repetitions": REPETITIONS, "api_repetitions": API_REPETITIONS, "fresh_connections": FRESH_CONNECTIONS,
            "load_levels": list(LOAD_LEVELS), "load_requests": LOAD_REQUESTS, "limit": config.DEFAULT_LIMIT,
            "server": "uvicorn, 1 process, sync endpoint in the default thread pool, structured log on",
            "load_generator": "Python threads with httpx keep-alive clients, same machine",
        },
        "unavailable": {} if psutil else {name: "psutil is not installed (uv sync installs it with the dev group)" for name in ("server_rss", "server_cpu")},
        "queries": [{key: q[key] for key in ("id", "kind", "words")} for q in queries],
        "indexes": {v: {"index_id": indexes[v].index_id, "size_bytes": index.index_path(paths, indexes[v].index_id).stat().st_size} for v in variant_ids},
        "engine_ms": measure_engine(indexes, queries),
        "first_call_ms": measure_first_call(paths, indexes, texts[0]),
        "disclosure": measure_disclosure(paths, indexes[variant_ids[-1]], variant_ids[-1], queries),
        **measure_server(texts, variant_ids),
    }
    summary = summarize(raw)
    snapshot.write_atomic(paths.perf_raw, (json.dumps(raw, separators=(",", ":")) + "\n").encode("utf-8"))
    snapshot.write_atomic(paths.perf, (json.dumps(summary, indent=1) + "\n").encode("utf-8"))
    return summary
