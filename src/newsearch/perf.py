"""Performance benchmark on the shipped snapshot.

Five separate measurements, never mixed: index build, engine latency (in-process), API latency
(end to end on localhost), behaviour under concurrent clients, and server memory / CPU.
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
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import fastapi
import httpx
import uvicorn

from newsearch import config, evaluation, index, retrieval, snapshot

try:
    import psutil
except ImportError:  # dev dependency; without it memory and CPU are reported as unavailable
    psutil = None

WARMUPS = 50
REPETITIONS = 100  # per query and variant: 14 queries -> 1,400 samples per variant
FRESH_CONNECTIONS = 20
INDEX_BUILDS = 5
LOAD_LEVELS = (1, 8)  # concurrent clients
LOAD_REQUESTS = 2000  # per variant and level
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


def _interleaved(variant_ids: tuple[str, ...], step: int) -> tuple[str, ...]:
    """Alternate which variant goes first so drift (thermal, caches) is shared equally."""
    return variant_ids if step % 2 == 0 else tuple(reversed(variant_ids))


# --- 1. index build ------------------------------------------------------------------------


def measure_index_build() -> dict:
    seconds = []
    for _ in range(INDEX_BUILDS):
        with tempfile.TemporaryDirectory() as scratch:
            info = index.build(config.ARTICLES_PATH, Path(scratch))
            seconds.append(round(info.build_seconds, 5))
    return {"seconds": seconds, "article_count": info.article_count, "size_bytes": info.size_bytes}


# --- 2. engine, in-process -----------------------------------------------------------------


def measure_engine(idx: index.Index, queries: list[str], variant_ids: tuple[str, ...]) -> dict[str, list[float]]:
    for step in range(WARMUPS):
        for variant_id in variant_ids:
            retrieval.search(idx, queries[step % len(queries)], config.VARIANTS[variant_id], config.DEFAULT_LIMIT)
    samples: dict[str, list[float]] = {v: [] for v in variant_ids}
    for repetition in range(REPETITIONS):
        for query in queries:
            for variant_id in _interleaved(variant_ids, repetition):
                started = time.perf_counter_ns()
                retrieval.search(idx, query, config.VARIANTS[variant_id], config.DEFAULT_LIMIT)
                samples[variant_id].append(_ms_since(started))
    return samples


def measure_first_call(snapshot_id: str, query: str, variant_ids: tuple[str, ...]) -> dict[str, list[float]]:
    """First search on a brand-new connection. The file is in the OS page cache: this shows
    connection and schema-load cost, not a cold disk."""
    samples: dict[str, list[float]] = {v: [] for v in variant_ids}
    for step in range(FRESH_CONNECTIONS):
        for variant_id in _interleaved(variant_ids, step):
            idx = index.open_index(config.INDEX_DIR, snapshot_id)
            started = time.perf_counter_ns()
            retrieval.search(idx, query, config.VARIANTS[variant_id], config.DEFAULT_LIMIT)
            samples[variant_id].append(_ms_since(started))
            idx.conn.close()
    return samples


# --- 3-5. server process -------------------------------------------------------------------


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
        for repetition in range(REPETITIONS):
            for query in queries:
                for variant_id in _interleaved(variant_ids, repetition):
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
    return {
        "variant": variant_id,
        "clients": clients,
        "requests": requests,
        "errors": sum(errors),
        "duration_s": round(time.perf_counter() - started, 4),
        "latencies_ms": [value for per in latencies for value in per],
    }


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
        control, candidate = variant_ids
        for clients in LOAD_LEVELS:
            for variant_id in (control, candidate, candidate, control):  # ABBA: order effects cancel
                cpu_before = _cpu_seconds(monitored) if monitored else None
                run = load_run(base_url, queries, variant_id, clients, LOAD_REQUESTS // 2)
                run["cpu_s"] = round(_cpu_seconds(monitored) - cpu_before, 4) if monitored else None
                runs.append(run)

        if sampler:
            sampler.stop.set()
            sampler.join()
        return {
            "api_ms": api_ms,
            "api_server_retrieval_ms": api_server_ms,
            "load": runs,
            "rss_idle_bytes": rss_idle,
            "rss_peak_bytes": sampler.peak if sampler else None,
        }


# --- summary -------------------------------------------------------------------------------


def _latency(samples: list[float]) -> dict:
    return {"n": len(samples), "p50_ms": percentile(samples, 50), "p95_ms": percentile(samples, 95)}


def summarize(raw: dict) -> dict:
    """perf.json: every number here is derived from perf-raw.json and nothing else."""
    variants = {}
    for variant_id in raw["protocol"]["variants"]:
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
            "engine": _latency(raw["engine_ms"][variant_id]),
            "first_call": {"n": len(raw["first_call_ms"][variant_id]), "median_ms": statistics.median(raw["first_call_ms"][variant_id])},
            "api": {**api, "server_retrieval_p50_ms": server_p50, "overhead_p50_ms": round(api["p50_ms"] - server_p50, 4)},
            "load": load,
        }
    build_ms = [1000 * seconds for seconds in raw["index_build"]["seconds"]]
    megabytes = lambda value: None if value is None else round(value / 1e6, 1)
    return {
        **{key: raw[key] for key in ("run_at", "snapshot_id", "article_count", "environment", "protocol", "unavailable")},
        "index_build": {
            "runs": len(build_ms),
            "median_ms": round(statistics.median(build_ms), 2),
            "min_ms": round(min(build_ms), 2),
            "max_ms": round(max(build_ms), 2),
            "article_count": raw["index_build"]["article_count"],
            "size_bytes": raw["index_build"]["size_bytes"],
        },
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
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "fastapi": fastapi.__version__,
        "uvicorn": uvicorn.__version__,
        "httpx": httpx.__version__,
        "platform": platform.platform(),
        "cpu": cpu,
        "cores": os.cpu_count(),
        "memory_gb": round(psutil.virtual_memory().total / 2**30) if psutil else None,
    }


def run() -> dict:
    variant_ids = config.EXPERIMENT
    queries = [query["query"] for query in evaluation.load_queries(config.QUERIES_PATH)]
    snapshot_id = index.ensure(config.ARTICLES_PATH, config.INDEX_DIR)
    idx = index.open_index(config.INDEX_DIR, snapshot_id)

    raw = {
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "snapshot_id": snapshot_id,
        "article_count": idx.article_count,
        "environment": _environment(),
        "protocol": {
            "variants": list(variant_ids),
            "weights": {v: [config.VARIANTS[v].title_weight, config.VARIANTS[v].summary_weight] for v in variant_ids},
            "queries": len(queries),
            "warmups": WARMUPS,
            "repetitions": REPETITIONS,
            "fresh_connections": FRESH_CONNECTIONS,
            "index_builds": INDEX_BUILDS,
            "load_levels": list(LOAD_LEVELS),
            "load_requests": LOAD_REQUESTS,
            "limit": config.DEFAULT_LIMIT,
            "server": "uvicorn, 1 process, sync endpoint in the default thread pool, structured log on",
            "load_generator": "Python threads with httpx keep-alive clients, same machine",
        },
        "unavailable": {} if psutil else {name: "psutil is not installed (uv sync installs it with the dev group)" for name in ("server_rss", "server_cpu")},
        "index_build": measure_index_build(),
        "engine_ms": measure_engine(idx, queries, variant_ids),
        "first_call_ms": measure_first_call(snapshot_id, queries[0], variant_ids),
        **measure_server(queries, variant_ids),
    }
    summary = summarize(raw)
    snapshot.write_atomic(config.PERF_RAW_PATH, (json.dumps(raw, separators=(",", ":")) + "\n").encode("utf-8"))
    snapshot.write_atomic(config.PERF_PATH, (json.dumps(summary, indent=1) + "\n").encode("utf-8"))
    return summary
