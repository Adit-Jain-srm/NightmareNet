#!/usr/bin/env python3
"""Benchmark the local HTTP latency of the fixed and latest SVG badge routes.

The benchmark starts an isolated loopback API process, writes representative
run history into a temporary directory, validates each SVG response and its
cache header, and reports latency percentiles as JSON. It is opt-in and does
not run as part of pytest or CI.

Example::

    python scripts/benchmark_badge_latency.py --history-size 1000 --warmup 20 --requests 200
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXED_ROUTE = "/api/v1/badge/0.85.svg"
LATEST_ROUTE = "/api/v1/badge/latest.svg"
EXPECTED_CACHE_CONTROL = "public, max-age=300"
LATEST_FIXTURE_SCORE = 0.73


def write_history_fixtures(runs_dir: Path, history_size: int) -> dict[str, int]:
    """Write repeatable completed and in-progress run JSON fixtures.

    The newest fixture is in progress so the latest badge must select the
    newest completed run rather than simply the newest record.
    """
    if history_size < 2:
        raise ValueError(
            "history_size must be at least 2 to include both completed and active runs"
        )

    runs_dir.mkdir(parents=True, exist_ok=True)
    completed_count = min(history_size - 1, max(1, history_size * 4 // 5))
    active_count = history_size - completed_count
    now = time.time()

    for index in range(completed_count):
        run = {
            "run_id": f"benchmark-complete-{index:06d}",
            "status": "complete",
            "start_time": now - index,
            "last_heartbeat": now - index,
            "metrics": {"robustness_score": LATEST_FIXTURE_SCORE if index == 0 else 0.5},
        }
        (runs_dir / f"{run['run_id']}.json").write_text(json.dumps(run), encoding="utf-8")

    for index in range(active_count):
        run = {
            "run_id": f"benchmark-running-{index:06d}",
            "status": "running",
            "start_time": now + index + 1,
            "last_heartbeat": now + index + 1,
            "metrics": {},
        }
        (runs_dir / f"{run['run_id']}.json").write_text(json.dumps(run), encoding="utf-8")

    return {"total": history_size, "completed": completed_count, "in_progress": active_count}


def validate_badge_response(status: int, headers: Any, body: bytes) -> None:
    """Raise when a response does not satisfy the public badge contract."""
    content_type = headers.get("Content-Type", "")
    cache_control = headers.get("Cache-Control", "")
    if status != 200:
        raise RuntimeError(f"Badge request returned HTTP {status}")
    if "image/svg+xml" not in content_type:
        raise RuntimeError(f"Expected SVG content type, got {content_type!r}")
    if EXPECTED_CACHE_CONTROL not in cache_control:
        raise RuntimeError(f"Unexpected Cache-Control header: {cache_control!r}")
    try:
        root = ET.fromstring(body)
    except ET.ParseError as exc:
        raise RuntimeError("Badge response is not well-formed SVG") from exc
    if not root.tag.endswith("svg"):
        raise RuntimeError(f"Expected SVG document root, got {root.tag!r}")


def percentile_ms(samples_ns: Sequence[int], percentile: float) -> float:
    """Return an interpolated latency percentile in milliseconds."""
    if not samples_ns:
        raise ValueError("At least one latency sample is required")
    if not math.isfinite(percentile) or not 0.0 <= percentile <= 100.0:
        raise ValueError("percentile must be between 0 and 100")

    ordered = sorted(samples_ns)
    rank = (len(ordered) - 1) * percentile / 100.0
    lower_index = int(rank)
    upper_index = min(lower_index + 1, len(ordered) - 1)
    fraction = rank - lower_index
    value_ns = ordered[lower_index] + (ordered[upper_index] - ordered[lower_index]) * fraction
    return value_ns / 1_000_000


def _reserve_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _wait_for_server(
    process: subprocess.Popen[bytes], host: str, port: int, timeout: float
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Local API exited during startup with status {process.returncode}")
        try:
            connection = http.client.HTTPConnection(host, port, timeout=1.0)
            connection.request("GET", "/api/v1/health")
            response = connection.getresponse()
            response.read()
            connection.close()
            if response.status == 200:
                return
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(0.1)
    raise TimeoutError(f"Local API did not start within {timeout:g} seconds")


def _request_badge(connection: http.client.HTTPConnection, route: str, *, measure: bool) -> int:
    started = time.perf_counter_ns() if measure else 0
    connection.request("GET", route, headers={"Accept": "image/svg+xml"})
    response = connection.getresponse()
    body = response.read()
    elapsed = time.perf_counter_ns() - started if measure else 0
    validate_badge_response(response.status, response.headers, body)
    if route == LATEST_ROUTE and f"{LATEST_FIXTURE_SCORE:.2f}".encode() not in body:
        raise RuntimeError("Latest badge did not use the newest completed fixture")
    if route == FIXED_ROUTE and b"0.85" not in body:
        raise RuntimeError("Fixed-score badge did not render the requested score")
    return elapsed


def run_benchmark(
    *, history_size: int, warmup: int, requests: int, budget_ms: float, startup_timeout: float
) -> dict[str, Any]:
    """Run both badge routes over HTTP and return load and latency statistics."""
    if history_size < 2:
        raise ValueError("history_size must be at least 2")
    if warmup < 0 or requests < 1:
        raise ValueError("warmup must be non-negative and requests must be at least 1")
    if not math.isfinite(budget_ms) or budget_ms <= 0:
        raise ValueError("budget_ms must be greater than zero")
    if not math.isfinite(startup_timeout) or startup_timeout <= 0:
        raise ValueError("startup_timeout must be greater than zero")

    host = "127.0.0.1"
    port = _reserve_loopback_port()
    routes = {"fixed_score": FIXED_ROUTE, "latest_history": LATEST_ROUTE}
    samples: dict[str, list[int]] = {name: [] for name in routes}

    with tempfile.TemporaryDirectory(prefix="nightmarenet-badge-benchmark-") as temp_dir:
        runs_dir = Path(temp_dir) / "runs"
        history = write_history_fixtures(runs_dir, history_size)
        child_env = os.environ.copy()
        child_env["NIGHTMARENET_RUNS_DIR"] = str(runs_dir)
        existing_pythonpath = child_env.get("PYTHONPATH")
        child_env["PYTHONPATH"] = str(REPO_ROOT) + (
            os.pathsep + existing_pythonpath if existing_pythonpath else ""
        )
        command = [
            sys.executable,
            "-m",
            "uvicorn",
            "nightmarenet.api.app:app",
            "--host",
            host,
            "--port",
            str(port),
            "--log-level",
            "error",
            "--no-access-log",
        ]
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            env=child_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            _wait_for_server(process, host, port, startup_timeout)
            connection = http.client.HTTPConnection(host, port, timeout=max(5.0, startup_timeout))
            try:
                for _ in range(warmup):
                    for route in routes.values():
                        _request_badge(connection, route, measure=False)

                route_items = list(routes.items())
                for index in range(requests):
                    ordered_routes = route_items if index % 2 == 0 else list(reversed(route_items))
                    for name, route in ordered_routes:
                        samples[name].append(_request_badge(connection, route, measure=True))
            finally:
                connection.close()
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    route_results = {}
    for name, route in routes.items():
        route_samples = samples[name]
        p95 = percentile_ms(route_samples, 95)
        route_results[name] = {
            "path": route,
            "requests": len(route_samples),
            "latency_ms": {
                "p50": round(percentile_ms(route_samples, 50), 3),
                "p95": round(p95, 3),
                "p99": round(percentile_ms(route_samples, 99), 3),
            },
            "p95_within_budget": p95 <= budget_ms,
        }

    return {
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "server": {"host": host, "port": port, "transport": "HTTP/1.1 keep-alive over loopback"},
        "load": {
            "history": history,
            "warmup_requests_per_route": warmup,
            "measured_requests_per_route": requests,
            "latency_budget_ms": budget_ms,
            "percentile_method": "linear interpolation of sorted request latencies",
        },
        "routes": route_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history-size", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10, help="warm-up requests per route")
    parser.add_argument("--requests", type=int, default=100, help="measured requests per route")
    parser.add_argument("--budget-ms", type=float, default=10.0)
    parser.add_argument("--startup-timeout", type=float, default=30.0)
    args = parser.parse_args()

    try:
        result = run_benchmark(
            history_size=args.history_size,
            warmup=args.warmup,
            requests=args.requests,
            budget_ms=args.budget_ms,
            startup_timeout=args.startup_timeout,
        )
    except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
        parser.error(str(exc))

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
