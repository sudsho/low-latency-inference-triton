"""Offline bench harness: drives the real FastAPI gateway against a mock Triton.

This is the CPU-runnable stand-in for `make bench` (Locust against a live GPU
deployment). It wires the mock Triton stub into the gateway, fires a batch of
requests through Starlette's in-process TestClient, records real end-to-end
latencies, and aggregates them into p50/p95/p99. No server, no GPU, no network.
"""
from __future__ import annotations

import argparse
import time

from .aggregate import LatencyStats, format_table, latency_percentiles
from .mock_triton import MockTritonGateway


def _build_client(seed: int = 0):
    """FastAPI TestClient with the gateway's Triton dependency replaced by the mock."""
    from fastapi.testclient import TestClient

    from src.api import main as gw_main

    mock = MockTritonGateway(seed=seed)
    gw_main.app.dependency_overrides[gw_main.get_gateway] = lambda: mock
    return TestClient(gw_main.app), gw_main


def _tabular_payload(batch: int = 8, n_features: int = 30):
    return {"features": [[0.0] * n_features for _ in range(batch)]}


def run_bench(n_requests: int = 300, batch: int = 8, seed: int = 0) -> tuple[list[float], LatencyStats]:
    """Fire ``n_requests`` tabular requests, return (latencies_ms, aggregated stats)."""
    client, gw_main = _build_client(seed=seed)
    try:
        payload = _tabular_payload(batch=batch)
        # warmup (not measured)
        client.post("/predict/tabular", json=payload)
        samples: list[float] = []
        failures = 0
        wall0 = time.perf_counter()
        for _ in range(n_requests):
            t0 = time.perf_counter()
            r = client.post("/predict/tabular", json=payload)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if r.status_code != 200:
                failures += 1
                continue
            samples.append(dt_ms)
        wall = time.perf_counter() - wall0
    finally:
        gw_main.app.dependency_overrides.clear()
    stats = latency_percentiles(samples, wall_seconds=wall, failures=failures)
    return samples, stats


def main() -> int:
    p = argparse.ArgumentParser(description="offline mock-Triton latency bench")
    p.add_argument("--requests", type=int, default=300)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    _, stats = run_bench(n_requests=args.requests, batch=args.batch, seed=args.seed)
    print(format_table({"/predict/tabular (mock)": stats}))
    print()
    print("NOTE: end-to-end latency over an in-process mock Triton (canned "
          "responses + synthetic service time). Real sub-10ms p99 requires "
          "Triton + TensorRT on a GPU.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
