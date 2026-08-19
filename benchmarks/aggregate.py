"""Latency-percentile aggregation for the bench harness.

Pure functions over a list of per-request latency samples in milliseconds. Used
by the offline mock bench and by report_gen; kept dependency-light so it can run
without a live Triton deployment.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


@dataclass
class LatencyStats:
    count: int
    rps: float
    mean_ms: float
    min_ms: float
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    failures: int

    def as_dict(self) -> dict:
        return asdict(self)


def latency_percentiles(samples_ms, *, wall_seconds: float | None = None,
                        failures: int = 0) -> LatencyStats:
    """Aggregate a list of latency samples (ms) into percentile stats.

    Uses linear interpolation between closest ranks (numpy default). Percentiles
    are monotone non-decreasing by construction, which the smoke asserts.
    """
    arr = np.asarray(list(samples_ms), dtype=np.float64)
    if arr.size == 0:
        raise ValueError("no latency samples to aggregate")
    p50, p90, p95, p99 = (float(np.percentile(arr, q)) for q in (50, 90, 95, 99))
    rps = (arr.size / wall_seconds) if wall_seconds and wall_seconds > 0 else 0.0
    return LatencyStats(
        count=int(arr.size),
        rps=float(rps),
        mean_ms=float(arr.mean()),
        min_ms=float(arr.min()),
        p50_ms=p50,
        p90_ms=p90,
        p95_ms=p95,
        p99_ms=p99,
        max_ms=float(arr.max()),
        failures=int(failures),
    )


def format_table(rows: dict[str, LatencyStats]) -> str:
    """Render one or more named stat blocks as a markdown latency table."""
    lines = ["| endpoint | n | rps | mean ms | p50 ms | p95 ms | p99 ms | max ms | fail |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, s in rows.items():
        lines.append(
            "| {name} | {n} | {rps:.1f} | {mean:.3f} | {p50:.3f} | {p95:.3f} "
            "| {p99:.3f} | {mx:.3f} | {fail} |".format(
                name=name, n=s.count, rps=s.rps, mean=s.mean_ms, p50=s.p50_ms,
                p95=s.p95_ms, p99=s.p99_ms, mx=s.max_ms, fail=s.failures,
            )
        )
    return "\n".join(lines)
