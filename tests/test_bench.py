"""Tests for the offline bench harness and latency aggregation."""
from __future__ import annotations

import numpy as np
import pytest

from benchmarks.aggregate import latency_percentiles
from benchmarks.mock_bench import run_bench
from benchmarks.mock_triton import MockTritonGateway


def test_latency_percentiles_monotone_and_values():
    samples = list(np.linspace(1.0, 100.0, 100))
    stats = latency_percentiles(samples, wall_seconds=1.0)
    assert stats.count == 100
    assert stats.rps == pytest.approx(100.0)
    assert stats.min_ms <= stats.p50_ms <= stats.p90_ms <= stats.p95_ms <= stats.p99_ms <= stats.max_ms
    # p50 of 1..100 (linear interp) is 50.5
    assert stats.p50_ms == pytest.approx(50.5, abs=0.5)


def test_latency_percentiles_empty_raises():
    with pytest.raises(ValueError):
        latency_percentiles([])


def test_mock_triton_shapes_and_synthetic_latency():
    gw = MockTritonGateway(seed=0)
    assert gw.is_live() and gw.is_ready()
    out = gw.infer("sklearn_clf_ensemble", {"input": np.zeros((5, 30), np.float32)},
                   output_names=["probabilities"])
    assert out["probabilities"].shape == (5, 2)
    img = gw.infer("resnet50_ensemble", {"input": np.zeros((2, 3, 8, 8), np.float32)},
                   output_names=["topk"])
    assert img["topk"].shape == (2, 5)


def test_run_bench_produces_monotone_percentiles():
    samples, stats = run_bench(n_requests=60, batch=4, seed=0)
    assert stats.count == 60
    assert stats.failures == 0
    assert len(samples) == 60
    assert stats.p50_ms <= stats.p95_ms <= stats.p99_ms <= stats.max_ms
