"""In-process mock of the Triton gateway for offline benchmarking.

Returns canned responses shaped like the real Triton outputs and injects a
synthetic per-request service latency drawn from a lognormal distribution, so
the bench harness has a realistic percentile spread to aggregate. No GPU, no
network, no tritonclient import.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class MockTritonGateway:
    """Drop-in stand-in for src.api.triton_client.TritonGateway.

    Signature-compatible with the real gateway (url/timeout/retries accepted and
    ignored). ``infer`` sleeps for a synthetic service time so end-to-end latency
    measured by the caller reflects a plausible serving distribution.
    """

    url: str = "mock"
    timeout_s: float = 1.0
    retries: int = 1
    base_ms: float = 0.8
    sigma: float = 0.35
    seed: int = 0
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self):
        self._rng = np.random.default_rng(self.seed)

    def is_live(self) -> bool:
        return True

    def is_ready(self) -> bool:
        return True

    def _synthetic_service_ms(self) -> float:
        # lognormal tail on top of a fixed floor -> realistic p99 > p50 spread
        return float(self.base_ms * self._rng.lognormal(mean=0.0, sigma=self.sigma))

    def infer(self, model: str, inputs: dict, output_names, model_version: str = ""):
        x = next(iter(inputs.values()))
        n = int(np.asarray(x).shape[0])
        time.sleep(self._synthetic_service_ms() / 1000.0)
        if "sklearn" in model or "tabular" in model:
            return {"probabilities": np.tile([0.28, 0.72], (n, 1)).astype(np.float32)}
        if "resnet" in model or "image" in model:
            return {"topk": np.tile([7, 3, 1, 0, 2], (n, 1)).astype(np.int32)}
        raise KeyError(model)
