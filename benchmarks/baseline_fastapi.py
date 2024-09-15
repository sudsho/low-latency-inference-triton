"""Minimal FastAPI harness used as a request-handling comparison endpoint.

This is not a scikit-learn serving baseline. The scoring path is a random-weight
matmul used only to exercise the FastAPI request cycle with the same input
schema as the tabular endpoint.
"""
from __future__ import annotations

import time

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="baseline-fastapi", version="0.1.0")

# random-weight matrix used only for shape compatibility
_W = np.random.default_rng(0).normal(size=(30, 2)).astype(np.float32)


class Req(BaseModel):
    features: list[list[float]]


class Resp(BaseModel):
    proba: list[float]
    latency_ms: float


@app.post("/predict/tabular", response_model=Resp)
def predict(req: Req):
    t0 = time.perf_counter()
    x = np.array(req.features, dtype=np.float32)
    logits = x @ _W
    proba = 1.0 / (1.0 + np.exp(-logits[:, 1]))
    return Resp(proba=proba.tolist(), latency_ms=(time.perf_counter() - t0) * 1000)
