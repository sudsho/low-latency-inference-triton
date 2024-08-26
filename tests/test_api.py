"""Gateway tests with a mocked Triton client."""
from __future__ import annotations

import os
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pytest
from fastapi.testclient import TestClient


class _FakeGateway:
    def __init__(self, *a, **kw):
        pass

    def is_live(self):
        return True

    def is_ready(self):
        return True

    def infer(self, model, inputs, output_names, model_version=""):
        x = next(iter(inputs.values()))
        if "tabular" in model or "sklearn" in model:
            n = x.shape[0]
            return {"probabilities": np.tile([0.3, 0.7], (n, 1)).astype(np.float32)}
        if "image" in model or "resnet" in model:
            n = x.shape[0]
            return {"topk": np.tile([0, 1, 2, 3, 4], (n, 1)).astype(np.int32)}
        raise KeyError(model)


@pytest.fixture
def client(monkeypatch):
    from src.api import main as gw_main

    monkeypatch.setattr(gw_main, "TritonGateway", _FakeGateway)
    monkeypatch.setattr(gw_main, "get_gateway", lambda: _FakeGateway())
    return TestClient(gw_main.app)


def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200


def test_predict_tabular(client):
    payload = {"features": [[0.0] * 30 for _ in range(4)]}
    r = client.post("/predict/tabular", json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["proba"]) == 4
    assert body["model"]
    assert body["latency_ms"] >= 0


def test_predict_tabular_validation_error(client):
    payload = {"features": [0.0] * 30}  # wrong shape
    r = client.post("/predict/tabular", json=payload)
    assert r.status_code in (400, 422)
