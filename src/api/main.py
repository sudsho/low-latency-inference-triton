"""FastAPI gateway calling Triton. WIP."""
from __future__ import annotations

import logging
import os
import time

import numpy as np
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from .triton_client import TritonGateway, TritonError

logger = logging.getLogger(__name__)
app = FastAPI(title="triton-gateway", version="0.1.0")


def get_gateway() -> TritonGateway:
    return TritonGateway(url=os.getenv("TRITON_URL", "localhost:8001"))


class TabularRequest(BaseModel):
    features: list[list[float]] = Field(...)


class TabularResponse(BaseModel):
    proba: list[float]
    model: str
    latency_ms: float


@app.get("/healthz")
async def healthz(gw: TritonGateway = Depends(get_gateway)):
    if not gw.is_live():
        raise HTTPException(503, "triton not live")
    return {"status": "ok"}


@app.post("/predict/tabular", response_model=TabularResponse)
async def predict_tabular(req: TabularRequest, gw: TritonGateway = Depends(get_gateway)):
    model = "sklearn_clf_ensemble"
    t0 = time.perf_counter()
    try:
        x = np.array(req.features, dtype=np.float32)
        out = gw.infer(model, {"input": x}, output_names=["probabilities"])
        proba = out["probabilities"][:, 1].tolist()
        return TabularResponse(proba=proba, model=model,
                               latency_ms=(time.perf_counter() - t0) * 1000)
    except TritonError as e:
        raise HTTPException(502, str(e))
