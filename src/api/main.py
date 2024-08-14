"""FastAPI gateway calling Triton."""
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


class ImageRequest(BaseModel):
    pixels: list[list[list[list[float]]]] = Field(..., description="NCHW float tensor")


class ImageResponse(BaseModel):
    top1: list[int]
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
        if x.ndim != 2:
            raise HTTPException(400, "features must be 2D")
        out = gw.infer(model, {"input": x}, output_names=["probabilities"])
        proba = out["probabilities"][:, 1].tolist()
        return TabularResponse(proba=proba, model=model,
                               latency_ms=(time.perf_counter() - t0) * 1000)
    except TritonError as e:
        raise HTTPException(502, str(e))


@app.post("/predict/image", response_model=ImageResponse)
async def predict_image(req: ImageRequest, gw: TritonGateway = Depends(get_gateway)):
    model = "resnet50_ensemble"
    t0 = time.perf_counter()
    try:
        x = np.array(req.pixels, dtype=np.float32)
        if x.ndim != 4 or x.shape[1] != 3:
            raise HTTPException(400, "pixels must be NCHW with C=3")
        out = gw.infer(model, {"input": x}, output_names=["topk"])
        top1 = out["topk"][:, 0].astype(int).tolist()
        return ImageResponse(top1=top1, latency_ms=(time.perf_counter() - t0) * 1000)
    except TritonError as e:
        raise HTTPException(502, str(e))
