"""FastAPI gateway in front of Triton.

Validates request shape, batches optional, calls Triton over HTTP/gRPC, and exposes
prometheus metrics. The gateway is stateless and horizontally scalable behind the
ingress; the heavy lifting is on Triton itself.
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from .triton_client import TritonGateway, TritonError

logger = logging.getLogger(__name__)

REQ_COUNTER = Counter("gateway_requests_total", "request count", ["model", "status"])
LAT_HIST = Histogram(
    "gateway_request_latency_seconds",
    "end to end latency seconds",
    ["model"],
    buckets=(0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.5, 1.0),
)


class TabularRequest(BaseModel):
    features: list[list[float]] = Field(..., description="batch of float feature rows")


class TabularResponse(BaseModel):
    proba: list[float]
    model: str
    latency_ms: float


class ImageRequest(BaseModel):
    pixels: list[list[list[list[float]]]] = Field(..., description="NCHW float tensor")


class ImageResponse(BaseModel):
    top1: list[int]
    latency_ms: float


def get_gateway() -> TritonGateway:
    url = os.getenv("TRITON_URL", "localhost:8001")
    return TritonGateway(url=url)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
    logger.info("gateway starting; triton=%s", os.getenv("TRITON_URL", "localhost:8001"))
    yield
    logger.info("gateway shutting down")


app = FastAPI(title="triton-gateway", version="0.1.0", lifespan=lifespan)


@app.get("/healthz")
async def healthz(gw: TritonGateway = Depends(get_gateway)):
    if not gw.is_live():
        raise HTTPException(503, "triton not live")
    return {"status": "ok"}


@app.get("/readyz")
async def readyz(gw: TritonGateway = Depends(get_gateway)):
    if not gw.is_ready():
        raise HTTPException(503, "triton not ready")
    return {"status": "ready"}


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict/tabular", response_model=TabularResponse)
async def predict_tabular(req: TabularRequest, gw: TritonGateway = Depends(get_gateway)):
    model = "sklearn_clf_ensemble"
    t0 = time.perf_counter()
    try:
        x = np.array(req.features, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] == 0:
            raise HTTPException(400, "features must be 2D non-empty")
        out = gw.infer(model, {"input": x}, output_names=["probabilities"])
        proba = out["probabilities"][:, 1].tolist()
        REQ_COUNTER.labels(model=model, status="ok").inc()
        return TabularResponse(proba=proba, model=model,
                               latency_ms=(time.perf_counter() - t0) * 1000)
    except TritonError as e:
        REQ_COUNTER.labels(model=model, status="err").inc()
        raise HTTPException(502, str(e))
    finally:
        LAT_HIST.labels(model=model).observe(time.perf_counter() - t0)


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
        REQ_COUNTER.labels(model=model, status="ok").inc()
        return ImageResponse(top1=top1, latency_ms=(time.perf_counter() - t0) * 1000)
    except TritonError as e:
        REQ_COUNTER.labels(model=model, status="err").inc()
        raise HTTPException(502, str(e))
    finally:
        LAT_HIST.labels(model=model).observe(time.perf_counter() - t0)
