"""Pydantic schemas for the gateway."""
from __future__ import annotations

from pydantic import BaseModel, Field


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
