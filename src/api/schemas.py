"""Pydantic schemas for the gateway."""
from __future__ import annotations

from pydantic import BaseModel, Field, conlist


class TabularRequest(BaseModel):
    features: conlist(list[float], min_length=1, max_length=128) = Field(
        ..., description="batch of float feature rows, max 128 per request"
    )


class TabularResponse(BaseModel):
    proba: list[float]
    model: str
    latency_ms: float


class ImageRequest(BaseModel):
    pixels: conlist(list[list[list[float]]], min_length=1, max_length=32) = Field(
        ..., description="NCHW float tensor batch, max 32"
    )


class ImageResponse(BaseModel):
    top1: list[int]
    latency_ms: float
