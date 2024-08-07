"""Compile ONNX to TensorRT engine. WIP."""
from __future__ import annotations

from pathlib import Path

try:
    import tensorrt as trt
except Exception:
    trt = None


def build_engine(onnx_path: Path, engine_path: Path, *, fp16=True, workspace_mb=2048, max_batch=32):
    if trt is None:
        raise RuntimeError("tensorrt not installed; run inside Triton container")
    raise NotImplementedError("filling in next")
