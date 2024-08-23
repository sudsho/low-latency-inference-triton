"""Smoke tests for the trt build module that don't require a GPU."""
from __future__ import annotations

import importlib

import pytest


def test_module_imports():
    mod = importlib.import_module("src.export.onnx_to_trt")
    # tensorrt is not available off-GPU; trt is None and helpers raise clearly
    assert hasattr(mod, "build_engine")
    if mod.trt is None:
        with pytest.raises(RuntimeError):
            mod.build_engine.__wrapped__ if hasattr(mod.build_engine, "__wrapped__") else None
