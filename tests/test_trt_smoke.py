"""Smoke tests for the trt build module that don't require a GPU."""
from __future__ import annotations

import importlib


def test_module_imports():
    mod = importlib.import_module("src.export.onnx_to_trt")
    assert hasattr(mod, "build_engine")
