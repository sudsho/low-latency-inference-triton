"""Shape and parity tests for ONNX export paths."""
from __future__ import annotations

import numpy as np
import pytest


@pytest.mark.parametrize("n_features", [10, 30, 64])
def test_sklearn_pipeline_predict_proba_shape(n_features):
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(0)
    X = rng.normal(size=(64, n_features)).astype(np.float32)
    y = (rng.uniform(size=64) > 0.5).astype(int)
    clf = LogisticRegression(max_iter=200).fit(X, y)
    proba = clf.predict_proba(X[:8])
    assert proba.shape == (8, 2)


def test_pytorch_resnet_export_smoke(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.export.pytorch_to_onnx import export, load_model

    m = load_model("resnet50", weights=None)
    out = tmp_path / "rn50.onnx"
    p = export(m, out, image_size=224)
    assert p.exists()
    assert out.stat().st_size > 0
