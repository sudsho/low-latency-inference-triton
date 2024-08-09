"""Convert a fitted sklearn classifier to ONNX."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=0)),
    ])


def fit_demo(seed: int = 0):
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed)
    pipe = build_pipeline()
    pipe.fit(Xtr, ytr)
    acc = pipe.score(Xte, yte)
    logger.info("trained sklearn clf, holdout acc=%.4f", acc)
    return pipe, Xte


def to_onnx(pipe: Pipeline, n_features: int, out_path: Path) -> Path:
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    initial_types = [("input", FloatTensorType([None, n_features]))]
    onx = convert_sklearn(pipe, initial_types=initial_types, target_opset=17)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(onx.SerializeToString())
    return out_path
