"""Convert a fitted sklearn classifier to ONNX.

Pipeline: fit on tabular data -> skl2onnx convert -> validate via onnxruntime.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=0)),
        ]
    )


def fit_demo(seed: int = 0):
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed)
    pipe = build_pipeline()
    pipe.fit(Xtr, ytr)
    acc = pipe.score(Xte, yte)
    logger.info("trained sklearn clf, holdout acc=%.4f", acc)
    return pipe, Xte


def to_onnx(pipe: Pipeline, n_features: int, out_path: Path) -> Path:
    # local import; skl2onnx is heavy
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    initial_types = [("input", FloatTensorType([None, n_features]))]
    onx = convert_sklearn(pipe, initial_types=initial_types, target_opset=17)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(onx.SerializeToString())
    return out_path


def validate_onnx(onnx_path: Path, X_sample: np.ndarray, pipe: Pipeline, atol: float = 1e-3) -> bool:
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_pred = sess.run(None, {"input": X_sample.astype(np.float32)})
    skl_pred = pipe.predict_proba(X_sample)[:, 1]
    onnx_proba = onnx_pred[1]
    if isinstance(onnx_proba, list):
        onnx_proba = np.array([row[1] for row in onnx_proba])
    diff = float(np.max(np.abs(skl_pred - onnx_proba)))
    logger.info("onnx vs sklearn max abs diff: %.6f", diff)
    return diff < atol


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("artifacts/sklearn_clf.onnx"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    pipe, Xte = fit_demo(seed=args.seed)
    out = to_onnx(pipe, n_features=Xte.shape[1], out_path=args.out)
    ok = validate_onnx(out, Xte[:32], pipe)
    if not ok:
        logger.error("onnx outputs differ from sklearn beyond tolerance")
        return 1
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
