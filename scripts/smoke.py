"""Offline smoke test for low-latency-inference-triton.

Triton + TensorRT + a GPU cannot run in this environment, so this exercises the
CPU-runnable slices of the stack end to end, with no keys, downloads, GPU, or
cloud:

  1. EXPORT  : build a tiny model, export to ONNX through the repo's export code,
               run ONNX Runtime on CPU, and assert outputs match the source model.
  2. BENCH   : drive the real FastAPI gateway against an in-process MOCK Triton
               (canned responses + synthetic latency) and aggregate p50/p95/p99.
  3. MANIFEST: parse every k8s / helm / grafana / prometheus manifest.
  4. GUARDS  : confirm tritonclient / tensorrt are import-guarded, not required.

Run:  python scripts/smoke.py   (or: make smoke)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _hr(title: str) -> None:
    print(f"\n=== {title} ===")


def check_export_parity(tmp_dir: Path) -> None:
    """Tiny torch model -> ONNX (via repo export code) -> ORT CPU, assert parity."""
    import torch
    from torch import nn

    from src.export.pytorch_to_onnx import export

    class TinyNet(nn.Module):
        """Small conv+fc net; stands in for resnet50 so export stays fast/offline."""

        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
            )
            self.head = nn.Linear(8, 5)

        def forward(self, x):
            z = self.features(x).flatten(1)
            return self.head(z)

    torch.manual_seed(0)
    model = TinyNet().eval()

    image_size = 8
    onnx_path = tmp_dir / "tiny.onnx"
    export(model, onnx_path, image_size=image_size, opset=17, dynamic=True)
    assert onnx_path.exists() and onnx_path.stat().st_size > 0, "onnx not written"
    print(f"exported ONNX via src.export.pytorch_to_onnx.export -> {onnx_path.name} "
          f"({onnx_path.stat().st_size} bytes)")

    # onnx structural check
    import onnx

    onnx.checker.check_model(onnx.load(str(onnx_path)))
    print("onnx.checker.check_model: ok")

    # reference vs ONNX Runtime CPU
    import onnxruntime as ort

    rng = np.random.default_rng(1)
    x = rng.standard_normal((4, 3, image_size, image_size)).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"input": x})[0]

    max_abs = float(np.max(np.abs(ref - ort_out)))
    print(f"ONNX Runtime CPU vs torch: shape={ort_out.shape}, max_abs_diff={max_abs:.3e}")
    assert ort_out.shape == ref.shape, "ORT output shape mismatch"
    assert max_abs < 1e-4, f"ORT/torch parity beyond tolerance: {max_abs}"
    print("parity assertion passed (max_abs_diff < 1e-4)")


def check_sklearn_export(tmp_dir: Path) -> None:
    """Optional: exercise the sklearn -> ONNX path if skl2onnx is installed."""
    try:
        import skl2onnx  # noqa: F401
    except Exception:
        print("skl2onnx not installed -> SKIP sklearn ONNX export "
              "(torch export above already covers the export + parity path)")
        return
    from src.export.sklearn_to_onnx import fit_demo, to_onnx, validate_onnx

    pipe, Xte = fit_demo(seed=0)
    out = to_onnx(pipe, n_features=Xte.shape[1], out_path=tmp_dir / "sklearn_clf.onnx")
    ok = validate_onnx(out, Xte[:32], pipe)
    assert ok, "sklearn/onnx parity failed"
    print(f"sklearn -> ONNX export + ORT parity: ok ({out.name})")


def check_mock_bench() -> None:
    """Bench harness + latency-percentile aggregation vs a mock Triton endpoint."""
    from benchmarks.mock_bench import run_bench

    t0 = time.perf_counter()
    samples, stats = run_bench(n_requests=300, batch=8, seed=0)
    wall = time.perf_counter() - t0

    from benchmarks.aggregate import format_table

    print(format_table({"/predict/tabular (mock)": stats}))
    assert stats.count == 300, f"expected 300 samples, got {stats.count}"
    assert stats.failures == 0, f"{stats.failures} request failures"
    # percentiles must be monotone non-decreasing
    assert stats.p50_ms <= stats.p95_ms <= stats.p99_ms <= stats.max_ms, "percentiles not monotone"
    assert stats.min_ms <= stats.p50_ms, "min above p50"
    print(f"aggregated {stats.count} requests in {wall:.2f}s "
          f"(p50={stats.p50_ms:.3f}ms p95={stats.p95_ms:.3f}ms p99={stats.p99_ms:.3f}ms)")


def check_manifests() -> None:
    from scripts.validate_manifests import validate

    results = validate()
    print(f"parsed {len(results)} manifest files (k8s / helm / grafana / prometheus / pbtxt)")


def check_import_guards() -> None:
    """tritonclient / tensorrt must be optional, not required, to import the stack."""
    import importlib

    # gateway imports without tritonclient present
    tc = importlib.import_module("src.api.triton_client")
    gw = tc.TritonGateway(url="localhost:8001")
    assert gw.is_live() is False, "mockless gateway should report not-live offline"
    print("src.api.triton_client imports + degrades gracefully without tritonclient")

    trt_mod = importlib.import_module("src.export.onnx_to_trt")
    assert hasattr(trt_mod, "build_engine"), "onnx_to_trt missing build_engine"
    print("src.export.onnx_to_trt imports without tensorrt (build guarded)")


def main() -> int:
    tmp_dir = ROOT / "artifacts" / "_smoke"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    _hr("1/5 model export + ONNX Runtime CPU parity")
    check_export_parity(tmp_dir)
    check_sklearn_export(tmp_dir)

    _hr("2/5 bench harness + latency percentiles (mock Triton)")
    check_mock_bench()

    _hr("3/5 k8s / helm / grafana manifest parse")
    check_manifests()

    _hr("4/5 tritonclient / tensorrt import guards")
    check_import_guards()

    _hr("5/5 result")
    print("SMOKE OK: export + ORT parity, mock bench percentiles, manifests, "
          "and import guards all passed.")
    print("Not covered offline (needs Triton + TensorRT + GPU): real engine build, "
          "live serving, sub-10ms p99 measurement.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
