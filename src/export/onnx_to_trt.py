"""Compile ONNX to TensorRT engine with optional INT8 calibration.

Run inside the Triton container or any image with TensorRT 9 installed.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

try:  # tensorrt is only available in the GPU container
    import tensorrt as trt  # type: ignore
except Exception:  # pragma: no cover - import-time only
    trt = None  # type: ignore


class Int8EntropyCalibrator:
    """Minimal calibrator that streams numpy batches from disk."""

    def __init__(self, calib_dir: Path, batch_size: int, input_name: str, cache_path: Path):
        if trt is None:
            raise RuntimeError("tensorrt is not importable in this environment")
        # subclass at runtime to avoid ImportError when trt is None
        self._impl = _make_calibrator(calib_dir, batch_size, input_name, cache_path)

    def __getattr__(self, item):
        return getattr(self._impl, item)


def _make_calibrator(calib_dir, batch_size, input_name, cache_path):
    import numpy as np

    class _C(trt.IInt8EntropyCalibrator2):  # type: ignore
        def __init__(self):
            super().__init__()
            self.files = sorted(Path(calib_dir).glob("*.npy"))
            self.batch_size = batch_size
            self.input_name = input_name
            self.cache_path = Path(cache_path)
            self.idx = 0
            self.device_input = None

        def get_batch_size(self):
            return self.batch_size

        def get_batch(self, names):
            import pycuda.driver as cuda  # type: ignore
            if self.idx >= len(self.files):
                return None
            arr = np.load(self.files[self.idx]).astype(np.float32)
            self.idx += 1
            if self.device_input is None:
                self.device_input = cuda.mem_alloc(arr.nbytes)
            cuda.memcpy_htod(self.device_input, arr.tobytes())
            return [int(self.device_input)]

        def read_calibration_cache(self):
            if self.cache_path.exists():
                return self.cache_path.read_bytes()
            return None

        def write_calibration_cache(self, cache):
            self.cache_path.write_bytes(cache)

    return _C()


def build_engine(onnx_path: Path, engine_path: Path, *, fp16: bool, int8: bool,
                 workspace_mb: int, max_batch: int, calib_dir: Path | None = None) -> Path:
    if trt is None:
        raise RuntimeError("tensorrt not installed; build inside Triton container")
    logger_t = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger_t)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger_t)
    with open(onnx_path, "rb") as fh:
        if not parser.parse(fh.read()):
            for i in range(parser.num_errors):
                logger.error(parser.get_error(i))
            raise RuntimeError("onnx parse failed")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * (1 << 20))
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    if int8 and builder.platform_has_fast_int8:
        config.set_flag(trt.BuilderFlag.INT8)
        if calib_dir is None:
            raise ValueError("int8 build needs --calib-dir")
        cal = Int8EntropyCalibrator(calib_dir, batch_size=8, input_name="input",
                                    cache_path=engine_path.with_suffix(".cache"))
        config.int8_calibrator = cal._impl
    profile = builder.create_optimization_profile()
    inp = network.get_input(0)
    name = inp.name
    shape = list(inp.shape)
    # treat dim 0 as dynamic batch
    min_shape = tuple([1] + shape[1:])
    opt_shape = tuple([max(1, max_batch // 2)] + shape[1:])
    max_shape = tuple([max_batch] + shape[1:])
    profile.set_shape(name, min_shape, opt_shape, max_shape)
    config.add_optimization_profile(profile)
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("engine build returned None")
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(engine))
    return engine_path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fp16", dest="fp16", action="store_true", default=True)
    p.add_argument("--no-fp16", dest="fp16", action="store_false")
    p.add_argument("--int8", action="store_true")
    p.add_argument("--workspace-mb", type=int, default=2048)
    p.add_argument("--max-batch", type=int, default=32)
    p.add_argument("--calib-dir", type=Path)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = build_engine(
        args.onnx, args.out, fp16=args.fp16, int8=args.int8,
        workspace_mb=args.workspace_mb, max_batch=args.max_batch, calib_dir=args.calib_dir,
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
