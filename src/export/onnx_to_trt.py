"""Compile ONNX to TensorRT engine. FP16 path complete."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

try:
    import tensorrt as trt  # type: ignore
except Exception:
    trt = None  # type: ignore


def build_engine(onnx_path: Path, engine_path: Path, *, fp16: bool, int8: bool,
                 workspace_mb: int, max_batch: int) -> Path:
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
    profile = builder.create_optimization_profile()
    inp = network.get_input(0)
    name = inp.name
    shape = list(inp.shape)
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
    p.add_argument("--fp16", action="store_true", default=True)
    p.add_argument("--int8", action="store_true")
    p.add_argument("--workspace-mb", type=int, default=2048)
    p.add_argument("--max-batch", type=int, default=32)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = build_engine(args.onnx, args.out, fp16=args.fp16, int8=args.int8,
                       workspace_mb=args.workspace_mb, max_batch=args.max_batch)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
