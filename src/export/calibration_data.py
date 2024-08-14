"""Generate calibration tensors for INT8 builds.

Writes float32 npy files of shape (calib_batch, *input_shape) into out_dir.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def gen_imagenet_like(n_batches: int, batch: int, image_size: int, out: Path, seed: int = 0):
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(n_batches):
        x = rng.normal(0, 1, size=(batch, 3, image_size, image_size)).astype(np.float32)
        np.save(out / f"calib_{i:04d}.npy", x)


def gen_tabular(n_batches: int, batch: int, n_features: int, out: Path, seed: int = 0):
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(n_batches):
        x = rng.normal(0, 1, size=(batch, n_features)).astype(np.float32)
        np.save(out / f"calib_{i:04d}.npy", x)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["image", "tabular"], default="image")
    p.add_argument("--n-batches", type=int, default=64)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--n-features", type=int, default=30)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.kind == "image":
        gen_imagenet_like(args.n_batches, args.batch, args.image_size, args.out, args.seed)
    else:
        gen_tabular(args.n_batches, args.batch, args.n_features, args.out, args.seed)
    print(f"wrote {args.n_batches} batches to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
