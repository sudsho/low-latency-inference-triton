"""Export a PyTorch image classifier to ONNX (resnet50 default)."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
import torchvision.models as tvm
from torch import nn

logger = logging.getLogger(__name__)


def load_model(name: str = "resnet50", weights: str | None = "DEFAULT") -> nn.Module:
    if name != "resnet50":
        raise ValueError(f"unsupported: {name}")
    w = tvm.ResNet50_Weights.DEFAULT if weights == "DEFAULT" else None
    m = tvm.resnet50(weights=w)
    m.eval()
    return m


def export(model: nn.Module, out_path: Path, image_size: int = 224, opset: int = 17, dynamic: bool = True) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, image_size, image_size, requires_grad=False)
    dynamic_axes = (
        {"input": {0: "batch"}, "output": {0: "batch"}} if dynamic else None
    )
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["input"],
        output_names=["output"],
        opset_version=opset,
        do_constant_folding=True,
        dynamic_axes=dynamic_axes,
    )
    return out_path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="resnet50")
    p.add_argument("--out", type=Path, default=Path("artifacts/resnet50.onnx"))
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--no-dynamic", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    m = load_model(args.name)
    out = export(m, args.out, image_size=args.image_size, opset=args.opset, dynamic=not args.no_dynamic)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
