"""Export a PyTorch image classifier to ONNX. WIP."""
from __future__ import annotations

from pathlib import Path

import torch
import torchvision.models as tvm
from torch import nn


def load_model(name: str = "resnet50", weights: str | None = "DEFAULT") -> nn.Module:
    if name != "resnet50":
        raise ValueError(f"unsupported: {name}")
    w = tvm.ResNet50_Weights.DEFAULT if weights == "DEFAULT" else None
    m = tvm.resnet50(weights=w)
    m.eval()
    return m


def export(model, out_path, image_size=224, opset=17):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, image_size, image_size)
    torch.onnx.export(model, dummy, str(out_path),
                      input_names=["input"], output_names=["output"],
                      opset_version=opset, do_constant_folding=True)
    return out_path
