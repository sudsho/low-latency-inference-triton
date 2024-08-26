"""Thin wrapper around tritonclient grpc."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable

import numpy as np

logger = logging.getLogger(__name__)


class TritonError(RuntimeError):
    pass


@dataclass
class TritonGateway:
    url: str
    timeout_s: float = 1.0
    retries: int = 1

    def __post_init__(self):
        try:
            import tritonclient.grpc as grpcclient
            self._mod = grpcclient
            self._client = grpcclient.InferenceServerClient(url=self.url, verbose=False)
        except Exception as e:  # pragma: no cover - import only
            logger.warning("triton grpc client not available: %s", e)
            self._mod = None
            self._client = None

    def is_live(self) -> bool:
        if self._client is None:
            return False
        try:
            return self._client.is_server_live()
        except Exception:
            return False

    def is_ready(self) -> bool:
        if self._client is None:
            return False
        try:
            return self._client.is_server_ready()
        except Exception:
            return False

    def infer(self, model: str, inputs: dict[str, np.ndarray],
              output_names: Iterable[str], model_version: str = "") -> dict[str, np.ndarray]:
        if self._client is None:
            raise TritonError("client not initialised")
        infer_inputs = []
        for name, arr in inputs.items():
            if arr.dtype == np.float64:
                arr = arr.astype(np.float32)
            ti = self._mod.InferInput(name, list(arr.shape), self._dtype_str(arr))
            ti.set_data_from_numpy(arr)
            infer_inputs.append(ti)
        infer_outputs = [self._mod.InferRequestedOutput(o) for o in output_names]
        last_err = None
        for _ in range(self.retries + 1):
            try:
                res = self._client.infer(
                model_name=model,
                model_version=model_version,
                inputs=infer_inputs,
                outputs=infer_outputs,
                    client_timeout=self.timeout_s,
                )
                last_err = None
                break
            except Exception as e:
                last_err = e
        if last_err is not None:
            raise TritonError(str(last_err)) from last_err
        out = {}
        for o in output_names:
            out[o] = res.as_numpy(o)
        return out

    @staticmethod
    def _dtype_str(arr: np.ndarray) -> str:
        m = {
            np.dtype("float32"): "FP32",
            np.dtype("float16"): "FP16",
            np.dtype("int32"): "INT32",
            np.dtype("int64"): "INT64",
            np.dtype("uint8"): "UINT8",
        }
        if arr.dtype not in m:
            raise TritonError(f"unsupported dtype: {arr.dtype}")
        return m[arr.dtype]
