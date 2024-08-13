"""Triton Python backend: image bytes -> normalised NCHW tensor."""
import io

import numpy as np
import triton_python_backend_utils as pb_utils  # provided in container
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class TritonPythonModel:
    def initialize(self, args):
        self.image_size = 224

    def execute(self, requests):
        responses = []
        for request in requests:
            raw = pb_utils.get_input_tensor_by_name(request, "raw_bytes").as_numpy()
            outs = []
            for row in raw:
                arr = np.frombuffer(row.tobytes(), dtype=np.uint8)
                img = Image.open(io.BytesIO(arr)).convert("RGB").resize(
                    (self.image_size, self.image_size)
                )
                x = np.asarray(img, dtype=np.float32) / 255.0
                x = (x - MEAN) / STD
                x = np.transpose(x, (2, 0, 1))
                outs.append(x)
            tensor = np.stack(outs, axis=0).astype(np.float32)
            out_t = pb_utils.Tensor("input", tensor)
            responses.append(pb_utils.InferenceResponse(output_tensors=[out_t]))
        return responses
