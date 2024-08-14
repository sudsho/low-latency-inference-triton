"""Triton Python backend: logits -> top-5 indices."""
import numpy as np
import triton_python_backend_utils as pb_utils  # provided in container


class TritonPythonModel:
    def initialize(self, args):
        self.k = 5

    def execute(self, requests):
        responses = []
        for request in requests:
            logits = pb_utils.get_input_tensor_by_name(request, "logits").as_numpy()
            topk = np.argsort(-logits, axis=-1)[:, : self.k].astype(np.int32)
            out_t = pb_utils.Tensor("topk", topk)
            responses.append(pb_utils.InferenceResponse(output_tensors=[out_t]))
        return responses
