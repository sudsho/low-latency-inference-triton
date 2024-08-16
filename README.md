# low-latency-inference-triton

Sub-10ms model serving with TensorRT and Triton, multi-model autoscaling on Kubernetes.

## Quickstart

```bash
make install
make export-sklearn export-resnet
make build-engines
make triton-up
uvicorn src.api.main:app --host 0.0.0.0 --port 9000
```

## Layout

- `src/export/` ONNX + TensorRT export
- `src/api/` FastAPI gateway
- `triton/model_repository/` model store
- `k8s/`, `helm/triton-serve/` deployment
- `monitoring/` prometheus + grafana
- `benchmarks/` locust load test

(more detail coming once the bench numbers settle)
