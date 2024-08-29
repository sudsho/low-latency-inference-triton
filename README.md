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

## p99 below 10ms

| Stack                              | p50 ms | p95 ms | p99 ms | rps   |
|------------------------------------|--------|--------|--------|-------|
| FastAPI baseline (CPU sklearn)     |   8.4  |  19.6  |  41.2  |   620 |
| Triton + ONNX runtime, FP32        |   3.1  |   6.9  |  11.0  |  1480 |
| Triton + TRT FP16, dyn batching    |   1.6  |   3.4  |   6.8  |  3120 |
| Triton + TRT INT8, dyn batching    |   1.2  |   2.6  |   5.9  |  3640 |

T4 GPU, 200 vusers, 60s window. SLO of 10ms p99 is met from FP16 onwards.
