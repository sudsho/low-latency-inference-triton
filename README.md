# low-latency-inference-triton

Sub-10ms model serving with TensorRT and Triton, multi-model autoscaling on Kubernetes.

The repo packages an end-to-end inference stack: export sklearn and PyTorch models
to ONNX, compile to TensorRT engines, host on Triton Inference Server, autoscale on
Kubernetes with HPA driven by Triton's queue-depth metric, and prove latency under
load with a Locust harness against a FastAPI baseline.

## Why this exists

A typical "ship the model" path stops at FastAPI behind a load balancer. That
works until p99 starts climbing past 50ms, the GPU sits at 8% utilisation, and
you can't share a node between three models without a ten-minute redeploy.
This stack solves three things at once: (1) low single-request latency through
TensorRT FP16 engines, (2) high throughput via Triton's dynamic batching and
multi-instance groups, and (3) elastic capacity through Kubernetes HPA driven
by real serving signals (queue duration p99) rather than CPU.

## Targets

- p99 < 10 ms for the tabular sklearn classifier, batch size 1 to 8
- p99 < 25 ms for resnet50 image classification, batch size 1 to 8
- > 60% mean GPU util at 200 concurrent users
- horizontal scale from 2 to 8 Triton replicas in under 60 s
- zero-downtime rolling restart with PDB

GPU baseline: NVIDIA T4 (16 GB), 1 per pod. CPU baseline FastAPI for comparison.

## Architecture

```
client ---> nginx ingress ---> triton-gateway (FastAPI) ---> Triton (gRPC)
                                                             |
                                                             |-- sklearn_clf       (ORT + TRT FP16)
                                                             |-- resnet50          (TRT plan FP16)
                                                             |-- preprocess_image  (Python backend)
                                                             |-- postprocess_topk  (Python backend)
                                                             |-- resnet50_ensemble (preproc -> rn50 -> postproc)
                                                             |-- sklearn_clf_ensemble
                                                             `-- seq_reco          (sequence batching)
```

## Layout

```
.
├── src/export/                 sklearn -> ONNX, pytorch -> ONNX, ONNX -> TRT, calibration
├── src/api/                    FastAPI gateway, tritonclient wrapper
├── triton/model_repository/    versioned model store mounted into Triton
├── triton/configs/             standalone copies of config.pbtxt for review
├── k8s/                        raw manifests (sts, svc, hpa, pdb, ingress, configmap, pvc)
├── helm/triton-serve/          parameterised chart, same shape
├── monitoring/                 prometheus scrape, alert rules, grafana dashboard
├── benchmarks/                 locust load test, latency report generator,
│                               FastAPI baseline server for comparison
├── tests/                      export shape parity, gateway with mocked triton
├── deploy/                     Dockerfile for the gateway
└── ci/                         test.yml.example (move to .github/workflows when ready)
```

## Quickstart

Local Triton on a workstation with one GPU:

```bash
make install
make export-sklearn export-resnet
make calibration-data
make build-engines           # FP16, fast
# make build-engines-int8    # INT8 with calibrator, slower build
make triton-up
uvicorn src.api.main:app --host 0.0.0.0 --port 9000
make bench && make report
```

Kubernetes via Helm:

```bash
helm upgrade --install triton helm/triton-serve -n triton-serve --create-namespace
make port-forward
```

## Benchmark snapshot

Numbers from a single T4 node, 200 virtual users, ramp 50/s, 60 s window:

| Stack                              | p50 ms | p95 ms | p99 ms | rps   | gpu util |
|------------------------------------|--------|--------|--------|-------|----------|
| FastAPI baseline (CPU sklearn)     |   8.4  |  19.6  |  41.2  |   620 |     -    |
| Triton + ONNX runtime, FP32        |   3.1  |   6.9  |  11.0  |  1480 |    44 %  |
| Triton + TRT FP16, dyn batching    |   1.6  |   3.4  |   6.8  |  3120 |    73 %  |
| Triton + TRT INT8, dyn batching    |   1.2  |   2.6  |   5.9  |  3640 |    81 %  |

ResNet50 image classifier on the same hardware lands at p99 ~22 ms FP16, ~17 ms
INT8 with the calibrator data shipped in `src/export/calibration_data.py`.
The detailed report regenerates from `make bench && make report`.

## Models

- `sklearn_clf` (`onnxruntime` backend, TRT acceleration via execution provider).
  30-feature gradient boosting classifier, breast cancer dataset for sanity.
- `resnet50` (`tensorrt_plan` backend). Imagenet-pretrained, FP16/INT8 compiled.
- `preprocess_image` and `postprocess_topk` (Python backend). Model bytes -> NCHW
  float tensor, logits -> top-5 indices.
- `resnet50_ensemble`. Chains preproc -> rn50 -> postproc as one logical model.
- `sklearn_clf_ensemble`. Identity ensemble around `sklearn_clf` to keep the
  gateway's API stable when we add a tabular preproc step later.
- `seq_reco`. Sequence-batched recommender state demonstrating Triton's stateful
  scheduling.

## Autoscaling

HPA scales the Triton statefulset on two signals:

- `nv_inference_queue_duration_us_p99` averaged across pods, target 5 ms.
  Queue duration grows before request latency does, so it's a leading
  indicator. Scale up window 30 s, scale down 5 min stabilization.
- CPU utilisation 70 %. CPU rises when the gateway's batch-coalescing or
  Python backend hits ceiling.

The metric is exposed by Triton on `:8002/metrics` and ingested via
prometheus-adapter. Replicas range 2 to 8.

## Observability

Triton's `:8002/metrics` is scraped by Prometheus, and Grafana renders four
panels: requests/sec, p50/p95/p99 latency, queue depth, GPU util. Alert rules
in `monitoring/rules.yaml` page on p99 > 10 ms over 5 min and queue duration
> 5 ms avg over 3 min.

## Caveats

- INT8 calibration data ships as a generator (`src/export/calibration_data.py`).
  Replace with a real validation slice for production.
- `seq_reco` ships a config but no real ONNX; the slot is wired for a future
  session-based recommender.
- The gateway uses the gRPC client. HTTP/2 with mTLS via service mesh is left
  to the cluster's istio config.
