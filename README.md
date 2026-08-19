# low-latency-inference-triton

Reference architecture for GPU model serving with TensorRT and Triton Inference
Server, packaged with a FastAPI gateway, Kubernetes manifests, and a Locust
harness. Built to exercise Triton's batching, ensemble, and autoscaling
surfaces end to end.

The repo covers: export sklearn and PyTorch models to ONNX, compile ONNX to
TensorRT engines, host them on Triton, front the server with a FastAPI gateway
that speaks gRPC, and package the whole thing for Kubernetes with an HPA and
PodDisruptionBudget.

## Scope

This is a reference stack, not a benchmarked deployment. Nothing here has been
run on a real GPU or measured for latency or throughput inside this repo. Numbers
you see in Grafana panels are dashboards waiting for data, not results.

If you fork this to actually serve traffic, treat the config files as a starting
point: shapes, batch sizes, instance counts, and autoscaling thresholds all need
to be tuned against your model and hardware.

## Quick start (runs offline)

Triton, TensorRT, and a GPU are not needed to exercise the CPU-runnable slices of
this stack. The offline smoke covers the model export path, ONNX Runtime CPU
inference with a parity assertion against the source model, the bench harness plus
latency-percentile aggregation against an in-process mock Triton, and a parse of
every k8s / helm / grafana manifest. No keys, no downloads, no cloud.

```bash
python scripts/smoke.py
# or: make smoke
```

Real output:

```
=== 1/5 model export + ONNX Runtime CPU parity ===
exported ONNX via src.export.pytorch_to_onnx.export -> tiny.onnx (1970 bytes)
onnx.checker.check_model: ok
ONNX Runtime CPU vs torch: shape=(4, 5), max_abs_diff=2.980e-08
parity assertion passed (max_abs_diff < 1e-4)
skl2onnx not installed -> SKIP sklearn ONNX export (torch export above already covers the export + parity path)

=== 2/5 bench harness + latency percentiles (mock Triton) ===
| endpoint | n | rps | mean ms | p50 ms | p95 ms | p99 ms | max ms | fail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| /predict/tabular (mock) | 300 | 177.9 | 5.620 | 5.585 | 6.538 | 6.974 | 7.142 | 0 |
aggregated 300 requests in 3.11s (p50=5.585ms p95=6.538ms p99=6.974ms)

=== 3/5 k8s / helm / grafana manifest parse ===
parsed 25 manifest files (k8s / helm / grafana / prometheus / pbtxt)

=== 4/5 tritonclient / tensorrt import guards ===
src.api.triton_client imports + degrades gracefully without tritonclient
src.export.onnx_to_trt imports without tensorrt (build guarded)

=== 5/5 result ===
SMOKE OK: export + ORT parity, mock bench percentiles, manifests, and import guards all passed.
Not covered offline (needs Triton + TensorRT + GPU): real engine build, live serving, sub-10ms p99 measurement.
```

Tests (mocked Triton, no GPU):

```bash
python -m pytest -q
# 14 passed
```

The mock bench and its `p50/p95/p99` numbers measure the in-process gateway plus a
synthetic service time; they are a harness check, not a serving result. A real
sub-10ms p99 needs Triton + a TensorRT engine on a GPU, driven by
`make bench` (Locust) against a live deployment. What is offline-verified vs
GPU-only:

| Slice | Offline (this smoke) | Needs Triton + TensorRT + GPU |
|---|---|---|
| sklearn / torch -> ONNX export | yes | - |
| ONNX Runtime CPU inference + parity | yes | - |
| bench harness + percentile aggregation | yes (mock endpoint) | live latency numbers |
| k8s / helm / grafana YAML parse | yes | actual `helm install` on a cluster |
| ONNX -> TensorRT engine build | no (import-guarded) | yes |
| live serving, sub-10ms p99 | no | yes |

Install just the offline deps with `pip install -r requirements.txt`; serving and
load-test extras (tritonclient, locust, skl2onnx) are in
`requirements-serving.txt`, and TensorRT ships inside the Triton container.

## Architecture

```
client ---> nginx ingress ---> triton-gateway (FastAPI) ---> Triton (gRPC)
                                                             |
                                                             |-- sklearn_clf       (ORT backend)
                                                             |-- resnet50          (TRT plan FP16)
                                                             |-- preprocess_image  (Python backend)
                                                             |-- postprocess_topk  (Python backend)
                                                             |-- resnet50_ensemble (preproc -> rn50 -> postproc)
                                                             |-- sklearn_clf_ensemble
                                                             `-- seq_reco          (sequence batching, config only)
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
│                               FastAPI baseline server
├── tests/                      gateway tests with a mocked triton client
├── deploy/                     Dockerfile for the gateway
└── ci/                         test.yml.example
```

## Quickstart

Local Triton on a workstation with one GPU:

```bash
make install
make export-sklearn export-resnet
make calibration-data
make build-engines           # FP16
# make build-engines-int8    # INT8 with calibrator, slower build
make triton-up
uvicorn src.api.main:app --host 0.0.0.0 --port 9000
```

Kubernetes via Helm:

```bash
helm upgrade --install triton helm/triton-serve -n triton-serve --create-namespace
make port-forward
```

Known rough edges in the quickstart:

- `build-engines` writes a TensorRT plan under `sklearn_clf/1/`, but the
  Triton config for `sklearn_clf` uses the ONNX Runtime backend and expects
  `model.onnx`. Copy the exported ONNX in yourself, or edit the config, before
  starting Triton.
- `seq_reco/1/` ships only a `.gitkeep` and no model artifact. Either populate
  it or remove it from the model repository before starting Triton.
- The sklearn ONNX pipeline emits a `ZipMap` output; the Triton config declares
  a plain `probabilities` tensor. Re-export with `options={id(model): {'zipmap': False}}`
  passed to `convert_sklearn` and rename the output to match before loading.

## Benchmarking

`benchmarks/locustfile.py` defines two tasks (`/predict/tabular` and
`/predict/image`) and `benchmarks/report_gen.py` turns a Locust CSV into a
per-endpoint markdown row. Nothing here has been run against a live deployment
in this repo, so no benchmark artifacts are committed. Run `make bench && make
report` against your own stack to populate them.

`benchmarks/baseline_fastapi.py` is a stripped-down FastAPI server used as a
comparison harness. It multiplies inputs by a small random-weight matrix
purely to exercise request handling. It is not a scikit-learn serving baseline
and should not be interpreted as one.

## Models

- `sklearn_clf` (`onnxruntime` backend). 30-feature gradient boosting
  classifier on the breast cancer dataset. Trees compile through the
  `ai.onnx.ml` domain, which TensorRT's ONNX parser does not support; the ORT
  TensorRT execution accelerator listed in the config will find no supported
  subgraph and fall back to ORT.
- `resnet50` (`tensorrt_plan` backend). Imagenet-pretrained, FP16 or INT8
  compiled.
- `preprocess_image` and `postprocess_topk` (Python backend). Encoded image
  bytes to NCHW float tensor, logits to top-5 indices.
- `resnet50_ensemble`. Chains preproc -> rn50 -> postproc as one logical model.
  The ensemble input is `raw_bytes` (UINT8); the gateway currently posts a
  4-D NCHW float tensor named `input` and needs updating before this endpoint
  succeeds.
- `sklearn_clf_ensemble`. Identity ensemble around `sklearn_clf` to keep the
  gateway's API stable when a tabular preproc step is added later.
- `seq_reco`. Config only; no ONNX is included.

## Autoscaling

The HPA scales the Triton StatefulSet on:

- A custom metric derived from Triton's Prometheus series exposed on `:8002/metrics`.
  Wiring this end to end requires a Prometheus adapter with a `seriesQuery` and
  `metricsQuery` that map Triton's actual counters and histogram buckets to a
  named metric the HPA can read; that adapter configuration is not shipped here.
  The current HPA references a placeholder metric name and will not resolve
  without it.
- CPU utilisation 70 %. This rule is standard and will work as-is once metrics
  server is installed.

Replicas range 2 to 8.

## Observability

Triton's `:8002/metrics` is scraped by Prometheus, and the Grafana dashboard
shows requests/sec, latency, queue depth, and a DCGM GPU utilisation panel.
GPU utilisation requires the DCGM exporter running alongside Triton on the
node; it is not deployed by anything in this repo.

Alert rules in `monitoring/rules.yaml` query request-duration histogram
buckets. Triton does not expose latency histograms by default; passing
`--metrics-config` to the server is required to enable them, and neither the
Makefile nor the StatefulSet does so yet.

## Caveats

- INT8 calibration data ships as a generator
  (`src/export/calibration_data.py`) that produces random Gaussian samples.
  Replace with a real validation slice before shipping an INT8 engine.
- The gateway uses the gRPC client. HTTP/2 with mTLS via service mesh is left
  to the cluster's istio config.
- CI configuration lives at `ci/test.yml.example`. Move it into
  `.github/workflows/` when you want it to run.
