SHELL := /bin/bash

PY ?= python
TRITON_NS ?= triton-serve

.PHONY: install export-sklearn export-resnet build-engines build-engines-int8 \
        triton-up triton-down deploy bench port-forward report clean test docker \
        smoke smoke-live mock-bench

install:
	pip install -r requirements.txt

export-sklearn:
	$(PY) -m src.export.sklearn_to_onnx --out artifacts/sklearn_clf.onnx

export-resnet:
	$(PY) -m src.export.pytorch_to_onnx --out artifacts/resnet50.onnx

calibration-data:
	$(PY) -m src.export.calibration_data --kind image --out artifacts/calib --n-batches 64
	$(PY) -m src.export.calibration_data --kind tabular --out artifacts/calib_tab --n-batches 32 --n-features 30

build-engines:
	$(PY) -m src.export.onnx_to_trt --onnx artifacts/sklearn_clf.onnx \
	  --out triton/model_repository/sklearn_clf/1/model.plan --fp16 --max-batch 64
	$(PY) -m src.export.onnx_to_trt --onnx artifacts/resnet50.onnx \
	  --out triton/model_repository/resnet50/1/model.plan --fp16 --max-batch 32

build-engines-int8:
	$(PY) -m src.export.onnx_to_trt --onnx artifacts/resnet50.onnx \
	  --out triton/model_repository/resnet50/1/model.plan --int8 \
	  --calib-dir artifacts/calib --max-batch 32

triton-up:
	docker run --rm -d --gpus=all --name triton \
	  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
	  -v $$(pwd)/triton/model_repository:/models \
	  nvcr.io/nvidia/tritonserver:24.07-py3 \
	  tritonserver --model-repository=/models

triton-down:
	docker stop triton || true

deploy:
	helm upgrade --install triton helm/triton-serve -n $(TRITON_NS) --create-namespace

port-forward:
	kubectl port-forward -n $(TRITON_NS) svc/triton 8000:8000 8001:8001 8002:8002

bench:
	locust -f benchmarks/locustfile.py --headless -u 200 -r 50 -t 60s \
	  --host http://localhost:9000 --csv artifacts/locust

mock-bench:
	$(PY) -m benchmarks.mock_bench --requests 300 --batch 8

report:
	$(PY) benchmarks/report_gen.py --stats-csv artifacts/locust_stats.csv \
	  --out benchmarks/report.md

test:
	pytest -q

docker:
	docker build -t ghcr.io/sudsho/triton-gateway:0.1.0 -f deploy/Dockerfile .

clean:
	rm -rf artifacts/* triton/model_repository/*/1/model.plan

baseline:
	uvicorn benchmarks.baseline_fastapi:app --host 0.0.0.0 --port 9100 --workers 4

smoke:
	$(PY) scripts/smoke.py

smoke-live:
	curl -fsS http://localhost:9000/healthz
	curl -fsS http://localhost:9000/readyz
