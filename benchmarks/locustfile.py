"""Locust 2.x load test for triton-gateway.

Runs:
  locust -f benchmarks/locustfile.py --headless -u 200 -r 50 -t 1m \
         --host http://infer.example.com
"""
from __future__ import annotations

import random

from locust import HttpUser, between, task

# pre-generate small payloads so we don't fabricate them per-request
_TAB = [[random.gauss(0, 1) for _ in range(30)] for _ in range(64)]


class GatewayUser(HttpUser):
    wait_time = between(0.005, 0.02)

    @task(3)
    def tabular(self):
        idx = random.randint(0, len(_TAB) - 8)
        payload = {"features": _TAB[idx : idx + 8]}
        with self.client.post("/predict/tabular", json=payload, catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"http {r.status_code}")

    @task(1)
    def image(self):
        payload = {"pixels": [[[[0.0] * 224] * 224] * 3]}
        with self.client.post("/predict/image", json=payload, catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"http {r.status_code}")
