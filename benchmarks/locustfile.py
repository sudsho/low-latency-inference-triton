"""Locust 2.x load test for triton-gateway.

Runs:
  locust -f benchmarks/locustfile.py --headless -u 200 -r 50 -t 1m \
         --host http://infer.example.com
"""
from __future__ import annotations

import base64
import random
import time

from locust import HttpUser, between, events, task

# pre-generate small payloads so we don't fabricate them per-request
_TAB = [[random.gauss(0, 1) for _ in range(30)] for _ in range(64)]
_IMG = base64.b64decode(
    b"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)


@events.request.add_listener
def _record_extra(request_type, name, response_time, response_length, exception, **kw):
    if exception:
        return
    if response_time > 10:
        # tracker for the over-budget bucket
        events.user_error.fire(error=f"slow {name}: {response_time:.2f}ms")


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
        # send a tiny valid PNG; backend pre-proc decodes
        b64 = base64.b64encode(_IMG).decode()
        payload = {"pixels": [[[[0.0] * 224] * 224] * 3]}
        with self.client.post("/predict/image", json=payload, catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"http {r.status_code}")
