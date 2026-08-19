"""Deploy manifests (k8s / helm / grafana / prometheus) parse offline."""
from __future__ import annotations

from scripts.validate_manifests import validate


def test_all_manifests_parse():
    results = validate()
    # k8s manifests + helm chart/values + templates + monitoring + grafana + pbtxt
    assert len(results) >= 20
    assert all(v.startswith("ok") for v in results.values())


def test_k8s_and_grafana_present():
    results = validate()
    assert "k8s/statefulset.yaml" in results
    assert "k8s/hpa.yaml" in results
    assert results["monitoring/grafana_dashboard.json"].startswith("ok (JSON")
    assert results["helm/triton-serve/templates/statefulset.yaml"] == "ok (helm-lint)"
