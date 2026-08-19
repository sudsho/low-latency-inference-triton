"""Offline validation that the deploy manifests parse.

- k8s/*.yaml and monitoring/*.yaml are plain YAML -> strict yaml.safe_load_all.
- monitoring/grafana_dashboard.json -> strict json.load.
- helm/triton-serve/*.yaml values + Chart -> strict YAML.
- helm/triton-serve/templates/*.yaml are Go templates; helm is not installed
  here, so we lint them by stripping the Go template directives and parsing the
  remaining YAML skeleton. This catches indentation/structure breakage without a
  cluster or the helm binary. It is a lint, not a full `helm template` render.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

# {{- if ... }} / {{- end }} control lines -> drop entirely
_CTRL_LINE = re.compile(r"^\s*{{-?\s*(/\*.*?\*/|if|else|end|range|with|define|-?\s*/).*?}}\s*$")
# inline {{ ... }} expression -> scalar placeholder
_INLINE = re.compile(r"{{-?.*?-?}}")


def _strip_helm_template(text: str) -> str:
    out_lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            out_lines.append(line)
            continue
        # a line that is only a template control directive -> skip
        if re.fullmatch(r"{{-?.*?-?}}", stripped) or _CTRL_LINE.match(line):
            continue
        # replace any remaining inline expressions with a placeholder scalar
        repl = _INLINE.sub("PLACEHOLDER", line)
        out_lines.append(repl)
    return "\n".join(out_lines)


def validate() -> dict[str, str]:
    """Return {relpath: 'ok'|'ok (helm-lint)'}; raise on the first parse failure."""
    results: dict[str, str] = {}

    # plain YAML manifests
    yaml_globs = ["k8s/*.yaml", "monitoring/*.yaml",
                  "helm/triton-serve/Chart.yaml", "helm/triton-serve/values.yaml",
                  "triton/configs/*.pbtxt"]
    for pattern in yaml_globs:
        for path in sorted(ROOT.glob(pattern)):
            if path.suffix == ".pbtxt":
                # pbtxt is protobuf text, not YAML; just assert non-empty + balanced braces
                text = path.read_text(encoding="utf-8")
                assert text.strip(), f"empty: {path}"
                assert text.count("{") == text.count("}"), f"unbalanced braces: {path}"
                results[str(path.relative_to(ROOT)).replace("\\", "/")] = "ok (pbtxt)"
                continue
            docs = list(yaml.safe_load_all(path.read_text(encoding="utf-8")))
            assert any(d is not None for d in docs), f"no documents in {path}"
            results[str(path.relative_to(ROOT)).replace("\\", "/")] = "ok"

    # grafana dashboard JSON
    dash = ROOT / "monitoring" / "grafana_dashboard.json"
    obj = json.loads(dash.read_text(encoding="utf-8"))
    assert "panels" in obj and obj["panels"], "grafana dashboard has no panels"
    results["monitoring/grafana_dashboard.json"] = f"ok (JSON, {len(obj['panels'])} panels)"

    # helm templates (Go-templated) -> lint after stripping directives
    for path in sorted((ROOT / "helm" / "triton-serve" / "templates").glob("*.yaml")):
        skeleton = _strip_helm_template(path.read_text(encoding="utf-8"))
        docs = list(yaml.safe_load_all(skeleton))  # raises YAMLError on bad structure
        results[str(path.relative_to(ROOT)).replace("\\", "/")] = "ok (helm-lint)"

    return results


def main() -> int:
    results = validate()
    for name, status in results.items():
        print(f"  {status:20s} {name}")
    print(f"validated {len(results)} manifest files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
