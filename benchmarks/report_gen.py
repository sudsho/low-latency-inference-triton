"""Aggregate locust output into a markdown latency report."""
from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path


def load_stats(stats_csv: Path):
    rows = []
    with stats_csv.open() as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def write_report(rows, out: Path):
    lines = ["# latency report", ""]
    lines.append("| endpoint | n | rps | p50 ms | p95 ms | p99 ms | failures |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        if r.get("Type") == "Aggregated":
            continue
        try:
            lines.append(
                "| {name} | {n} | {rps:.1f} | {p50} | {p95} | {p99} | {fail} |".format(
                    name=r.get("Name", ""),
                    n=r.get("Request Count", "0"),
                    rps=float(r.get("Requests/s", "0") or 0),
                    p50=r.get("50%", "-"),
                    p95=r.get("95%", "-"),
                    p99=r.get("99%", "-"),
                    fail=r.get("Failure Count", "0"),
                )
            )
        except Exception:
            continue
    out.write_text("\n".join(lines))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--stats-csv", type=Path, default=Path("artifacts/locust_stats.csv"))
    p.add_argument("--out", type=Path, default=Path("benchmarks/report.md"))
    args = p.parse_args()
    rows = load_stats(args.stats_csv)
    write_report(rows, args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
