"""Assemble the comparison ladder from evaluation reports."""

from __future__ import annotations

import argparse
from pathlib import Path

from pasiformer.eval.ladder import LadderEntry, build_ladder
from pasiformer.shared.io import read_json, write_json


def main() -> int:
    parser = argparse.ArgumentParser(description="assemble a sorted comparison table")
    parser.add_argument("--reports", nargs="+", required=True)
    parser.add_argument("--output", default="runs/ladder.json")
    arguments = parser.parse_args()
    entries: list[LadderEntry] = []
    for item in arguments.reports:
        report = read_json(Path(item))
        summary = report.get("summary", {})
        counts = report.get("counts", {})
        name = str(report.get("name", Path(item).stem))
        entries.append(
            LadderEntry(
                name=name,
                mae=float(summary.get("mae", float("nan"))),
                ccc=float(summary.get("ccc", float("nan"))),
                within1=float(summary.get("within1", float("nan"))),
                dice=float(summary.get("dice", float("nan"))),
                iou=float(report.get("segmentation", {}).get("iou", float("nan"))),
                params=float(counts.get("parameters_m", 0.0)),
                flops=float(counts.get("flops_g", 0.0)),
                train_gpu_hours=float(counts.get("train_gpu_hours", 0.0)),
                inference_rate=float(counts.get("inference_images_per_second", 0.0)),
            )
        )
    rows = build_ladder(entries)
    write_json(arguments.output, {"rows": rows})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
