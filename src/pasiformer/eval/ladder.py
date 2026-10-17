"""Comparison ladder assembly, Sec. 2.8 and Table 1."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LadderEntry:
    name: str
    mae: float
    ccc: float
    within1: float
    dice: float
    iou: float
    params: float
    flops: float
    train_gpu_hours: float
    inference_rate: float


def build_ladder(entries: list[LadderEntry]) -> list[dict[str, object]]:
    ordered = sorted(entries, key=lambda item: item.mae)
    rows: list[dict[str, object]] = []
    for rank, entry in enumerate(ordered, start=1):
        rows.append(
            {
                "rank": rank,
                "name": entry.name,
                "mae": entry.mae,
                "ccc": entry.ccc,
                "within1": entry.within1,
                "dice": entry.dice,
                "iou": entry.iou,
                "params_m": entry.params,
                "flops_g": entry.flops,
                "train_gpu_hours": entry.train_gpu_hours,
                "inference_images_per_second": entry.inference_rate,
            }
        )
    return rows


def best_by(
    rows: list[dict[str, object]], column: str, lower_is_better: bool
) -> dict[str, object] | None:
    if not rows:
        return None
    key = (lambda row: float(row[column])) if lower_is_better else (lambda row: -float(row[column]))
    return min(rows, key=key)
