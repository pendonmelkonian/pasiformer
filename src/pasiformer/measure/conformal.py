"""Conformal interval and selective-risk summaries, Sec. 2.6 and Table A2."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def coverage(
    lower: NDArray[np.float64], upper: NDArray[np.float64], target: NDArray[np.float64]
) -> float:
    lower = np.asarray(lower, dtype=np.float64).reshape(-1)
    upper = np.asarray(upper, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    if not (lower.shape == upper.shape == target.shape):
        raise ValueError("interval bounds and targets must be aligned")
    return float(np.mean((target >= lower) & (target <= upper)))


def width_summary(lower: NDArray[np.float64], upper: NDArray[np.float64]) -> dict[str, float]:
    widths = np.asarray(upper, dtype=np.float64) - np.asarray(lower, dtype=np.float64)
    return {
        "mean_width": float(np.mean(widths)),
        "median_width": float(np.median(widths)),
    }


def selective_risk(
    errors: NDArray[np.float64], widths: NDArray[np.float64], threshold: float
) -> dict[str, float]:
    errors = np.asarray(errors, dtype=np.float64).reshape(-1)
    widths = np.asarray(widths, dtype=np.float64).reshape(-1)
    if errors.shape != widths.shape:
        raise ValueError("errors and widths must be aligned")
    retained = widths <= threshold
    if not bool(retained.any()):
        return {"retention": 0.0, "abstention": 1.0, "selective_mae": float("nan")}
    return {
        "retention": float(retained.mean()),
        "abstention": float(1.0 - retained.mean()),
        "selective_mae": float(np.mean(errors[retained])),
    }


def aurc(errors: NDArray[np.float64], widths: NDArray[np.float64]) -> float:
    errors = np.asarray(errors, dtype=np.float64).reshape(-1)
    widths = np.asarray(widths, dtype=np.float64).reshape(-1)
    if errors.shape != widths.shape or errors.size == 0:
        raise ValueError("errors and widths must be aligned and non-empty")
    order = np.argsort(widths, kind="stable")
    sorted_errors = errors[order]
    cumulative = np.cumsum(sorted_errors) / np.arange(1, errors.size + 1)
    return float(np.mean(cumulative))
