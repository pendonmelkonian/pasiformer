"""Selective abstention rule built from interval widths, Sec. 2.6 and Table A2."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class SelectiveRule:
    alpha: float
    threshold: float

    @classmethod
    def calibrate(cls, widths: NDArray[np.float64], alpha: float = 0.10) -> SelectiveRule:
        values = np.asarray(widths, dtype=np.float64).reshape(-1)
        if values.size == 0:
            raise ValueError("selective calibration needs widths")
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        threshold = float(np.quantile(values, 1.0 - alpha))
        return cls(alpha=alpha, threshold=threshold)

    def retain(self, widths: NDArray[np.float64]) -> NDArray[np.bool_]:
        return np.asarray(widths, dtype=np.float64).reshape(-1) <= self.threshold

    def summary(self, widths: NDArray[np.float64], errors: NDArray[np.float64]) -> dict[str, float]:
        values = np.asarray(widths, dtype=np.float64).reshape(-1)
        errors = np.asarray(errors, dtype=np.float64).reshape(-1)
        if values.shape != errors.shape:
            raise ValueError("widths and errors must be aligned")
        keep = self.retain(values)
        if not bool(keep.any()):
            return {"retention": 0.0, "abstention": 1.0, "selective_mae": float("nan")}
        return {
            "retention": float(keep.mean()),
            "abstention": float(1.0 - keep.mean()),
            "selective_mae": float(errors[keep].mean()),
        }


def risk_coverage_curve(
    errors: NDArray[np.float64], widths: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    errors = np.asarray(errors, dtype=np.float64).reshape(-1)
    widths = np.asarray(widths, dtype=np.float64).reshape(-1)
    if errors.shape != widths.shape or errors.size == 0:
        raise ValueError("errors and widths must be aligned and non-empty")
    order = np.argsort(widths, kind="stable")
    sorted_errors = errors[order]
    coverage = np.arange(1, errors.size + 1) / errors.size
    risk = np.cumsum(sorted_errors) / np.arange(1, errors.size + 1)
    return coverage, risk
