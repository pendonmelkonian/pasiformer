"""Split conformal intervals for the whole-patient score, Sec. 2.6 and Algorithm 1."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def conformal_quantile(residuals: NDArray[np.float64], alpha: float) -> float:
    values = np.sort(np.asarray(residuals, dtype=np.float64).reshape(-1))
    if values.size == 0:
        raise ValueError("conformal calibration needs residuals")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    rank = int(np.ceil((values.size + 1) * (1.0 - alpha)))
    rank = min(max(rank, 1), values.size)
    return float(values[rank - 1])


@dataclass(frozen=True)
class ConformalInterval:
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    width: NDArray[np.float64]
    abstain: NDArray[np.bool_]


@dataclass(frozen=True)
class SplitConformal:
    alpha: float
    tolerance: float
    quantile: float

    @classmethod
    def calibrate(
        cls, residuals: NDArray[np.float64], alpha: float = 0.10, tolerance: float = 5.0
    ) -> SplitConformal:
        if tolerance <= 0.0:
            raise ValueError("tolerance must be positive")
        return cls(alpha=alpha, tolerance=tolerance, quantile=conformal_quantile(residuals, alpha))

    def interval(self, prediction: NDArray[np.float64]) -> ConformalInterval:
        point = np.asarray(prediction, dtype=np.float64).reshape(-1)
        lower = point - self.quantile
        upper = point + self.quantile
        width = upper - lower
        return ConformalInterval(
            lower=lower,
            upper=upper,
            width=width,
            abstain=width > self.tolerance,
        )


def residual_scores(
    reference: NDArray[np.float64], prediction: NDArray[np.float64]
) -> NDArray[np.float64]:
    reference = np.asarray(reference, dtype=np.float64).reshape(-1)
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    if reference.shape != prediction.shape:
        raise ValueError("reference and prediction must be aligned")
    return np.abs(reference - prediction)
