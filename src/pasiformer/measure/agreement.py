"""Whole-patient agreement statistics, Sec. 2.9."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def _pair(
    reference: NDArray[np.float64], prediction: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    reference = np.asarray(reference, dtype=np.float64).reshape(-1)
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    if reference.shape != prediction.shape or reference.size == 0:
        raise ValueError("reference and prediction must be non-empty and aligned")
    if not np.isfinite(reference).all() or not np.isfinite(prediction).all():
        raise ValueError("agreement statistics need finite values")
    return reference, prediction


def mean_absolute_error(reference: NDArray[np.float64], prediction: NDArray[np.float64]) -> float:
    reference, prediction = _pair(reference, prediction)
    return float(np.mean(np.abs(reference - prediction)))


def root_mean_squared_error(
    reference: NDArray[np.float64], prediction: NDArray[np.float64]
) -> float:
    reference, prediction = _pair(reference, prediction)
    return float(np.sqrt(np.mean((reference - prediction) ** 2)))


def concordance_correlation(
    reference: NDArray[np.float64], prediction: NDArray[np.float64]
) -> float:
    reference, prediction = _pair(reference, prediction)
    mean_reference = float(np.mean(reference))
    mean_prediction = float(np.mean(prediction))
    var_reference = float(np.var(reference))
    var_prediction = float(np.var(prediction))
    covariance = float(np.mean((reference - mean_reference) * (prediction - mean_prediction)))
    denominator = var_reference + var_prediction + (mean_reference - mean_prediction) ** 2
    if denominator == 0.0:
        return 1.0
    return float(2.0 * covariance / denominator)


def intraclass_correlation(
    reference: NDArray[np.float64], prediction: NDArray[np.float64]
) -> float:
    reference, prediction = _pair(reference, prediction)
    values = np.stack((reference, prediction), axis=1)
    subjects, raters = values.shape
    if subjects < 2:
        return float("nan")
    grand = float(np.mean(values))
    row_means = np.mean(values, axis=1)
    column_means = np.mean(values, axis=0)
    total = float(np.sum((values - grand) ** 2))
    between_rows = float(raters * np.sum((row_means - grand) ** 2))
    between_columns = float(subjects * np.sum((column_means - grand) ** 2))
    residual = total - between_rows - between_columns
    ms_rows = between_rows / (subjects - 1)
    ms_columns = between_columns / (raters - 1)
    ms_error = residual / ((subjects - 1) * (raters - 1))
    denominator = ms_rows + (raters - 1) * ms_error + raters * (ms_columns - ms_error) / subjects
    if denominator == 0.0:
        return 1.0
    return float((ms_rows - ms_error) / denominator)


def within_tolerance(
    reference: NDArray[np.float64], prediction: NDArray[np.float64], tolerance: float
) -> float:
    reference, prediction = _pair(reference, prediction)
    return float(np.mean(np.abs(reference - prediction) <= tolerance))


@dataclass(frozen=True)
class BlandAltman:
    bias: float
    lower_limit: float
    upper_limit: float
    standard_deviation: float


def bland_altman(reference: NDArray[np.float64], prediction: NDArray[np.float64]) -> BlandAltman:
    reference, prediction = _pair(reference, prediction)
    difference = prediction - reference
    bias = float(np.mean(difference))
    deviation = float(np.std(difference, ddof=1)) if difference.size > 1 else 0.0
    return BlandAltman(
        bias=bias,
        lower_limit=bias - 1.96 * deviation,
        upper_limit=bias + 1.96 * deviation,
        standard_deviation=deviation,
    )


def agreement_report(
    reference: NDArray[np.float64], prediction: NDArray[np.float64]
) -> dict[str, float]:
    limits = bland_altman(reference, prediction)
    return {
        "mae": mean_absolute_error(reference, prediction),
        "rmse": root_mean_squared_error(reference, prediction),
        "ccc": concordance_correlation(reference, prediction),
        "icc21": intraclass_correlation(reference, prediction),
        "within1": within_tolerance(reference, prediction, 1.0),
        "within2": within_tolerance(reference, prediction, 2.0),
        "bias": limits.bias,
        "loa_low": limits.lower_limit,
        "loa_high": limits.upper_limit,
    }
