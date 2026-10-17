"""Region-resolved residual decomposition, Sec. 3.4 and Table 3."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pasiformer.measure.agreement import (
    concordance_correlation,
    mean_absolute_error,
    within_tolerance,
)
from pasiformer.pasi.regions import GUIDELINE_WEIGHTS, REGION_NAMES


@dataclass(frozen=True)
class RegionDecomposition:
    names: tuple[str, ...]
    weights: tuple[float, ...]
    counts: tuple[int, ...]
    area_mae: tuple[float, ...]
    sign_mae: tuple[float, ...]
    contribution: tuple[float, ...]
    budget: tuple[float, ...]
    share: tuple[float, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "names": list(self.names),
            "weights": list(self.weights),
            "counts": list(self.counts),
            "area_mae": list(self.area_mae),
            "sign_mae": list(self.sign_mae),
            "contribution": list(self.contribution),
            "budget": list(self.budget),
            "share": list(self.share),
        }


def decompose_regions(
    predicted_band: NDArray[np.float64],
    reference_band: NDArray[np.float64],
    predicted_grades: NDArray[np.float64],
    reference_grades: NDArray[np.float64],
    regions: NDArray[np.int64],
    weights: tuple[float, ...] = GUIDELINE_WEIGHTS,
) -> RegionDecomposition:
    predicted_band = np.asarray(predicted_band, dtype=np.float64).reshape(-1)
    reference_band = np.asarray(reference_band, dtype=np.float64).reshape(-1)
    predicted_grades = np.asarray(predicted_grades, dtype=np.float64)
    reference_grades = np.asarray(reference_grades, dtype=np.float64)
    regions = np.asarray(regions, dtype=np.int64).reshape(-1)
    if (
        predicted_grades.shape != reference_grades.shape
        or predicted_grades.shape[0] != regions.size
    ):
        raise ValueError("grade arrays must be [plaques, signs]")
    if predicted_band.size != regions.size:
        raise ValueError("band arrays must match the region vector")
    names: list[str] = []
    observed_weights: list[float] = []
    counts: list[int] = []
    area_errors: list[float] = []
    sign_errors: list[float] = []
    contributions: list[float] = []
    budgets: list[float] = []
    for index in range(4):
        mask = regions == index
        if not bool(mask.any()):
            continue
        predicted_total = weights[index] * predicted_band[mask] * predicted_grades[mask].sum(axis=1)
        reference_total = weights[index] * reference_band[mask] * reference_grades[mask].sum(axis=1)
        area = float(np.mean(np.abs(predicted_band[mask] - reference_band[mask])))
        sign = float(np.mean(np.abs(predicted_grades[mask] - reference_grades[mask])))
        names.append(REGION_NAMES[index])
        observed_weights.append(weights[index])
        counts.append(int(mask.sum()))
        area_errors.append(area)
        sign_errors.append(sign)
        contributions.append(float(np.mean(np.abs(predicted_total - reference_total))))
        budgets.append(weights[index] * (area + 3.0 * sign))
    total_count = sum(counts)
    contributions = [
        value * count / total_count for value, count in zip(contributions, counts, strict=True)
    ]
    budgets = [value * count / total_count for value, count in zip(budgets, counts, strict=True)]
    total = float(sum(contributions)) if contributions else 0.0
    shares = [value / total if total > 0.0 else 0.0 for value in contributions]
    return RegionDecomposition(
        names=tuple(names),
        weights=tuple(observed_weights),
        counts=tuple(counts),
        area_mae=tuple(area_errors),
        sign_mae=tuple(sign_errors),
        contribution=tuple(contributions),
        budget=tuple(budgets),
        share=tuple(shares),
    )


def severity_strata(
    reference: NDArray[np.float64], prediction: NDArray[np.float64]
) -> dict[str, dict[str, float]]:
    reference = np.asarray(reference, dtype=np.float64).reshape(-1)
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    if reference.shape != prediction.shape:
        raise ValueError("reference and prediction must be aligned")
    strata = {
        "mild": reference < 10.0,
        "moderate": (reference >= 10.0) & (reference < 20.0),
        "severe": reference >= 20.0,
    }
    result: dict[str, dict[str, float]] = {}
    for name, mask in strata.items():
        if not bool(mask.any()):
            continue
        result[name] = {
            "n": float(mask.sum()),
            "mae": mean_absolute_error(reference[mask], prediction[mask]),
            "ccc": concordance_correlation(reference[mask], prediction[mask]),
            "within1": within_tolerance(reference[mask], prediction[mask], 1.0),
        }
    return result
