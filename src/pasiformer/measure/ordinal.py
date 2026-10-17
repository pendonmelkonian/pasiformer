"""Ordinal sign metrics, Sec. 2.9 and Table A1."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

GRADES = 5


def confusion_matrix(
    reference: NDArray[np.int64], prediction: NDArray[np.int64], grades: int = GRADES
) -> NDArray[np.int64]:
    reference = np.asarray(reference, dtype=np.int64).reshape(-1)
    prediction = np.asarray(prediction, dtype=np.int64).reshape(-1)
    if reference.shape != prediction.shape:
        raise ValueError("reference and prediction must be aligned")
    matrix = np.zeros((grades, grades), dtype=np.int64)
    for truth, estimated in zip(reference, prediction, strict=True):
        if not 0 <= truth < grades or not 0 <= estimated < grades:
            raise ValueError("grade outside the scale")
        matrix[truth, estimated] += 1
    return matrix


def grade_mae(reference: NDArray[np.int64], prediction: NDArray[np.int64]) -> float:
    reference = np.asarray(reference, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    return float(np.mean(np.abs(reference - prediction)))


def within_one(reference: NDArray[np.int64], prediction: NDArray[np.int64]) -> float:
    reference = np.asarray(reference, dtype=np.int64)
    prediction = np.asarray(prediction, dtype=np.int64)
    return float(np.mean(np.abs(reference - prediction) <= 1))


def quadratic_weighted_kappa(
    reference: NDArray[np.int64], prediction: NDArray[np.int64], grades: int = GRADES
) -> float:
    matrix = confusion_matrix(reference, prediction, grades).astype(np.float64)
    total = matrix.sum()
    if total == 0:
        raise ValueError("empty confusion matrix")
    weights = np.zeros((grades, grades), dtype=np.float64)
    for row in range(grades):
        for column in range(grades):
            weights[row, column] = (row - column) ** 2 / ((grades - 1) ** 2)
    expected = np.outer(matrix.sum(axis=1), matrix.sum(axis=0)) / total
    observed_disagreement = float(np.sum(weights * matrix))
    expected_disagreement = float(np.sum(weights * expected))
    if expected_disagreement == 0.0:
        return 1.0
    return float(1.0 - observed_disagreement / expected_disagreement)


def per_grade_recall(
    reference: NDArray[np.int64], prediction: NDArray[np.int64], grades: int = GRADES
) -> list[float]:
    reference = np.asarray(reference, dtype=np.int64)
    prediction = np.asarray(prediction, dtype=np.int64)
    recalls: list[float] = []
    for grade in range(grades):
        mask = reference == grade
        recalls.append(
            float(np.mean(prediction[mask] == grade)) if bool(mask.any()) else float("nan")
        )
    return recalls


def ordinal_report(
    reference: NDArray[np.int64], prediction: NDArray[np.int64]
) -> dict[str, object]:
    matrix = confusion_matrix(reference, prediction)
    return {
        "grade_mae": grade_mae(reference, prediction),
        "qwk": quadratic_weighted_kappa(reference, prediction),
        "within_one": within_one(reference, prediction),
        "per_grade_recall": per_grade_recall(reference, prediction),
        "confusion": matrix.tolist(),
    }
