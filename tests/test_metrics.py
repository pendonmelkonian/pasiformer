"""Metric identities and closed forms."""

from __future__ import annotations

import numpy as np
import torch

from pasiformer.measure.agreement import (
    agreement_report,
    bland_altman,
    concordance_correlation,
    intraclass_correlation,
    within_tolerance,
)
from pasiformer.measure.bootstrap import mean_interval, paired_mean_difference_interval
from pasiformer.measure.calibration import (
    brier_score,
    calibration_report,
    expected_calibration_error,
    negative_log_likelihood,
)
from pasiformer.measure.decomposition import decompose_regions, severity_strata
from pasiformer.measure.ordinal import (
    confusion_matrix,
    ordinal_report,
    per_grade_recall,
    quadratic_weighted_kappa,
)
from pasiformer.measure.segmentation import boundary_f1, dice_score, hausdorff_95, iou_score
from pasiformer.measure.subgroup import fitzpatrick_group, gap_statistics, metric_by_group


def test_agreement_identity_and_bias() -> None:
    values = np.array([1.0, 3.5, 8.0, 10.0])
    report = agreement_report(values, values)
    assert report["mae"] == 0.0
    assert report["rmse"] == 0.0
    assert abs(report["ccc"] - 1.0) < 1e-9
    assert abs(report["icc21"] - 1.0) < 1e-9
    assert report["within1"] == 1.0
    limits = bland_altman(values, values)
    assert limits.bias == 0.0


def test_bland_altman_detects_constant_offset() -> None:
    reference = np.array([0.0, 1.0, 2.0])
    prediction = reference + 2.0
    limits = bland_altman(reference, prediction)
    assert abs(limits.bias - 2.0) < 1e-9


def test_within_tolerance() -> None:
    reference = np.array([0.0, 0.0, 0.0])
    prediction = np.array([1.0, 2.0, 3.0])
    assert within_tolerance(reference, prediction, 2.0) == 2.0 / 3.0


def test_ccc_and_icc_on_shifted_values() -> None:
    reference = np.array([1.0, 2.0, 3.0, 4.0])
    prediction = reference + 1.0
    assert concordance_correlation(reference, prediction) < 1.0
    assert intraclass_correlation(reference, prediction) < 1.0


def test_segmentation_scores() -> None:
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:6, 2:6] = True
    assert dice_score(mask, mask) == 1.0
    assert iou_score(mask, mask) == 1.0
    shifted = np.zeros_like(mask)
    shifted[3:7, 3:7] = True
    assert 0.0 < dice_score(mask, shifted) < 1.0
    tensor = torch.from_numpy(mask.astype(np.float32))
    assert boundary_f1(tensor, tensor) == 1.0
    assert hausdorff_95(tensor, tensor) == 0.0


def test_ordinal_metrics() -> None:
    reference = np.array([0, 1, 2, 3, 4])
    prediction = np.array([0, 1, 2, 3, 4])
    assert quadratic_weighted_kappa(reference, prediction) == 1.0
    assert per_grade_recall(reference, prediction) == [1.0] * 5
    matrix = confusion_matrix(reference, prediction)
    assert matrix.trace() == 5
    report = ordinal_report(reference, prediction)
    assert report["grade_mae"] == 0.0
    assert report["within_one"] == 1.0


def test_calibration_metrics() -> None:
    probabilities = np.array([[0.9, 0.1], [0.2, 0.8]])
    labels = np.array([0, 1])
    assert negative_log_likelihood(probabilities, labels) < 0.2
    assert brier_score(probabilities, labels) < 0.05
    assert expected_calibration_error(probabilities, labels, bins=2) >= 0.0
    report = calibration_report(probabilities, labels, bins=2)
    assert set(report) == {"ece", "nll", "brier"}


def test_subgroup_summary() -> None:
    groups = fitzpatrick_group(np.array([2, 3, 4, 6]))
    assert groups.tolist() == [0, 0, 1, 1]
    summary = metric_by_group(np.array([1.0, 3.0, 5.0, 7.0]), groups)
    assert summary["light"] == 2.0
    assert summary["dark"] == 6.0
    assert summary["gap"] == 4.0
    stats = gap_statistics(np.array([1.0, 3.0, 5.0, 7.0]), groups, draws=100, seed=0)
    assert stats["gap"] == 4.0


def test_bootstrap_is_seeded() -> None:
    values = np.arange(20, dtype=np.float64)
    first = mean_interval(values, draws=200, seed=4)
    second = mean_interval(values, draws=200, seed=4)
    assert first == second
    left = np.arange(10, dtype=np.float64)
    right = left + 1.0
    lower, upper = paired_mean_difference_interval(left, right, draws=100, seed=1)
    assert upper < 0.0


def test_decomposition_reconstructs_term_error() -> None:
    predicted = np.array([2.0, 3.0, 2.0, 4.0])
    reference = np.array([2.0, 3.0, 1.0, 4.0])
    predicted_grades = np.array(
        [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [1.0, 2.0, 1.0], [3.0, 2.0, 2.0]]
    )
    reference_grades = np.array(
        [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [0.0, 2.0, 1.0], [3.0, 2.0, 2.0]]
    )
    result = decompose_regions(
        predicted, reference, predicted_grades, reference_grades, np.array([0, 1, 2, 3])
    )
    assert abs(sum(result.contribution) - 0.25) < 1e-9
    assert abs(sum(result.share) - 1.0) < 1e-9


def test_severity_strata() -> None:
    reference = np.array([5.0, 15.0, 25.0])
    prediction = np.array([6.0, 16.0, 26.0])
    strata = severity_strata(reference, prediction)
    assert set(strata) == {"mild", "moderate", "severe"}
    assert strata["mild"]["mae"] == 1.0
