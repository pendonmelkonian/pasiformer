"""Evaluation report for one trained configuration."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from pasiformer.conformal.selective import SelectiveRule
from pasiformer.conformal.split import SplitConformal, residual_scores
from pasiformer.eval.predict import SessionPrediction
from pasiformer.measure.agreement import agreement_report
from pasiformer.measure.bootstrap import mean_interval
from pasiformer.measure.calibration import calibration_report
from pasiformer.measure.conformal import aurc, coverage, selective_risk, width_summary
from pasiformer.measure.decomposition import decompose_regions, severity_strata
from pasiformer.measure.ordinal import ordinal_report
from pasiformer.measure.segmentation import SegmentationSummary
from pasiformer.measure.subgroup import gap_statistics, metric_by_group
from pasiformer.pasi.regions import GUIDELINE_WEIGHTS
from pasiformer.shared.config import ExperimentConfig


def _finite(values: NDArray[np.float64]) -> NDArray[np.float64]:
    return values[np.isfinite(values)]


def evaluate_predictions(
    test: SessionPrediction,
    validation: SessionPrediction | None,
    config: ExperimentConfig,
) -> dict[str, object]:
    errors = np.abs(test.predicted - test.reference)
    agreement: dict[str, Any] = dict(agreement_report(test.reference, test.predicted))
    agreement["mae_ci"] = list(mean_interval(errors, draws=1000, seed=config.train.seed))
    agreement["n_sessions"] = int(errors.size)
    agreement["partial_sessions"] = int(test.partial.sum())
    segmentation = {
        "dice": float(np.mean(_finite(test.dice))) if test.dice.size else float("nan"),
        "iou": float(np.mean(_finite(test.iou))) if test.iou.size else float("nan"),
        "boundary_f1": (
            float(np.mean(_finite(test.boundary))) if test.boundary.size else float("nan")
        ),
        "hausdorff95": (
            float(np.mean(_finite(test.hausdorff))) if test.hausdorff.size else float("nan")
        ),
        "n_plaques": int(np.isfinite(test.dice).sum()),
    }
    ordinal: dict[str, object] = {}
    calibration: dict[str, object] = {}
    if test.predicted_labels.size:
        observed = test.observed
        per_sign: list[dict[str, object]] = []
        per_calibration: list[dict[str, float]] = []
        for index, name in enumerate(("erythema", "induration", "desquamation")):
            valid = observed & np.isfinite(test.predicted_grades[:, index])
            digits = ordinal_report(
                test.reference_grades[valid, index], test.predicted_labels[valid, index]
            )
            digits["sign"] = name
            per_sign.append(digits)
            probabilities = test.grade_probabilities[valid, index, :]
            labels = test.reference_grades[valid, index]
            per_calibration.append(
                calibration_report(probabilities, labels, config.calibration.bins)
            )
        ordinal["per_sign"] = per_sign
        ordinal["mean_grade_mae"] = float(np.mean([item["grade_mae"] for item in per_sign]))
        ordinal["mean_qwk"] = float(np.mean([item["qwk"] for item in per_sign]))
        ordinal["mean_within_one"] = float(np.mean([item["within_one"] for item in per_sign]))
        calibration = {
            "ece": float(np.mean([item["ece"] for item in per_calibration])),
            "nll": float(np.mean([item["nll"] for item in per_calibration])),
            "brier": float(np.mean([item["brier"] for item in per_calibration])),
        }
    conformal: dict[str, object] = {}
    if validation is not None and validation.predicted.size and test.predicted.size:
        calibrated = SplitConformal.calibrate(
            residual_scores(validation.reference, validation.predicted),
            config.calibration.alpha,
            config.calibration.tolerance,
        )
        interval = calibrated.interval(test.predicted)
        widths = interval.width
        coverage_value = coverage(interval.lower, interval.upper, test.reference)
        selective = selective_risk(errors, widths, config.calibration.tolerance)
        rule = SelectiveRule.calibrate(widths, config.calibration.selective_alpha)
        selective_construction = rule.summary(widths, errors)
        conformal = {
            "alpha": config.calibration.alpha,
            "quantile": calibrated.quantile,
            "coverage": coverage_value,
            "coverage_gap": coverage_value - (1.0 - config.calibration.alpha),
            "mean_width": width_summary(interval.lower, interval.upper)["mean_width"],
            "median_width": width_summary(interval.lower, interval.upper)["median_width"],
            "abstention": selective["abstention"],
            "selective_mae": selective["selective_mae"],
            "selective_threshold": rule.threshold,
            "selective_abstention": selective_construction["abstention"],
            "selective_construction_mae": selective_construction["selective_mae"],
            "aurc": aurc(errors, widths),
        }
    subgroup: dict[str, object] = {}
    if test.tone_group.size and np.unique(test.tone_group).size > 1:
        subgroup["pasi"] = gap_statistics(
            errors, test.tone_group, draws=1000, seed=config.train.seed
        )
        subgroup["worst_group_error"] = max(
            float(np.mean(errors[test.tone_group == 0])),
            float(np.mean(errors[test.tone_group == 1])),
        )
        if test.predicted_labels.size:
            observed = test.observed
            erythema_error = np.abs(test.predicted_grades[:, 0] - test.reference_grades[:, 0])
            session_tone = test.tone_group[test.plaque_session]
            valid = observed & np.isfinite(erythema_error)
            if np.unique(session_tone[valid]).size > 1:
                subgroup["erythema"] = gap_statistics(
                    erythema_error[valid], session_tone[valid], draws=1000, seed=config.train.seed
                )
            if np.isfinite(test.dice).any():
                dice_values = test.dice[np.isfinite(test.dice)]
                dice_sessions = test.plaque_session[test.observed][np.isfinite(test.dice)]
                if np.unique(test.tone_group[dice_sessions]).size > 1:
                    subgroup["dice"] = metric_by_group(dice_values, test.tone_group[dice_sessions])
    decomposition: dict[str, object] = {}
    plaque_valid = test.observed & test.area_valid & test.region_valid
    if bool(plaque_valid.any()):
        decomposition = decompose_regions(
            test.predicted_band[plaque_valid],
            test.reference_band[plaque_valid],
            test.predicted_grades[plaque_valid],
            test.reference_grades[plaque_valid].astype(np.float64),
            test.regions[plaque_valid],
            GUIDELINE_WEIGHTS,
        ).as_dict()
    strata = severity_strata(test.reference, test.predicted) if test.reference.size else {}
    pasi_summary = subgroup.get("pasi")
    tone_gap = pasi_summary.get("gap") if isinstance(pasi_summary, dict) else None
    summary = {
        "mae": agreement["mae"],
        "ccc": agreement["ccc"],
        "within1": agreement["within1"],
        "within2": agreement["within2"],
        "dice": segmentation["dice"],
        "coverage": conformal.get("coverage"),
        "tone_gap": tone_gap,
    }
    return {
        "name": config.name,
        "variant": config.variant,
        "summary": summary,
        "agreement": agreement,
        "segmentation": segmentation,
        "ordinal": ordinal,
        "calibration": calibration,
        "conformal": conformal,
        "subgroup": subgroup,
        "decomposition": decomposition,
        "severity": strata,
        "counts": {
            "sessions": int(test.predicted.size),
            "plaques": int(test.observed.size),
            "masked_plaques": int(np.isfinite(test.dice).sum()),
        },
    }


def segmentation_summary(
    dice: NDArray[np.float64],
    iou: NDArray[np.float64],
    boundary: NDArray[np.float64],
    hausdorff: NDArray[np.float64],
) -> SegmentationSummary:
    return SegmentationSummary(
        dice=float(np.mean(_finite(dice))),
        iou=float(np.mean(_finite(iou))),
        boundary_f1=float(np.mean(_finite(boundary))),
        hausdorff95=float(np.mean(_finite(hausdorff))),
    )
