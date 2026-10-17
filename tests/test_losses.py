"""Objective terms."""

from __future__ import annotations

import torch

from pasiformer.measure.agreement import agreement_report, mean_absolute_error
from pasiformer.objectives.area import area_loss
from pasiformer.objectives.region import region_loss
from pasiformer.objectives.segmentation import (
    bce_loss,
    dice_coefficient,
    dice_loss,
    segmentation_loss,
)


def test_dice_is_one_for_identical_masks() -> None:
    mask = torch.zeros(2, 1, 8, 8)
    mask[:, :, 2:6, 2:6] = 1.0
    assert torch.allclose(dice_coefficient(mask, mask), torch.ones(2), atol=1e-5)


def test_dice_loss_is_zero_for_perfect_prediction() -> None:
    mask = torch.zeros(1, 1, 8, 8)
    mask[:, :, 2:6, 2:6] = 1.0
    logits = torch.where(mask > 0.5, torch.full_like(mask, 20.0), torch.full_like(mask, -20.0))
    loss = dice_loss(torch.sigmoid(logits), mask, torch.ones(1, dtype=torch.bool))
    assert float(loss) < 1e-6


def test_bce_ignores_invalid_samples() -> None:
    logits = torch.zeros(2, 1, 4, 4)
    target = torch.ones(2, 1, 4, 4)
    loss = bce_loss(logits, target, torch.tensor([True, False]))
    assert abs(float(loss) - 0.6931) < 1e-3


def test_segmentation_loss_combines_terms() -> None:
    logits = torch.zeros(1, 1, 4, 4)
    target = torch.ones(1, 1, 4, 4)
    total, dice, bce = segmentation_loss(logits, target, torch.ones(1, dtype=torch.bool))
    assert torch.isfinite(total)
    assert total >= dice
    assert total >= bce


def test_area_loss_masks_unknown_fraction() -> None:
    rho = torch.tensor([1.0 / 6.0, 0.9])
    band = torch.tensor([1.0, 5.4])
    target = torch.tensor([1.0 / 6.0, 0.1])
    valid = torch.tensor([True, False])
    total, fraction, band_term = area_loss(rho, band, target, valid)
    assert float(fraction) < 1e-6
    assert float(band_term) < 1e-6


def test_region_loss_ignores_unknown_labels() -> None:
    logits = torch.zeros(2, 5)
    labels = torch.tensor([0, 4])
    loss = region_loss(logits, labels, torch.tensor([True, False]))
    assert abs(float(loss) - 1.6094) < 1e-3


def test_agreement_report_identity() -> None:
    values = torch.tensor([1.0, 2.0, 3.0])
    report = agreement_report(values.numpy(), values.numpy())
    assert report["mae"] == 0.0
    assert abs(report["ccc"] - 1.0) < 1e-9
    assert report["within2"] == 1.0


def test_mae_matches_definition() -> None:
    reference = torch.tensor([1.0, 2.0])
    prediction = torch.tensor([2.0, 4.0])
    assert mean_absolute_error(reference.numpy(), prediction.numpy()) == 1.5
