"""Area supervision from the consensus mask fraction, Sec. 2.2 and 2.5."""

from __future__ import annotations

from torch import Tensor
from torch.nn import functional as F

from pasiformer.pasi.area import band_from_fraction


def area_loss(
    rho: Tensor,
    band: Tensor,
    target_fraction: Tensor,
    valid: Tensor,
    band_weight: float = 0.5,
    max_band: int = 6,
) -> tuple[Tensor, Tensor, Tensor]:
    weight = valid.to(rho.dtype)
    fraction_error = F.smooth_l1_loss(rho, target_fraction, reduction="none", beta=0.05)
    fraction_term = (fraction_error * weight).sum() / weight.sum().clamp_min(1.0)
    reference_band = band_from_fraction(target_fraction.clamp(0.0, 1.0), max_band)
    band_error = F.smooth_l1_loss(band, reference_band, reduction="none", beta=0.5)
    band_term = (band_error * weight).sum() / weight.sum().clamp_min(1.0)
    return fraction_term + band_weight * band_term, fraction_term, band_term
