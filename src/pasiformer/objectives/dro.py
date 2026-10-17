"""Group-distributionally-robust session objective, Sec. 2.5 and 3.5."""

from __future__ import annotations

import torch
from torch import Tensor


class GroupDRO:
    def __init__(self, groups: int = 2, eta: float = 0.1) -> None:
        if groups < 2:
            raise ValueError("at least two groups are required")
        if eta <= 0.0:
            raise ValueError("eta must be positive")
        self.eta = eta
        self.weights = torch.full((groups,), 1.0 / groups, dtype=torch.float32)

    def loss(self, per_session: Tensor, groups: Tensor) -> Tensor:
        if per_session.ndim != 1 or groups.shape != per_session.shape:
            raise ValueError("per_session and groups must be one-dimensional and aligned")
        device = per_session.device
        detached = per_session.detach()
        totals = torch.zeros(self.weights.numel(), device=device, dtype=detached.dtype)
        counts = torch.zeros_like(totals)
        for index in range(self.weights.numel()):
            mask = groups.eq(index)
            if bool(mask.any()):
                totals[index] = detached[mask].mean()
                counts[index] = 1.0
        with torch.no_grad():
            present = counts.gt(0)
            current = self.weights.to(device=device, dtype=detached.dtype)
            exponent = torch.zeros_like(current)
            exponent[present] = self.eta * totals[present]
            exponent = exponent - exponent.max()
            updated = current * torch.exp(exponent)
            updated = torch.where(present, updated, current)
            updated = updated / updated.sum().clamp_min(1e-12)
            self.weights = updated.detach().to("cpu")
            effective = torch.where(present, updated, torch.zeros_like(updated))
            effective = effective / effective.sum().clamp_min(1e-12)
        group_losses = []
        for index in range(self.weights.numel()):
            mask = groups.eq(index)
            if bool(mask.any()):
                group_losses.append(per_session[mask].mean() * effective[index])
        if not group_losses:
            return per_session.mean() * 0.0
        return torch.stack(group_losses).sum()

    def state(self) -> list[float]:
        return [float(value) for value in self.weights.tolist()]
