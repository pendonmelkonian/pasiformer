"""Skin-tone adversarial branch with gradient reversal, Sec. 2.5."""

from __future__ import annotations

from typing import Any, cast

from torch import Tensor, nn
from torch.autograd import Function
from torch.nn import functional as F


class _Reversal(Function):
    @staticmethod
    def forward(ctx: Any, inputs: Tensor, coefficient: float) -> Tensor:
        ctx.coefficient = coefficient
        return inputs.clone()

    @staticmethod
    def backward(ctx: Any, gradient: Tensor) -> tuple[Tensor, None]:
        coefficient: float = ctx.coefficient
        return -coefficient * gradient, None


def gradient_reversal(inputs: Tensor, coefficient: float) -> Tensor:
    function = cast(Any, _Reversal.apply)
    return cast(Tensor, function(inputs, coefficient))


class ToneClassifier(nn.Module):
    def __init__(self, embed_dim: int, hidden: int = 128, groups: int = 2) -> None:
        super().__init__()
        self.network: nn.Sequential = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, groups),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return cast(Tensor, self.network(inputs))


def adversarial_loss(
    classifier: ToneClassifier,
    embedding: Tensor,
    groups: Tensor,
    valid: Tensor,
    coefficient: float = 1.0,
) -> Tensor:
    reversed_embedding = gradient_reversal(embedding, coefficient)
    logits = classifier(reversed_embedding)
    losses = F.cross_entropy(logits, groups, reduction="none")
    weight = valid.to(losses.dtype)
    return (losses * weight).sum() / weight.sum().clamp_min(1.0)
