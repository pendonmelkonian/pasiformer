"""Ordinal sign heads with monotone thresholds, Sec. 2.3-2.4 and Table A1."""

from __future__ import annotations

from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class OrdinalHead(nn.Module):
    def __init__(self, embed_dim: int, grades: int = 5) -> None:
        super().__init__()
        if grades < 2:
            raise ValueError("at least two grades are required")
        self.grades = grades
        self.projection: nn.Linear = nn.Linear(embed_dim, 1, bias=False)
        self.raw = nn.Parameter(torch.zeros(grades - 1))
        self.bias = nn.Parameter(torch.zeros(1))

    def thresholds(self) -> Tensor:
        first = self.raw[0]
        increments = F.softplus(self.raw[1:])
        return torch.cat((first.unsqueeze(0), first + torch.cumsum(increments, dim=0)), dim=0)

    def logits(self, embedding: Tensor) -> Tensor:
        return cast(Tensor, self.projection(embedding)) - self.thresholds().unsqueeze(0)

    def survival(self, embedding: Tensor) -> Tensor:
        return torch.sigmoid(self.logits(embedding))

    def probabilities(self, embedding: Tensor) -> Tensor:
        survival = self.survival(embedding)
        scale = survival.new_ones(survival.shape[0], 1)
        first = scale - survival[:, :1]
        middle = survival[:, :-1] - survival[:, 1:]
        last = survival[:, -1:]
        return torch.cat((first, middle, last), dim=1).clamp_min(0.0)

    def expectation(self, embedding: Tensor) -> Tensor:
        return self.survival(embedding).sum(dim=1)


class NominalHead(nn.Module):
    def __init__(self, embed_dim: int, grades: int = 5) -> None:
        super().__init__()
        self.projection: nn.Linear = nn.Linear(embed_dim, grades)

    def logits(self, embedding: Tensor) -> Tensor:
        return cast(Tensor, self.projection(embedding))

    def probabilities(self, embedding: Tensor) -> Tensor:
        return torch.softmax(self.logits(embedding), dim=-1)

    def expectation(self, embedding: Tensor) -> Tensor:
        grades = torch.arange(
            self.projection.out_features, device=embedding.device, dtype=embedding.dtype
        )
        return (self.probabilities(embedding) * grades.unsqueeze(0)).sum(dim=1)


class SignBank(nn.Module):
    def __init__(
        self, embed_dim: int, signs: int = 3, grades: int = 5, ordinal: bool = True
    ) -> None:
        super().__init__()
        head_type = OrdinalHead if ordinal else NominalHead
        self.heads: nn.ModuleList = nn.ModuleList(
            [head_type(embed_dim, grades) for _ in range(signs)]
        )
        self.ordinal = ordinal

    def head_items(self) -> list[OrdinalHead | NominalHead]:
        return [cast(OrdinalHead | NominalHead, head) for head in self.heads]

    def logits(self, embedding: Tensor) -> Tensor:
        return torch.stack([head.logits(embedding) for head in self.head_items()], dim=1)

    def probabilities(self, embedding: Tensor) -> Tensor:
        return torch.stack([head.probabilities(embedding) for head in self.head_items()], dim=1)

    def expectation(self, embedding: Tensor) -> Tensor:
        return torch.stack([head.expectation(embedding) for head in self.head_items()], dim=1)

    def survival(self, embedding: Tensor) -> Tensor:
        if not self.ordinal:
            cumulative = torch.cumsum(self.probabilities(embedding).flip(-1), dim=-1).flip(-1)
            return cumulative[:, :, 1:]
        return torch.stack(
            [cast(OrdinalHead, head).survival(embedding) for head in self.head_items()], dim=1
        )


def ordinal_targets(grades: Tensor, levels: int = 4) -> Tensor:
    if grades.ndim != 1:
        raise ValueError("grades must be one-dimensional")
    steps = torch.arange(levels, device=grades.device).unsqueeze(0)
    return (grades.unsqueeze(1) > steps).to(torch.float32)


def ordinal_loss(logits: Tensor, grades: Tensor, valid: Tensor) -> Tensor:
    targets = ordinal_targets(grades, logits.shape[1])
    losses = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    losses = losses.mean(dim=-1)
    weight = valid.to(losses.dtype)
    denominator = weight.sum().clamp_min(1.0)
    return (losses * weight).sum() / denominator


def nominal_loss(logits: Tensor, grades: Tensor, valid: Tensor) -> Tensor:
    losses = F.cross_entropy(logits, grades, reduction="none")
    weight = valid.to(losses.dtype)
    return (losses * weight).sum() / weight.sum().clamp_min(1.0)
