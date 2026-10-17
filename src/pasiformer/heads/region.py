"""Region classification head, Sec. 2.3."""

from __future__ import annotations

from typing import cast

from torch import Tensor, nn


class RegionHead(nn.Module):
    def __init__(self, embed_dim: int, classes: int = 5) -> None:
        super().__init__()
        self.projection: nn.Linear = nn.Linear(embed_dim, classes)

    def forward(self, embedding: Tensor) -> Tensor:
        return cast(Tensor, self.projection(embedding))
