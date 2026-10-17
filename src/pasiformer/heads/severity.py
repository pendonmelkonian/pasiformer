"""Adaptive severity token and shared embedding, Sec. 2.4."""

from __future__ import annotations

from typing import cast

import torch
from torch import Tensor, nn


class SeverityToken(nn.Module):
    def __init__(
        self, encoder_dim: int, embed_dim: int = 256, heads: int = 8, layers: int = 1
    ) -> None:
        super().__init__()
        if embed_dim % heads != 0:
            raise ValueError("embed_dim must be divisible by heads")
        self.token: nn.Parameter = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.token, std=0.02)
        self.input: nn.Module = (
            nn.Linear(encoder_dim, embed_dim) if encoder_dim != embed_dim else nn.Identity()
        )
        self.blocks: nn.ModuleList = nn.ModuleList(
            [
                nn.TransformerDecoderLayer(
                    embed_dim, heads, 4 * embed_dim, batch_first=True, norm_first=True, dropout=0.0
                )
                for _ in range(layers)
            ]
        )
        self.norm: nn.LayerNorm = nn.LayerNorm(embed_dim)

    def forward(self, tokens: Tensor) -> Tensor:
        memory = cast(Tensor, self.input(tokens))
        query = self.token.expand(memory.shape[0], -1, -1)
        for block in self.blocks:
            query = cast(Tensor, block(query, memory))
        return cast(Tensor, self.norm(query[:, 0]))
