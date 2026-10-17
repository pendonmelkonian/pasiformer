"""Low-rank adapters over a frozen projection, Sec. 2.4."""

from __future__ import annotations

import math
from typing import cast

import torch
from torch import Tensor, nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError("rank must be positive")
        self.base: nn.Linear = base
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        self.rank = rank
        self.scale = alpha / float(rank)
        self.down = nn.Parameter(torch.empty(rank, base.in_features))
        self.up = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def forward(self, inputs: Tensor) -> Tensor:
        frozen = cast(Tensor, self.base(inputs))
        update = (inputs @ self.down.transpose(0, 1)) @ self.up.transpose(0, 1)
        return frozen + self.scale * update

    def extra_repr(self) -> str:
        return f"rank={self.rank}, scale={self.scale:.3f}"


def inject_lora(
    module: nn.Module, rank: int, alpha: float, targets: tuple[str, ...] = ("qkv",)
) -> int:
    replaced = 0
    for name, child in list(module.named_children()):
        if name in targets and isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, rank, alpha))
            replaced += 1
        else:
            replaced += inject_lora(child, rank, alpha, targets)
    return replaced


def lora_parameters(module: nn.Module) -> list[nn.Parameter]:
    return [
        parameter for name, parameter in module.named_parameters() if name.endswith(("down", "up"))
    ]


def freeze_except_lora(module: nn.Module) -> None:
    for name, parameter in module.named_parameters():
        parameter.requires_grad = name.endswith(("down", "up"))
