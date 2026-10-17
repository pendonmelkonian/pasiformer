"""Lightweight mask decoder over the last encoder blocks, Sec. 2.4."""

from __future__ import annotations

from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ConvNormAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        groups = 8
        while groups > 1 and out_channels % groups != 0:
            groups //= 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return cast(Tensor, self.block(inputs))


class MaskDecoder(nn.Module):
    def __init__(
        self,
        channels: int | tuple[int, ...],
        grid: int,
        image_size: int,
        steps: int = 4,
        base_dim: int = 256,
    ) -> None:
        super().__init__()
        if steps != 4:
            raise ValueError("the decoder uses four upsampling steps")
        self.grid = grid
        self.image_size = image_size
        widths = (base_dim, base_dim // 2, base_dim // 4, base_dim // 8)
        channel_tuple: tuple[int, int, int, int]
        if isinstance(channels, int):
            channel_tuple = (channels, channels, channels, channels)
        else:
            if len(channels) != 4:
                raise ValueError("four encoder levels are required")
            channel_tuple = (channels[0], channels[1], channels[2], channels[3])
        self.projections: nn.ModuleList = nn.ModuleList(
            [nn.Conv2d(channel, widths[0], 1) for channel in channel_tuple]
        )
        self.stages: nn.ModuleList = nn.ModuleList()
        running = widths[0]
        for index, width in enumerate(widths):
            stage_input = running if index == 3 else running + widths[0]
            self.stages.append(ConvNormAct(stage_input, width))
            running = width
        self.head: nn.Conv2d = nn.Conv2d(widths[-1], 1, 1)
        self.alpha = nn.Parameter(torch.zeros(1, 1, 1, 1))

    def forward(self, pyramid: tuple[Tensor, ...]) -> Tensor:
        if len(pyramid) != 4:
            raise ValueError("mask decoder needs four feature levels")
        levels = [
            (
                F.adaptive_avg_pool2d(level, (self.grid, self.grid))
                if level.shape[-2:] != (self.grid, self.grid)
                else level
            )
            for level in pyramid
        ]
        projected = [
            projection(level) for projection, level in zip(self.projections, levels, strict=True)
        ]
        features = projected[3]
        size = self.grid
        for index in range(4):
            size *= 2
            features = F.interpolate(
                features, size=(size, size), mode="bilinear", align_corners=False
            )
            if index < 3:
                skip = projected[2 - index]
                if skip.shape[-2:] != (size, size):
                    skip = F.interpolate(
                        skip, size=(size, size), mode="bilinear", align_corners=False
                    )
                features = torch.cat((features, skip), dim=1)
            features = self.stages[index](features)
        logits = cast(Tensor, self.head(features))
        if logits.shape[-2:] != (self.image_size, self.image_size):
            logits = F.interpolate(
                logits,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )
        return logits
