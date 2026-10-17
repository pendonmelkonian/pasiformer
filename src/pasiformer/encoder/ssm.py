"""Gated state-space U-Net used as the segmentation specialist, Sec. 2.8."""

from __future__ import annotations

from typing import cast

import torch
from torch import Tensor, nn

from pasiformer.encoder.vit import EncoderOutput


def selective_scan(signal: Tensor, decay: Tensor, gate: Tensor) -> Tensor:
    if signal.shape != decay.shape or signal.shape != gate.shape:
        raise ValueError("scan inputs must share a shape")
    state = torch.zeros_like(signal[..., 0])
    outputs: list[Tensor] = []
    for step in range(signal.shape[-1]):
        state = decay[..., step] * state + gate[..., step] * signal[..., step]
        outputs.append(state)
    return torch.stack(outputs, dim=-1)


class GatedScan2D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.depthwise: nn.Conv2d = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.project: nn.Linear = nn.Linear(channels, channels * 4)
        self.output: nn.Linear = nn.Linear(channels, channels)
        self.norm: nn.LayerNorm = nn.LayerNorm(channels)

    def _scan_axis(self, features: Tensor) -> Tensor:
        batch, channels, height, width = features.shape
        flat = features.reshape(batch, channels, height * width).transpose(1, 2)
        projected = self.project(flat)
        signal, gate, decay, skip = projected.chunk(4, dim=-1)
        decay = torch.sigmoid(decay)
        gate = torch.sigmoid(gate)
        scanned = selective_scan(
            signal.transpose(1, 2), decay.transpose(1, 2), gate.transpose(1, 2)
        )
        scanned = scanned.transpose(1, 2) + skip
        return cast(Tensor, scanned.transpose(1, 2).reshape(batch, channels, height, width))

    def forward(self, features: Tensor) -> Tensor:
        residual = features
        local = self.depthwise(features)
        local = torch.nn.functional.silu(local).permute(0, 2, 3, 1)
        horizontal = self._scan_axis(local.permute(0, 3, 1, 2))
        vertical = self._scan_axis(horizontal.transpose(2, 3)).transpose(2, 3)
        merged = self.norm(vertical.permute(0, 2, 3, 1) + local)
        merged = self.output(merged).permute(0, 3, 1, 2)
        return cast(Tensor, residual + merged)


class GatedStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, blocks: int = 2) -> None:
        super().__init__()
        self.stem: nn.Sequential = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )
        self.blocks: nn.Sequential = nn.Sequential(
            *[GatedScan2D(out_channels) for _ in range(blocks)]
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return cast(Tensor, self.blocks(self.stem(inputs)))


class GatedStateSpaceUNet(nn.Module):
    def __init__(self, width: int = 48, depth: int = 4) -> None:
        super().__init__()
        channels = [width * (2**index) for index in range(depth)]
        self.stages: nn.ModuleList = nn.ModuleList()
        current = 3
        for channel in channels:
            self.stages.append(GatedStage(current, channel))
            current = channel
        self.pool: nn.MaxPool2d = nn.MaxPool2d(2)
        self.bottleneck: GatedStage = GatedStage(channels[-1], channels[-1] * 2, blocks=2)
        self.out_channels = channels[-1] * 2
        self.pyramid_channels = (channels[0], channels[1], channels[2], self.out_channels)

    def forward(self, images: Tensor) -> EncoderOutput:
        features = images
        pyramid: list[Tensor] = []
        for stage in self.stages:
            features = stage(features)
            pyramid.append(features)
            features = self.pool(features)
        features = self.bottleneck(features)
        pyramid[-1] = features
        return EncoderOutput(
            tokens=features.flatten(2).transpose(1, 2),
            pyramid=tuple(pyramid[-4:]),
            channels=self.out_channels,
        )
