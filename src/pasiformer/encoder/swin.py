"""Shifted-window transformer encoder for the comparison ladder, Sec. 2.8."""

from __future__ import annotations

from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from pasiformer.encoder.vit import EncoderOutput


def window_partition(features: Tensor, window: int) -> Tensor:
    batch, height, width, channels = features.shape
    features = features.reshape(batch, height // window, window, width // window, window, channels)
    windows = features.permute(0, 1, 3, 2, 4, 5).reshape(-1, window * window, channels)
    return windows


def window_reverse(windows: Tensor, window: int, height: int, width: int) -> Tensor:
    batch = int(windows.shape[0] / (height * width / window / window))
    features = windows.reshape(batch, height // window, width // window, window, window, -1)
    return features.permute(0, 1, 3, 2, 4, 5).reshape(batch, height, width, -1)


class WindowAttention(nn.Module):
    relative_index: Tensor

    def __init__(self, dim: int, heads: int, window: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim**-0.5
        self.window = window
        self.qkv: nn.Linear = nn.Linear(dim, dim * 3, bias=True)
        self.projection: nn.Linear = nn.Linear(dim, dim)
        self.relative_bias: nn.Parameter = nn.Parameter(torch.zeros((2 * window - 1) ** 2, heads))
        coordinates = torch.stack(
            torch.meshgrid(torch.arange(window), torch.arange(window), indexing="ij")
        ).flatten(1)
        offsets = coordinates[:, :, None] - coordinates[:, None, :]
        offsets = offsets.permute(1, 2, 0).contiguous()
        offsets[:, :, 0] += window - 1
        offsets[:, :, 1] += window - 1
        offsets[:, :, 0] *= 2 * window - 1
        self.register_buffer("relative_index", offsets.sum(-1), persistent=False)
        nn.init.trunc_normal_(self.relative_bias, std=0.02)

    def forward(self, tokens: Tensor, mask: Tensor | None = None) -> Tensor:
        batch, count, dim = tokens.shape
        qkv = self.qkv(tokens).reshape(batch, count, 3, self.heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key, value = qkv[0], qkv[1], qkv[2]
        attention = (query @ key.transpose(-2, -1)) * self.scale
        bias = self.relative_bias[self.relative_index.reshape(-1)].reshape(count, count, self.heads)
        attention = attention + bias.permute(2, 0, 1).unsqueeze(0)
        if mask is not None:
            windows = mask.shape[0]
            attention = attention.reshape(batch // windows, windows, self.heads, count, count)
            attention = attention + mask.unsqueeze(1).unsqueeze(0)
            attention = attention.reshape(batch, self.heads, count, count)
        attention = attention.softmax(dim=-1)
        merged = (attention @ value).transpose(1, 2).reshape(batch, count, dim)
        return cast(Tensor, self.projection(merged))


class SwinBlock(nn.Module):
    def __init__(self, dim: int, heads: int, window: int, shift: int, ratio: float = 4.0) -> None:
        super().__init__()
        self.window = window
        self.shift = shift
        self.norm1: nn.LayerNorm = nn.LayerNorm(dim)
        self.attention: WindowAttention = WindowAttention(dim, heads, window)
        self.norm2: nn.LayerNorm = nn.LayerNorm(dim)
        self.mlp: nn.Sequential = nn.Sequential(
            nn.Linear(dim, int(dim * ratio)),
            nn.GELU(),
            nn.Linear(int(dim * ratio), dim),
        )

    def forward(self, features: Tensor, height: int, width: int, mask: Tensor | None) -> Tensor:
        batch, _, channels = features.shape
        shortcut = features
        tokens = self.norm1(features).reshape(batch, height, width, channels)
        if self.shift > 0:
            tokens = torch.roll(tokens, shifts=(-self.shift, -self.shift), dims=(1, 2))
        pad_h = (self.window - height % self.window) % self.window
        pad_w = (self.window - width % self.window) % self.window
        if pad_h or pad_w:
            tokens = F.pad(tokens, (0, 0, 0, pad_w, 0, pad_h))
        padded_h, padded_w = height + pad_h, width + pad_w
        windows = window_partition(tokens, self.window)
        attended = self.attention(windows, mask)
        tokens = window_reverse(attended, self.window, padded_h, padded_w)
        tokens = tokens[:, :height, :width, :].reshape(batch, height * width, channels)
        if self.shift > 0:
            shifted = tokens.reshape(batch, height, width, channels)
            shifted = torch.roll(shifted, shifts=(self.shift, self.shift), dims=(1, 2))
            tokens = shifted.reshape(batch, height * width, channels)
        features = shortcut + tokens
        features = features + self.mlp(self.norm2(features))
        return features


def build_shift_mask(
    height: int, width: int, window: int, shift: int, device: torch.device
) -> Tensor | None:
    if shift == 0:
        return None
    padded_h = ((height + window - 1) // window) * window
    padded_w = ((width + window - 1) // window) * window
    mask = torch.zeros((1, padded_h, padded_w, 1), device=device)
    height_slices = (slice(0, -window), slice(-window, -shift), slice(-shift, None))
    width_slices = (slice(0, -window), slice(-window, -shift), slice(-shift, None))
    counter = 0
    for height_slice in height_slices:
        for width_slice in width_slices:
            mask[:, height_slice, width_slice, :] = counter
            counter += 1
    mask = window_partition(mask, window).squeeze(-1)
    mask = mask.unsqueeze(1) - mask.unsqueeze(2)
    mask = torch.where(mask != 0, torch.full_like(mask, -100.0), mask)
    return mask


class PatchMerging(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm: nn.LayerNorm = nn.LayerNorm(4 * dim)
        self.reduction: nn.Linear = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, features: Tensor, height: int, width: int) -> tuple[Tensor, int, int]:
        batch = features.shape[0]
        grid = features.reshape(batch, height, width, -1)
        if height % 2 == 1 or width % 2 == 1:
            grid = F.pad(grid, (0, 0, 0, width % 2, 0, height % 2))
            height += height % 2
            width += width % 2
        grid = grid.reshape(batch, height // 2, 2, width // 2, 2, -1)
        grid = grid.permute(0, 1, 3, 2, 4, 5).reshape(
            batch, height // 2, width // 2, 4 * grid.shape[-1]
        )
        merged = self.reduction(self.norm(grid))
        return merged.reshape(batch, (height // 2) * (width // 2), -1), height // 2, width // 2


class SwinStage(nn.Module):
    def __init__(self, dim: int, depth: int, heads: int, window: int, downsample: bool) -> None:
        super().__init__()
        self.blocks: nn.ModuleList = nn.ModuleList(
            [
                SwinBlock(dim, heads, window, 0 if index % 2 == 0 else window // 2)
                for index in range(depth)
            ]
        )
        self.downsample: PatchMerging | None = PatchMerging(dim) if downsample else None
        self.window = window

    def forward(self, features: Tensor, height: int, width: int) -> tuple[Tensor, int, int, Tensor]:
        for raw_block in self.blocks:
            block = cast(SwinBlock, raw_block)
            mask = build_shift_mask(height, width, self.window, block.shift, features.device)
            features = block(features, height, width, mask)
        stage_map = features.transpose(1, 2).reshape(features.shape[0], -1, height, width)
        if self.downsample is not None:
            features, height, width = self.downsample(features, height, width)
        return features, height, width, stage_map


class SwinEncoder(nn.Module):
    def __init__(
        self,
        dim: int = 128,
        depths: tuple[int, ...] = (2, 2, 18, 2),
        heads: tuple[int, ...] = (4, 8, 16, 32),
        window: int = 7,
        patch_size: int = 4,
    ) -> None:
        super().__init__()
        self.patch: nn.Conv2d = nn.Conv2d(3, dim, patch_size, stride=patch_size)
        self.stages: nn.ModuleList = nn.ModuleList()
        for index, depth in enumerate(depths):
            self.stages.append(
                SwinStage(
                    dim * (2**index),
                    depth,
                    heads[index],
                    window,
                    downsample=index < len(depths) - 1,
                )
            )
        self.out_channels = dim * (2 ** (len(depths) - 1))
        self.pyramid_channels = tuple(dim * (2**index) for index in range(len(depths)))

    def forward(self, images: Tensor) -> EncoderOutput:
        features = self.patch(images)
        height, width = features.shape[-2:]
        tokens = features.flatten(2).transpose(1, 2)
        pyramid: list[Tensor] = []
        for stage in self.stages:
            tokens, height, width, stage_map = stage(tokens, height, width)
            pyramid.append(stage_map)
        return EncoderOutput(tokens=tokens, pyramid=tuple(pyramid), channels=self.out_channels)
