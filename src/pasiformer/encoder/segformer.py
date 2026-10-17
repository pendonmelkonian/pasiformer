"""SegFormer MiT-B5 encoder for the comparison ladder, Sec. 2.8."""

from __future__ import annotations

from typing import cast

from torch import Tensor, nn

from pasiformer.encoder.vit import EncoderOutput


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_channels: int, channels: int, kernel: int, stride: int) -> None:
        super().__init__()
        self.projection: nn.Conv2d = nn.Conv2d(
            in_channels, channels, kernel, stride=stride, padding=kernel // 2, bias=False
        )
        self.norm: nn.LayerNorm = nn.LayerNorm(channels)

    def forward(self, inputs: Tensor) -> tuple[Tensor, int, int]:
        features = self.projection(inputs)
        height, width = features.shape[-2:]
        tokens = features.flatten(2).transpose(1, 2)
        return cast(Tensor, self.norm(tokens)), height, width


class EfficientAttention(nn.Module):
    def __init__(self, dim: int, heads: int, sr_ratio: int) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError("dim must be divisible by heads")
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim**-0.5
        self.query: nn.Linear = nn.Linear(dim, dim)
        self.key: nn.Linear = nn.Linear(dim, dim)
        self.value: nn.Linear = nn.Linear(dim, dim)
        self.projection: nn.Linear = nn.Linear(dim, dim)
        self.sr_ratio = sr_ratio
        self.sr: nn.Conv2d | None = None
        self.norm: nn.LayerNorm | None = None
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)

    def forward(self, tokens: Tensor, height: int, width: int) -> Tensor:
        batch, count, dim = tokens.shape
        query = (
            self.query(tokens).reshape(batch, count, self.heads, self.head_dim).permute(0, 2, 1, 3)
        )
        if self.sr_ratio > 1:
            spatial = tokens.transpose(1, 2).reshape(batch, dim, height, width)
            if self.norm is None or self.sr is None:
                raise RuntimeError("missing reduced attention module")
            reduced = self.norm(self.sr(spatial).flatten(2).transpose(1, 2))
        else:
            reduced = tokens
        key = self.key(reduced).reshape(batch, -1, self.heads, self.head_dim).permute(0, 2, 1, 3)
        value = (
            self.value(reduced).reshape(batch, -1, self.heads, self.head_dim).permute(0, 2, 1, 3)
        )
        attention = (query @ key.transpose(-2, -1)) * self.scale
        attention = attention.softmax(dim=-1)
        merged = (attention @ value).transpose(1, 2).reshape(batch, count, dim)
        return cast(Tensor, self.projection(merged))


class MixFFN(nn.Module):
    def __init__(self, dim: int, ratio: int = 4) -> None:
        super().__init__()
        hidden = dim * ratio
        self.fc1: nn.Linear = nn.Linear(dim, hidden)
        self.depthwise: nn.Conv2d = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.act = nn.GELU()
        self.fc2: nn.Linear = nn.Linear(hidden, dim)

    def forward(self, tokens: Tensor, height: int, width: int) -> Tensor:
        hidden = self.fc1(tokens)
        batch, _, dim = hidden.shape
        spatial = hidden.transpose(1, 2).reshape(batch, dim, height, width)
        spatial = self.act(self.depthwise(spatial))
        hidden = spatial.flatten(2).transpose(1, 2)
        return cast(Tensor, self.fc2(hidden))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, sr_ratio: int, ratio: int = 4) -> None:
        super().__init__()
        self.norm1: nn.LayerNorm = nn.LayerNorm(dim)
        self.attention: EfficientAttention = EfficientAttention(dim, heads, sr_ratio)
        self.norm2: nn.LayerNorm = nn.LayerNorm(dim)
        self.ffn: MixFFN = MixFFN(dim, ratio)

    def forward(self, tokens: Tensor, height: int, width: int) -> Tensor:
        tokens = tokens + self.attention(self.norm1(tokens), height, width)
        tokens = tokens + self.ffn(self.norm2(tokens), height, width)
        return tokens


class SegFormerEncoder(nn.Module):
    def __init__(
        self,
        dims: tuple[int, ...] = (64, 128, 320, 512),
        heads: tuple[int, ...] = (1, 2, 5, 8),
        depths: tuple[int, ...] = (3, 6, 40, 3),
        sr_ratios: tuple[int, ...] = (8, 4, 2, 1),
    ) -> None:
        super().__init__()
        self.stages: nn.ModuleList = nn.ModuleList()
        self.patches: nn.ModuleList = nn.ModuleList()
        in_channels = 3
        for index, dim in enumerate(dims):
            kernel = 7 if index == 0 else 3
            stride = 4 if index == 0 else 2
            self.patches.append(OverlapPatchEmbed(in_channels, dim, kernel, stride))
            blocks = [
                TransformerBlock(dim, heads[index], sr_ratios[index]) for _ in range(depths[index])
            ]
            self.stages.append(nn.ModuleList(blocks))
            in_channels = dim
        self.out_channels = dims[-1]
        self.pyramid_channels = tuple(dims)

    def forward(self, images: Tensor) -> EncoderOutput:
        features = images
        pyramid: list[Tensor] = []
        tokens = features
        for index in range(len(self.patches)):
            patch = cast(OverlapPatchEmbed, self.patches[index])
            stage = cast(nn.ModuleList, self.stages[index])
            tokens, height, width = patch(tokens)
            for block in stage:
                tokens = cast(TransformerBlock, block)(tokens, height, width)
            batch, _, dim = tokens.shape
            stage_map = tokens.transpose(1, 2).reshape(batch, dim, height, width)
            pyramid.append(stage_map)
            tokens = stage_map
        return EncoderOutput(
            tokens=tokens.flatten(2).transpose(1, 2),
            pyramid=tuple(pyramid),
            channels=self.out_channels,
        )


def build_segformer(width_scale: int = 1) -> SegFormerEncoder:
    dims = (64 * width_scale, 128 * width_scale, 320 * width_scale, 512 * width_scale)
    return SegFormerEncoder(dims=dims)
