"""Vision transformer encoder with register tokens and axial rotary positions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from pasiformer.encoder.lora import freeze_except_lora, inject_lora


@dataclass(frozen=True)
class EncoderOutput:
    tokens: Tensor
    pyramid: tuple[Tensor, ...]
    channels: int


class DropPath(nn.Module):
    def __init__(self, probability: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= probability < 1.0:
            raise ValueError("drop path probability must lie in [0, 1)")
        self.probability = probability

    def forward(self, inputs: Tensor) -> Tensor:
        if self.probability == 0.0 or not self.training:
            return inputs
        keep = 1.0 - self.probability
        shape = (inputs.shape[0],) + (1,) * (inputs.ndim - 1)
        mask = inputs.new_empty(shape).bernoulli_(keep)
        return inputs * mask / keep


class PatchEmbed(nn.Module):
    def __init__(self, image_size: int, patch_size: int, dim: int) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image size must be divisible by patch size")
        self.grid = image_size // patch_size
        self.projection: nn.Conv2d = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, images: Tensor) -> Tensor:
        features = cast(Tensor, self.projection(images))
        return features.flatten(2).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError("dim must be divisible by heads")
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim**-0.5
        self.qkv: nn.Linear = nn.Linear(dim, dim * 3)
        self.projection: nn.Linear = nn.Linear(dim, dim)
        self.dropout: nn.Dropout = nn.Dropout(dropout)

    def forward(self, tokens: Tensor, rope: AxialRoPE | None = None, prefix: int = 0) -> Tensor:
        batch, length, dim = tokens.shape
        qkv = self.qkv(tokens).reshape(batch, length, 3, self.heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key, value = qkv[0], qkv[1], qkv[2]
        if rope is not None:
            query = torch.cat((query[:, :, :prefix], rope(query[:, :, prefix:])), dim=2)
            key = torch.cat((key[:, :, :prefix], rope(key[:, :, prefix:])), dim=2)
        attention = (query @ key.transpose(-2, -1)) * self.scale
        attention = attention.softmax(dim=-1)
        attention = self.dropout(attention)
        merged = (attention @ value).transpose(1, 2).reshape(batch, length, dim)
        return cast(Tensor, self.projection(merged))


def _rotate_half(values: Tensor) -> Tensor:
    first, second = values.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class AxialRoPE(nn.Module):
    cos_x: Tensor
    sin_x: Tensor
    cos_y: Tensor
    sin_y: Tensor

    def __init__(self, head_dim: int, grid: int, theta: float = 100.0) -> None:
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError("head_dim must be divisible by four")
        half = head_dim // 2
        frequency = theta ** (-torch.arange(0, half, 2, dtype=torch.float32) / half)
        coordinates = torch.arange(grid, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(coordinates, coordinates, indexing="ij")
        phase_x = grid_x.reshape(-1, 1) * frequency.reshape(1, -1)
        phase_y = grid_y.reshape(-1, 1) * frequency.reshape(1, -1)
        phase_x = torch.cat((phase_x, phase_x), dim=1)
        phase_y = torch.cat((phase_y, phase_y), dim=1)
        self.register_buffer("cos_x", torch.cos(phase_x), persistent=False)
        self.register_buffer("sin_x", torch.sin(phase_x), persistent=False)
        self.register_buffer("cos_y", torch.cos(phase_y), persistent=False)
        self.register_buffer("sin_y", torch.sin(phase_y), persistent=False)

    def forward(self, tokens: Tensor) -> Tensor:
        patches = tokens.size(-2)
        if patches != self.cos_x.shape[0]:
            raise ValueError("token count does not match the rotary table")
        first, second = tokens.chunk(2, dim=-1)
        first = first * self.cos_x + _rotate_half(first) * self.sin_x
        second = second * self.cos_y + _rotate_half(second) * self.sin_y
        return torch.cat((first, second), dim=-1)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float, drop_path: float) -> None:
        super().__init__()
        self.norm1: nn.LayerNorm = nn.LayerNorm(dim)
        self.attn: Attention = Attention(dim, heads)
        self.norm2: nn.LayerNorm = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp: nn.Sequential = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )
        self.drop_path: DropPath = DropPath(drop_path)

    def forward(self, tokens: Tensor, prefix: int, rope: AxialRoPE) -> Tensor:
        normalised = self.norm1(tokens)
        tokens = tokens + cast(Tensor, self.drop_path(self.attn(normalised, rope, prefix)))
        tokens = tokens + cast(Tensor, self.drop_path(self.mlp(self.norm2(tokens))))
        return tokens


class VisionTransformer(nn.Module):
    def __init__(
        self,
        image_size: int = 1024,
        patch_size: int = 16,
        dim: int = 1024,
        depth: int = 24,
        heads: int = 16,
        mlp_ratio: float = 4.0,
        registers: int = 4,
        drop_path: float = 0.0,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.embed_dim = dim
        self.depth = depth
        self.out_channels = dim
        self.pyramid_channels = (dim, dim, dim, dim)
        self.patch: PatchEmbed = PatchEmbed(image_size, patch_size, dim)
        self.grid = image_size // patch_size
        self.registers = registers
        self.cls_token: nn.Parameter = nn.Parameter(torch.zeros(1, 1, dim))
        self.register_tokens: nn.Parameter = nn.Parameter(torch.zeros(1, registers, dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.register_tokens, std=0.02)
        self.blocks: nn.ModuleList = nn.ModuleList(
            [Block(dim, heads, mlp_ratio, drop_path) for _ in range(depth)]
        )
        self.norm: nn.LayerNorm = nn.LayerNorm(dim)
        self.rope: AxialRoPE = AxialRoPE(dim // heads, self.grid)
        self.checkpointing = gradient_checkpointing

    @property
    def prefix_tokens(self) -> int:
        return 1 + self.registers

    def forward(self, images: Tensor, return_blocks: int = 4) -> EncoderOutput:
        patch_tokens = self.patch(images)
        batch = patch_tokens.shape[0]
        cls = self.cls_token.expand(batch, -1, -1)
        registers = self.register_tokens.expand(batch, -1, -1)
        tokens = torch.cat((cls, registers, patch_tokens), dim=1)
        collected: list[Tensor] = []
        for index, block in enumerate(self.blocks):
            if self.checkpointing and self.training:
                tokens = checkpoint(
                    block, tokens, self.prefix_tokens, self.rope, use_reentrant=False
                )
            else:
                tokens = block(tokens, self.prefix_tokens, self.rope)
            if index >= self.depth - return_blocks:
                collected.append(tokens)
        tokens = cast(Tensor, self.norm(tokens))
        maps = [self._token_map(item) for item in collected]
        while len(maps) < 4:
            maps.insert(0, maps[0])
        pyramid = tuple(maps[-4:])
        return EncoderOutput(tokens=tokens, pyramid=pyramid, channels=self.embed_dim)

    def _token_map(self, tokens: Tensor) -> Tensor:
        patches = tokens[:, self.prefix_tokens :]
        batch, count, dim = patches.shape
        if count != self.grid * self.grid:
            raise ValueError("unexpected patch count")
        return patches.transpose(1, 2).reshape(batch, dim, self.grid, self.grid)

    def attach_adapters(self, rank: int, alpha: float) -> int:
        replaced = inject_lora(self, rank, alpha)
        freeze_except_lora(self)
        return replaced


def build_vit(
    variant: str,
    image_size: int = 1024,
    patch_size: int = 16,
    drop_path: float = 0.0,
) -> VisionTransformer:
    table = {
        "vit_s": (384, 12, 6),
        "vit_b": (768, 12, 12),
        "vit_l": (1024, 24, 16),
        "vit_h": (1280, 32, 16),
    }
    if variant not in table:
        raise ValueError(f"unknown ViT variant: {variant}")
    dim, depth, heads = table[variant]
    return VisionTransformer(
        image_size=image_size,
        patch_size=patch_size,
        dim=dim,
        depth=depth,
        heads=heads,
        drop_path=drop_path,
    )


def parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())
