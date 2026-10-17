"""Convolutional reference encoders for the comparison ladder, Sec. 2.8."""

from __future__ import annotations

from typing import cast

from torch import Tensor, nn

from pasiformer.encoder.vit import EncoderOutput


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(
        self, in_channels: int, channels: int, stride: int = 1, downsample: nn.Module | None = None
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv3 = nn.Conv2d(channels, channels * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, inputs: Tensor) -> Tensor:
        residual = inputs
        out = self.relu(self.bn1(self.conv1(inputs)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            residual = self.downsample(inputs)
        return cast(Tensor, self.relu(out + residual))


class ResNet152(nn.Module):
    def __init__(self, width: int = 64) -> None:
        super().__init__()
        self.stem: nn.Sequential = nn.Sequential(
            nn.Conv2d(3, width, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        blocks = [3, 8, 36, 3]
        self.stages: nn.ModuleList = nn.ModuleList()
        channels = width
        for index, count in enumerate(blocks):
            output = width * (2**index) * 4
            stride = 1 if index == 0 else 2
            layers: list[nn.Module] = []
            downsample: nn.Module | None = None
            if stride != 1 or channels != output:
                downsample = nn.Sequential(
                    nn.Conv2d(channels, output, 1, stride=stride, bias=False),
                    nn.BatchNorm2d(output),
                )
            layers.append(Bottleneck(channels, output // 4, stride, downsample))
            for _ in range(1, count):
                layers.append(Bottleneck(output, output // 4))
            self.stages.append(nn.Sequential(*layers))
            channels = output
        self.out_channels = channels
        self.pyramid_channels = (width * 4, width * 8, width * 16, width * 32)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, images: Tensor) -> EncoderOutput:
        features = self.stem(images)
        pyramid: list[Tensor] = []
        for stage in self.stages:
            features = stage(features)
            pyramid.append(features)
        tokens = features.flatten(2).transpose(1, 2)
        return EncoderOutput(tokens=tokens, pyramid=tuple(pyramid[-4:]), channels=self.out_channels)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block: nn.Sequential = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return cast(Tensor, self.block(inputs))


class UNetEncoder(nn.Module):
    def __init__(self, width: int = 64, depth: int = 4) -> None:
        super().__init__()
        channels = [width * (2**index) for index in range(depth)]
        self.encoders: nn.ModuleList = nn.ModuleList()
        current = 3
        for channel in channels:
            self.encoders.append(ConvBlock(current, channel))
            current = channel
        self.pool: nn.MaxPool2d = nn.MaxPool2d(2)
        self.bottleneck: ConvBlock = ConvBlock(channels[-1], channels[-1] * 2)
        self.out_channels = channels[-1] * 2
        self.pyramid_channels = (channels[0], channels[1], channels[2], self.out_channels)

    def forward(self, images: Tensor) -> EncoderOutput:
        features = images
        pyramid: list[Tensor] = []
        for encoder in self.encoders:
            features = encoder(features)
            pyramid.append(features)
            features = self.pool(features)
        features = self.bottleneck(features)
        pyramid[-1] = features
        tokens = features.flatten(2).transpose(1, 2)
        return EncoderOutput(tokens=tokens, pyramid=tuple(pyramid[-4:]), channels=self.out_channels)
