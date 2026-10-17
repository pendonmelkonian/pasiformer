"""Image and mask transforms for the 1024-pixel input, Sec. 2.4."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch import Tensor

IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def resize_image(image: Image.Image, size: int) -> Image.Image:
    if size <= 0:
        raise ValueError("image size must be positive")
    return image.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)


def resize_mask(mask: Image.Image, size: int) -> Image.Image:
    return mask.convert("L").resize((size, size), Image.Resampling.NEAREST)


def image_to_tensor(image: Image.Image) -> Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    mean = torch.tensor(IMAGE_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGE_STD, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / std


def mask_to_tensor(mask: Image.Image) -> Tensor:
    array = np.asarray(mask.convert("L"), dtype=np.float32)
    binary = (array > 127.0).astype(np.float32)
    return torch.from_numpy(binary).unsqueeze(0)


def image_tensor_to_display(tensor: Tensor) -> Tensor:
    mean = torch.tensor(IMAGE_MEAN, dtype=tensor.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGE_STD, dtype=tensor.dtype).view(3, 1, 1)
    return (tensor * std + mean).clamp(0.0, 1.0)


def resize_pair(
    image: Image.Image, mask: Image.Image | None, size: int
) -> tuple[Image.Image, Image.Image | None]:
    resized_image = resize_image(image, size)
    resized_mask = None if mask is None else resize_mask(mask, size)
    return resized_image, resized_mask
