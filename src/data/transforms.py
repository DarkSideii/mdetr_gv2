"""Apply online image augmentation with synchronized horizontal-box transforms. Validation uses
tensor conversion and normalization only.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from PIL import Image, ImageEnhance, ImageFilter
from torchvision.transforms import functional as F


def _rotate_boxes_90(boxes: torch.Tensor, width: int, height: int, k: int) -> torch.Tensor:
    if boxes.numel() == 0 or k % 4 == 0:
        return boxes
    boxes = boxes.clone()
    x0, y0, x1, y1 = boxes.unbind(-1)

    if k % 4 == 1:  # 90 degrees counter-clockwise
        return torch.stack((y0, width - 1 - x1, y1, width - 1 - x0), dim=-1)
    if k % 4 == 2:
        return torch.stack(
            (width - 1 - x1, height - 1 - y1, width - 1 - x0, height - 1 - y0),
            dim=-1,
        )
    return torch.stack((height - 1 - y1, x0, height - 1 - y0, x1), dim=-1)


@dataclass
class GroundingTransforms:
    image_size: int = 704
    train: bool = False
    horizontal_flip: float = 0.0
    vertical_flip: float = 0.0
    rotate90: float = 0.0
    color_jitter: float = 0.0
    blur: float = 0.0
    noise_std: float = 0.0
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)

    def __call__(self, image: Image.Image, boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if image.size != (self.image_size, self.image_size):
            raise ValueError(
                f"Expected a {self.image_size}x{self.image_size} chip, got {image.size}."
            )

        image = image.convert("RGB")
        width, height = image.size
        boxes = boxes.clone()

        if self.train and random.random() < self.horizontal_flip:
            image = F.hflip(image)
            x0, y0, x1, y1 = boxes.unbind(-1)
            boxes = torch.stack((width - 1 - x1, y0, width - 1 - x0, y1), dim=-1)

        if self.train and random.random() < self.vertical_flip:
            image = F.vflip(image)
            x0, y0, x1, y1 = boxes.unbind(-1)
            boxes = torch.stack((x0, height - 1 - y1, x1, height - 1 - y0), dim=-1)

        if self.train and random.random() < self.rotate90:
            k = random.choice((1, 2, 3))
            image = image.rotate(90 * k, expand=False)
            boxes = _rotate_boxes_90(boxes, width, height, k)

        if self.train and self.color_jitter > 0:
            amount = self.color_jitter
            image = ImageEnhance.Brightness(image).enhance(random.uniform(1 - amount, 1 + amount))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(1 - amount, 1 + amount))
            image = ImageEnhance.Color(image).enhance(random.uniform(1 - amount, 1 + amount))

        if self.train and self.blur > 0 and random.random() < self.blur:
            image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.1, 1.0)))

        tensor = F.to_tensor(image)
        if self.train and self.noise_std > 0:
            tensor = (tensor + torch.randn_like(tensor) * self.noise_std).clamp_(0.0, 1.0)
        tensor = F.normalize(tensor, self.mean, self.std)

        boxes[:, 0::2].clamp_(0, width - 1)
        boxes[:, 1::2].clamp_(0, height - 1)
        return tensor, boxes
