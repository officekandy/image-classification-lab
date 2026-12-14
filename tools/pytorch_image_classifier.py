"""Load and run an Image Classification Lab .pt checkpoint.

Requires PyTorch. Pass float or uint8 RGB image tensors in NCHW layout with
values from 0 to 255; forward() returns one probability per saved class.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


_BLOCKS = (
    (1, 16, 32, 1),
    (2, 32, 64, 2),
    (3, 64, 64, 1),
    (4, 64, 128, 2),
    (5, 128, 128, 1),
    (6, 128, 256, 2),
    (7, 256, 256, 1),
    (8, 256, 256, 1),
    (9, 256, 256, 1),
    (10, 256, 256, 1),
    (11, 256, 256, 1),
    (12, 256, 512, 2),
    (13, 512, 512, 1),
)


def _same_pad(x: Tensor, kernel_size: int, stride: int) -> Tensor:
    height, width = x.shape[-2:]
    out_height = (height + stride - 1) // stride
    out_width = (width + stride - 1) // stride
    pad_height = max((out_height - 1) * stride + kernel_size - height, 0)
    pad_width = max((out_width - 1) * stride + kernel_size - width, 0)
    top = pad_height // 2
    left = pad_width // 2
    return F.pad(x, (left, pad_width - left, top, pad_height - top))


class MobileNetV1Features(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.convs = nn.ModuleDict(
            {
                "conv1": nn.Conv2d(3, 16, 3, stride=2, bias=False),
                **{
                    f"conv_pw_{index}": nn.Conv2d(
                        in_channels, out_channels, 1, bias=False
                    )
                    for index, in_channels, out_channels, _ in _BLOCKS
                },
            }
        )
        self.depthwise_convs = nn.ModuleDict(
            {
                f"conv_dw_{index}": nn.Conv2d(
                    in_channels,
                    in_channels,
                    3,
                    groups=in_channels,
                    bias=False,
                )
                for index, in_channels, _, _ in _BLOCKS
            }
        )
        self.norms = nn.ModuleDict(
            {
                name: nn.BatchNorm2d(channels, eps=1e-3)
                for name, channels in (
                    [("conv1_bn", 16)]
                    + [
                        pair
                        for index, in_channels, out_channels, _ in _BLOCKS
                        for pair in (
                            (f"conv_dw_{index}_bn", in_channels),
                            (f"conv_pw_{index}_bn", out_channels),
                        )
                    ]
                )
            }
        )

    def forward(self, x: Tensor) -> Tensor:
        x = _same_pad(x, 3, 2)
        x = F.relu6(self.norms["conv1_bn"](self.convs["conv1"](x)))
        for index, _, _, stride in _BLOCKS:
            x = _same_pad(x, 3, stride)
            x = F.relu6(
                self.norms[f"conv_dw_{index}_bn"](
                    self.depthwise_convs[f"conv_dw_{index}"](x)
                )
            )
            x = F.relu6(
                self.norms[f"conv_pw_{index}_bn"](
                    self.convs[f"conv_pw_{index}"](x)
                )
            )
        return x.mean(dim=(2, 3))


class ImageClassificationLabModel(nn.Module):
    """MobileNet v1 alpha 0.5 plus the lab's trained two-layer classifier."""

    def __init__(self, class_names: Sequence[str]) -> None:
        super().__init__()
        if not 2 <= len(class_names) <= 5:
            raise ValueError("The checkpoint must define between 2 and 5 classes.")
        self.class_names = tuple(class_names)
        self.backbone = MobileNetV1Features()
        self.classifier = nn.ModuleDict(
            {
                "fc1": nn.Linear(512, 32),
                "fc2": nn.Linear(32, len(self.class_names)),
            }
        )

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Expected RGB images in NCHW tensor layout.")
        images = images.float()
        height, width = images.shape[-2:]
        side = min(height, width)
        top = (height - side) // 2
        left = (width - side) // 2
        images = images[:, :, top : top + side, left : left + side]
        images = F.interpolate(
            images,
            size=(224, 224),
            mode="bilinear",
            align_corners=True,
        )
        images = images / 127.5 - 1.0
        features = self.backbone(images)
        hidden = F.relu(self.classifier["fc1"](features))
        return F.softmax(self.classifier["fc2"](hidden), dim=1)


def load_model(checkpoint_path: str | Path) -> ImageClassificationLabModel:
    """Load a lab checkpoint and return the model in evaluation mode."""
    checkpoint: dict[str, Any] = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    if checkpoint.get("format") != "image-classification-lab-pytorch":
        raise ValueError("This is not an Image Classification Lab PyTorch checkpoint.")
    if checkpoint.get("architecture") != "mobilenet_v1_050_224_dense32":
        raise ValueError("This checkpoint uses an unsupported architecture.")

    model = ImageClassificationLabModel(checkpoint["class_names"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model
