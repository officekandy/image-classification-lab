"""Load and run an Image Classification Lab .pt checkpoint.

Requires PyTorch. Pass float or uint8 RGB image tensors in NCHW layout with
values from 0 to 255; forward() returns one probability per saved class.
"""

from __future__ import annotations

import json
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


def _pair(value: Any) -> tuple[int, int]:
    if isinstance(value, int):
        return value, value
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return int(value[0]), int(value[1])
    raise ValueError(f"Expected a pair of integers, got {value!r}.")


def _same_pad_keras(
    x: Tensor,
    kernel_size: tuple[int, int],
    stride: tuple[int, int],
    dilation: tuple[int, int] = (1, 1),
    value: float = 0.0,
) -> Tensor:
    height, width = x.shape[-2:]
    out_height = (height + stride[0] - 1) // stride[0]
    out_width = (width + stride[1] - 1) // stride[1]
    effective_height = dilation[0] * (kernel_size[0] - 1) + 1
    effective_width = dilation[1] * (kernel_size[1] - 1) + 1
    pad_height = max((out_height - 1) * stride[0] + effective_height - height, 0)
    pad_width = max((out_width - 1) * stride[1] + effective_width - width, 0)
    top = pad_height // 2
    left = pad_width // 2
    return F.pad(x, (left, pad_width - left, top, pad_height - top), value=value)


def _activation(x: Tensor, name: str) -> Tensor:
    if name in ("linear", "identity", None):
        return x
    if name == "relu":
        return F.relu(x)
    if name == "relu6":
        return F.relu6(x)
    if name in ("swish", "silu"):
        return F.silu(x)
    if name == "sigmoid":
        return torch.sigmoid(x)
    if name == "tanh":
        return torch.tanh(x)
    raise ValueError(f"Unsupported Keras activation: {name}")


class KerasConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int],
        strides: tuple[int, int],
        dilation: tuple[int, int],
        groups: int,
        padding: str,
        use_bias: bool,
        activation: str,
    ) -> None:
        super().__init__()
        self.padding = padding
        self.kernel_size = kernel_size
        self.strides = strides
        self.dilation = dilation
        self.activation = activation
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=strides,
            dilation=dilation,
            groups=groups,
            bias=use_bias,
        )

    def forward(self, x: Tensor) -> Tensor:
        if self.padding == "same":
            x = _same_pad_keras(x, self.kernel_size, self.strides, self.dilation)
        x = self.conv(x)
        return _activation(x, self.activation)


class KerasSeparableConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int],
        strides: tuple[int, int],
        dilation: tuple[int, int],
        depth_multiplier: int,
        padding: str,
        use_bias: bool,
        activation: str,
    ) -> None:
        super().__init__()
        self.padding = padding
        self.kernel_size = kernel_size
        self.strides = strides
        self.dilation = dilation
        self.activation = activation
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels * depth_multiplier,
            kernel_size,
            stride=strides,
            dilation=dilation,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(
            in_channels * depth_multiplier,
            out_channels,
            1,
            bias=use_bias,
        )

    def forward(self, x: Tensor) -> Tensor:
        if self.padding == "same":
            x = _same_pad_keras(x, self.kernel_size, self.strides, self.dilation)
        x = self.depthwise(x)
        x = self.pointwise(x)
        return _activation(x, self.activation)


def _padding_pairs(value: Any, label: str) -> tuple[tuple[int, int], tuple[int, int]]:
    if isinstance(value, int):
        return (value, value), (value, value)
    if (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(isinstance(axis, (list, tuple)) and len(axis) == 2 for axis in value)
    ):
        return (
            (int(value[0][0]), int(value[0][1])),
            (int(value[1][0]), int(value[1][1])),
        )
    raise ValueError(f"Invalid {label} configuration: {value!r}.")


def _references(layer: dict[str, Any]) -> list[tuple[str, int, int]]:
    nodes = layer.get("inbound_nodes") or []
    if not nodes:
        return []
    references = nodes[0]
    if not isinstance(references, list):
        raise ValueError(f"Invalid graph connections for layer {layer.get('name')}.")
    return [
        (str(reference[0]), int(reference[1]), int(reference[2]))
        for reference in references
        if isinstance(reference, list) and len(reference) >= 3
    ]


class KerasGraphFeatures(nn.Module):
    def __init__(self, topology: dict[str, Any], state_dict: dict[str, Tensor]) -> None:
        super().__init__()
        config = topology.get("config")
        if not isinstance(config, dict):
            raise ValueError("The checkpoint does not contain a valid Keras model graph.")
        layers = config.get("layers")
        input_layers = config.get("input_layers")
        output_layers = config.get("output_layers")
        if not isinstance(layers, list) or not isinstance(input_layers, list) or not isinstance(output_layers, list):
            raise ValueError("The checkpoint Keras graph is missing its layers or endpoints.")
        self.input_ref = (str(input_layers[0][0]), int(input_layers[0][1]), int(input_layers[0][2]))
        self.output_ref = (str(output_layers[0][0]), int(output_layers[0][1]), int(output_layers[0][2]))
        self.layer_configs: list[tuple[str, str, dict[str, Any], list[tuple[str, int, int]]]] = []
        self.layers = nn.ModuleDict()
        self.use_counts: dict[tuple[str, int, int], int] = {}

        for layer in layers:
            name = str(layer["name"])
            layer_type = str(layer["class_name"])
            layer_config = layer["config"]
            refs = _references(layer)
            self.layer_configs.append((name, layer_type, layer_config, refs))
            for ref in refs:
                self.use_counts[ref] = self.use_counts.get(ref, 0) + 1
            module = self._make_weighted_layer(name, layer_type, layer_config, state_dict)
            if module is not None:
                self.layers[name] = module

    @staticmethod
    def _make_weighted_layer(
        name: str,
        layer_type: str,
        config: dict[str, Any],
        state_dict: dict[str, Tensor],
    ) -> nn.Module | None:
        prefix = f"backbone.layers.{name}"
        kernel_size = _pair(config.get("kernel_size", 1))
        strides = _pair(config.get("strides", 1))
        dilation = _pair(config.get("dilation_rate", 1))
        padding = str(config.get("padding", "valid")).lower()
        use_bias = bool(config.get("use_bias", False))
        activation = str(config.get("activation", "linear"))

        if layer_type == "Conv2D":
            weight = state_dict[f"{prefix}.conv.weight"]
            groups = int(config.get("groups", 1))
            return KerasConv2d(
                int(weight.shape[1]) * groups,
                int(weight.shape[0]),
                kernel_size,
                strides,
                dilation,
                groups,
                padding,
                use_bias,
                activation,
            )
        if layer_type == "DepthwiseConv2D":
            weight = state_dict[f"{prefix}.conv.weight"]
            depth_multiplier = int(config.get("depth_multiplier", 1))
            in_channels = int(weight.shape[0]) // depth_multiplier
            return KerasConv2d(
                in_channels,
                int(weight.shape[0]),
                kernel_size,
                strides,
                dilation,
                in_channels,
                padding,
                use_bias,
                activation,
            )
        if layer_type == "SeparableConv2D":
            weight = state_dict[f"{prefix}.depthwise.weight"]
            depth_multiplier = int(config.get("depth_multiplier", 1))
            in_channels = int(weight.shape[0]) // depth_multiplier
            pointwise = state_dict[f"{prefix}.pointwise.weight"]
            return KerasSeparableConv2d(
                in_channels,
                int(pointwise.shape[0]),
                kernel_size,
                strides,
                dilation,
                depth_multiplier,
                padding,
                use_bias,
                activation,
            )
        if layer_type == "BatchNormalization":
            axes = config.get("axis", [-1])
            if axes not in ([-1], [3], -1, 3):
                raise ValueError(f"Unsupported BatchNormalization axis for {name}.")
            if config.get("scale", True) is not True or config.get("center", True) is not True:
                raise ValueError(f"Unsupported BatchNormalization options for {name}.")
            channels = int(state_dict[f"{prefix}.running_mean"].shape[0])
            return nn.BatchNorm2d(channels, eps=float(config.get("epsilon", 1e-3)))
        return None

    @staticmethod
    def _pool(x: Tensor, config: dict[str, Any], average: bool) -> Tensor:
        kernel = _pair(config.get("pool_size", 2))
        strides = _pair(config.get("strides") or kernel)
        padding = str(config.get("padding", "valid")).lower()
        if padding == "same":
            if average:
                height, width = x.shape[-2:]
                out_height = (height + strides[0] - 1) // strides[0]
                out_width = (width + strides[1] - 1) // strides[1]
                pad_height = max((out_height - 1) * strides[0] + kernel[0] - height, 0)
                pad_width = max((out_width - 1) * strides[1] + kernel[1] - width, 0)
                top = pad_height // 2
                left = pad_width // 2
                padded = F.pad(x, (left, pad_width - left, top, pad_height - top))
                summed = F.avg_pool2d(padded, kernel, strides) * (kernel[0] * kernel[1])
                counts = F.avg_pool2d(
                    F.pad(torch.ones_like(x[:, :1]), (left, pad_width - left, top, pad_height - top)),
                    kernel,
                    strides,
                ) * (kernel[0] * kernel[1])
                return summed / counts.clamp_min(1)
            x = _same_pad_keras(x, kernel, strides, value=float("-inf"))
        if average:
            return F.avg_pool2d(x, kernel, strides)
        return F.max_pool2d(x, kernel, strides)

    def _run_layer(
        self,
        name: str,
        layer_type: str,
        config: dict[str, Any],
        inputs: list[Tensor],
    ) -> Tensor:
        if name in self.layers:
            return self.layers[name](inputs[0])
        x = inputs[0] if inputs else None
        if layer_type == "InputLayer":
            if x is None:
                raise ValueError("The model graph has an unconnected input layer.")
            return x
        if x is None:
            raise ValueError(f"Layer {name} has no input tensor.")
        if layer_type == "Activation":
            return _activation(x, str(config.get("activation", "linear")))
        if layer_type == "ReLU":
            if config.get("max_value") == 6:
                return F.relu6(x)
            return F.relu(x, inplace=False)
        if layer_type == "Add":
            return torch.stack(inputs, dim=0).sum(dim=0)
        if layer_type == "Multiply":
            output = inputs[0]
            for tensor in inputs[1:]:
                output = output * tensor
            return output
        if layer_type == "Concatenate":
            axis = int(config.get("axis", -1))
            if axis < 0:
                axis += 4
            return torch.cat(inputs, dim=(0, 2, 3, 1)[axis])
        if layer_type == "ZeroPadding2D":
            (top, bottom), (left, right) = _padding_pairs(config.get("padding", 1), "padding")
            return F.pad(x, (left, right, top, bottom))
        if layer_type == "Cropping2D":
            (top, bottom), (left, right) = _padding_pairs(config.get("cropping", 1), "cropping")
            return x[:, :, top : x.shape[2] - bottom, left : x.shape[3] - right]
        if layer_type == "MaxPooling2D":
            return self._pool(x, config, average=False)
        if layer_type == "AveragePooling2D":
            return self._pool(x, config, average=True)
        if layer_type in ("GlobalAveragePooling2D", "GlobalMaxPooling2D"):
            if layer_type == "GlobalAveragePooling2D":
                return x.mean(dim=(2, 3))
            return x.amax(dim=(2, 3))
        if layer_type == "Reshape":
            target = _pair(config["target_shape"]) if len(config["target_shape"]) == 2 else tuple(config["target_shape"])
            if len(target) == 3:
                target = (target[2], target[0], target[1])
            return x.reshape(x.shape[0], *target)
        if layer_type == "Flatten":
            return torch.flatten(x, start_dim=1)
        if layer_type in ("Dropout", "SpatialDropout2D"):
            return x
        if layer_type == "Rescaling":
            return x * float(config.get("scale", 1.0)) + float(config.get("offset", 0.0))
        raise ValueError(f"Unsupported Keras layer type {layer_type!r} in {name}.")

    def forward(self, x: Tensor) -> Tensor:
        values: dict[tuple[str, int, int], Tensor] = {self.input_ref: x}
        remaining_uses = dict(self.use_counts)
        for name, layer_type, config, refs in self.layer_configs:
            if layer_type == "InputLayer":
                continue
            inputs = [values[ref] for ref in refs]
            output = self._run_layer(name, layer_type, config, inputs)
            for ref in refs:
                remaining_uses[ref] -= 1
                if remaining_uses[ref] == 0 and ref != self.output_ref:
                    values.pop(ref, None)
            values[(name, 0, 0)] = output
        return values[self.output_ref]


class ImageClassificationLabModel(nn.Module):
    """A frozen feature extractor and the lab's trained two-layer classifier."""

    def __init__(
        self,
        class_names: Sequence[str],
        feature_extractor: str,
        embedding_size: int,
        backbone_topology_json: str | None,
        state_dict: dict[str, Tensor],
    ) -> None:
        super().__init__()
        if not 2 <= len(class_names) <= 5:
            raise ValueError("The checkpoint must define between 2 and 5 classes.")
        self.class_names = tuple(class_names)
        self.feature_extractor = feature_extractor
        if feature_extractor == "mobilenet_v1_050_224":
            self.backbone = MobileNetV1Features()
        else:
            if not backbone_topology_json:
                raise ValueError("The checkpoint is missing its feature-extractor graph.")
            topology = json.loads(backbone_topology_json)
            if not isinstance(topology, dict):
                raise ValueError("The checkpoint feature-extractor graph is invalid.")
            self.backbone = KerasGraphFeatures(topology, state_dict)
        self.classifier = nn.ModuleDict(
            {
                "fc1": nn.Linear(embedding_size, 32),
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
        if self.feature_extractor in ("mobilenet_v1_050_224", "nasnet_mobile_224"):
            images = images / 127.5 - 1.0
        elif self.feature_extractor == "efficientnet_b0_224":
            mean = images.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = images.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            images = (images / 255.0 - mean) / std
        elif self.feature_extractor == "resnet50_224":
            images = images[:, [2, 1, 0], :, :]
            mean = images.new_tensor([103.939, 116.779, 123.68]).view(1, 3, 1, 1)
            images = images - mean
        else:
            raise ValueError(f"Unsupported feature extractor: {self.feature_extractor}")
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
    feature_extractor = checkpoint.get("feature_extractor")
    architecture = checkpoint.get("architecture")
    if architecture == "mobilenet_v1_050_224_dense32":
        if feature_extractor != "mobilenet_v1_050_224":
            raise ValueError("The MobileNet checkpoint metadata is inconsistent.")
    elif architecture == "keras_layers_dense32":
        if feature_extractor not in {
            "efficientnet_b0_224",
            "nasnet_mobile_224",
            "resnet50_224",
        }:
            raise ValueError("This checkpoint uses an unsupported feature extractor.")
    else:
        raise ValueError("This checkpoint uses an unsupported architecture.")

    class_names = checkpoint.get("class_names")
    state_dict = checkpoint.get("model_state_dict")
    embedding_size = checkpoint.get("embedding_size")
    if not isinstance(class_names, list) or not isinstance(state_dict, dict):
        raise ValueError("The checkpoint is missing its class names or model weights.")
    if embedding_size is None and feature_extractor == "mobilenet_v1_050_224":
        embedding_size = 512
    if not isinstance(embedding_size, int) or embedding_size <= 0:
        raise ValueError("The checkpoint has an invalid feature-vector size.")
    model = ImageClassificationLabModel(
        class_names,
        feature_extractor,
        embedding_size,
        checkpoint.get("backbone_topology_json"),
        state_dict,
    )
    incompatible = model.load_state_dict(state_dict, strict=False)
    missing = [
        key for key in incompatible.missing_keys
        if not key.endswith(".num_batches_tracked")
    ]
    if missing or incompatible.unexpected_keys:
        raise ValueError(
            "The checkpoint weights do not match its architecture "
            f"(missing={missing}, unexpected={incompatible.unexpected_keys})."
        )
    model.eval()
    return model
