"""End-to-end dynamically linear ALOEv2-DINOv3 B-cos semantic segmentation.

Pure-PyTorch implementation of ``AloeBcosSeg`` with zero ``transformers`` dependency:

* ``AloeDinoV3Encoder`` reproduces the exact forward pass and parameter layout of Hugging Face
  ``rmaser/aloe-v2-dinov3-small`` and ``rmaser/aloe-v2-dinov3-base`` checkpoints (loading all 112
  ``vision_model.*`` safetensors weights with ``strict=True``) while exposing multi-scale B-cos
  conv-stem skip maps at ``H/2, H/4, H/8`` alongside the reshaped 2D transformer patch grid at
  ``H/16``.
* ``AloeBcosDecoder`` and the bias-free 1x1 ``BcosConv2d`` segmentation head decode the pyramid
  back to full ``(H, W)`` logits without additive biases or ReLU nonlinearities.
* In explanation mode, every B-cos cosine scale, uncentered normalization variance, activation
  gate, and attention query/key projection is detached so the entire network is dynamically linear
  in ``([xn, 1 - xn], cls_token, register_tokens)``, matching ALOE's exact input-plus-prefix
  attribution identity.

Input contract: the published checkpoints expect the ImageNet mean/std-normalized image ``xn``
followed by its complement, ``[xn, 1 - xn]`` (Hub ``preprocessor_config.json``). The encoder takes
a ``[0, 1]`` image and applies that normalization with fixed buffers before ``AddInverse``, so the
data pipeline keeps feeding ``[0, 1]`` (``preprocessing_weights: null``). A ``2 * in_channels``
input is taken to be ``[xn, 1 - xn]`` already and is passed through unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as load_safetensors
from torch import nn
from torch.nn import functional as F

import logging
from .interpretable_bcos import (
    AddInverse,
    BcosConv2d,
    BcosDecoderBlock,
    _prepare_bcos_6ch_input,
    _resolve_bcos_region_and_score,
    _to_pair,
    explanation_mode,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from contextlib import AbstractContextManager

__all__ = [
    "ALOE_BACKBONE_SPECS",
    "AloeAttention",
    "AloeBackboneSpec",
    "AloeBcosDecoder",
    "AloeBcosSeg",
    "AloeConvStem",
    "AloeDinoV3Encoder",
    "AloeEncoderLayer",
    "AloeEncoderStack",
    "AloeMLP",
    "AloeVisionEmbeddings",
    "AloeVisionTransformer",
    "BcosUnnormedConv2dV2",
    "BcosUnnormedLinearV2",
    "DetachableGELU",
    "DetachableReLU",
    "GNLayerNormUncentered2d",
    "LayerScale",
    "NoBiasDetachableLayerNorm",
    "RegisterTokens",
    "build_aloe_bcos_seg",
    "explain_aloe_model",
    "load_aloe_encoder_weights",
]

_DEFAULT_ALOE_DECODER_CHANNELS: tuple[int, ...] = (256, 128, 64, 32)
_ALOE_NAMED_WEIGHTS: frozenset[str] = frozenset({"aloe"})
_IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
_IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class AloeBackboneSpec:
    """Architectural specification for one ALOEv2-DINOv3 backbone variant.

    Attributes:
        name: Pipeline backbone identifier (e.g. ``"aloe_v2_dinov3_small"``).
        hf_repo_id: Hugging Face model repository holding ``model.safetensors``.
        hidden_size: Transformer token embedding dimension.
        num_attention_heads: Number of multi-head self-attention heads.
        intermediate_size: Hidden width of the transformer MLP.
        num_hidden_layers: Number of transformer encoder layers.
        conv_stem_channels: Output channel schedule of the 6-layer B-cos conv stem.
        patch_size: Effective patch stride in input pixels.
        num_registers: Number of learned register tokens prepended after CLS.
        rope_theta: Base frequency for 2D rotary position embeddings.
        layer_norm_eps: Numerical stability epsilon for layer normalizations.
        b_conv: B-cos exponent for stem convolutions.
        b_linear: B-cos exponent for transformer linear projections.
        layer_scale_init: Initial value of per-channel LayerScale multipliers.
    """

    name: str
    hf_repo_id: str
    hidden_size: int
    num_attention_heads: int
    intermediate_size: int
    num_hidden_layers: int = 12
    conv_stem_channels: tuple[int, ...] = (64, 128, 128, 256, 256, 512)
    patch_size: int = 16
    num_registers: int = 4
    rope_theta: float = 100.0
    layer_norm_eps: float = 1e-5
    b_conv: float = 2.0
    b_linear: float = 2.0
    layer_scale_init: float = 1.0


ALOE_BACKBONE_SPECS: dict[str, AloeBackboneSpec] = {
    "aloe_v2_dinov3_small": AloeBackboneSpec(
        name="aloe_v2_dinov3_small",
        hf_repo_id="rmaser/aloe-v2-dinov3-small",
        hidden_size=384,
        num_attention_heads=6,
        intermediate_size=1536,
    ),
    "aloe_v2_dinov3_base": AloeBackboneSpec(
        name="aloe_v2_dinov3_base",
        hf_repo_id="rmaser/aloe-v2-dinov3-base",
        hidden_size=768,
        num_attention_heads=12,
        intermediate_size=3072,
    ),
}


class BcosUnnormedConv2dV2(nn.Module):
    """Bias-free ALOEv2 B-cos 2D convolution with unnormed weights stored under ``self.linear``.

    Reproduces ``BcosUnnormedConv2d_v2`` from ``rmaser/aloe-arch``: computes
    ``|cos(x_patch, w)|^(b - 1) * conv(x, w)`` where patch norms are evaluated with average
    pooling over squared inputs and weight norms are computed per output filter. In explanation
    mode the dynamic cosine scaling factor is detached.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int] = 3,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        b: float = 2.0,
        max_out: int = 1,
    ) -> None:
        """Initialize an ALOEv2 unnormed B-cos 2D convolution.

        Args:
            in_channels: Number of input feature channels.
            out_channels: Number of output feature channels after optional MaxOut.
            kernel_size: Convolution spatial kernel size.
            stride: Convolution spatial stride.
            padding: Zero-padding applied to both spatial axes.
            b: Alignment exponent ``B`` (``b >= 1``).
            max_out: Parallel MaxOut filter count per output channel.

        Raises:
            ValueError: If ``b < 1`` or ``max_out < 1``.
        """
        super().__init__()
        if b < 1.0:
            raise ValueError(f"BcosUnnormedConv2dV2 requires b >= 1.0; got {b}.")
        if max_out < 1:
            raise ValueError(f"BcosUnnormedConv2dV2 requires max_out >= 1; got {max_out}.")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _to_pair(kernel_size)
        self.stride = _to_pair(stride)
        self.padding = _to_pair(padding)
        self.b = float(b)
        self.max_out = int(max_out)
        self.patch_size = math.prod(self.kernel_size)
        self._explanation_mode = False

        self.linear = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels * self.max_out,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            bias=False,
        )
        nn.init.kaiming_uniform_(self.linear.weight, a=math.sqrt(5.0))

    @property
    def is_explanation_mode(self) -> bool:
        """Return whether the layer currently detaches its cosine dynamic scale."""
        return self._explanation_mode

    def set_explanation_mode(self, *, enabled: bool) -> None:
        """Toggle explanation mode for this convolution layer.

        Args:
            enabled: When ``True``, detach the cosine dynamic scaling factor.
        """
        self._explanation_mode = enabled

    def forward(self, in_tensor: torch.Tensor) -> torch.Tensor:
        """Apply ALOEv2 B-cos 2D convolution.

        Args:
            in_tensor: Input feature map shaped ``(batch, in_channels, height, width)``.

        Returns:
            Output feature map shaped ``(batch, out_channels, height_out, width_out)``.
        """
        out = self.linear(in_tensor)
        if self.b == 1.0:
            if self.max_out > 1:
                return (
                    out.unflatten(dim=1, sizes=(self.out_channels, self.max_out)).max(dim=2).values
                )
            return out

        squares = in_tensor.pow(2).sum(dim=1, keepdim=True)
        norm_x = (
            F.avg_pool2d(
                squares,
                self.kernel_size,
                padding=self.padding,
                stride=self.stride,
            )
            * self.patch_size
            + 1e-6
        ).sqrt()
        norm_w = (
            torch.linalg.vector_norm(self.linear.weight, dim=(1, 2, 3), keepdim=True)
            .view(1, -1, 1, 1)
            .clamp_min(1e-12)
        )

        maybe_detached_out = out
        if self._explanation_mode:
            maybe_detached_out = out.detach()
            norm_x = norm_x.detach()
            norm_w = norm_w.detach()

        denom = norm_x * norm_w
        if self.b == 2.0:
            dynamic_scaling = maybe_detached_out.abs() / denom
        else:
            abs_cos = (maybe_detached_out / denom).abs() + 1e-6
            dynamic_scaling = abs_cos.pow(self.b - 1.0)
        bcos_out = dynamic_scaling * out
        if self.max_out > 1:
            reshaped = bcos_out.unflatten(dim=1, sizes=(self.out_channels, self.max_out))
            bcos_out = reshaped.max(dim=2).values
        return bcos_out


class BcosUnnormedLinearV2(nn.Module):
    """Bias-free ALOEv2 B-cos linear layer with unnormed weights stored under ``self.linear``.

    Reproduces ``BcosUnnormedLinear_v2`` from ``rmaser/aloe-arch``: multiplies the unnormed
    linear projection ``W x`` by ``|cos(x, w_i)|^(b - 1)`` using ``F.normalize`` with ``eps=1e-12``
    and detaches the normalized inputs and weights in explanation mode.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        b: float = 2.0,
        max_out: int = 1,
    ) -> None:
        """Initialize an ALOEv2 unnormed B-cos linear layer.

        Args:
            in_features: Input feature dimension.
            out_features: Output feature dimension after optional MaxOut.
            b: Alignment exponent ``B`` (``b >= 1``).
            max_out: Parallel MaxOut filter count per output feature.

        Raises:
            ValueError: If ``b < 1`` or ``max_out < 1``.
        """
        super().__init__()
        if b < 1.0:
            raise ValueError(f"BcosUnnormedLinearV2 requires b >= 1.0; got {b}.")
        if max_out < 1:
            raise ValueError(f"BcosUnnormedLinearV2 requires max_out >= 1; got {max_out}.")

        self.in_features = in_features
        self.out_features = out_features
        self.b = float(b)
        self.max_out = int(max_out)
        self._explanation_mode = False

        self.linear = nn.Linear(in_features, out_features * self.max_out, bias=False)
        nn.init.kaiming_uniform_(self.linear.weight, a=math.sqrt(5.0))

    @property
    def is_explanation_mode(self) -> bool:
        """Return whether the layer currently detaches its cosine dynamic scale."""
        return self._explanation_mode

    def set_explanation_mode(self, *, enabled: bool) -> None:
        """Toggle explanation mode for this linear layer.

        Args:
            enabled: When ``True``, detach the normalized activations and weights in cosine scale.
        """
        self._explanation_mode = enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply ALOEv2 B-cos linear projection.

        Args:
            x: Input tensor shaped ``(..., in_features)``.

        Returns:
            Output tensor shaped ``(..., out_features)``.
        """
        out = self.linear(x)
        if self.b == 1.0:
            if self.max_out > 1:
                return out.unflatten(-1, (self.out_features, self.max_out)).max(dim=-1).values
            return out

        normed_x = F.normalize(x, p=2, dim=-1, eps=1e-12)
        normed_w = F.normalize(self.linear.weight, p=2, dim=1, eps=1e-12)
        if self._explanation_mode:
            normed_x = normed_x.detach()
            normed_w = normed_w.detach()

        scale = F.linear(normed_x, normed_w).abs()
        if self.b != 2.0:
            scale = scale.clamp(min=1e-6).pow(self.b - 1.0)
        bcos_out = scale * out
        if self.max_out > 1:
            bcos_out = bcos_out.unflatten(-1, (self.out_features, self.max_out)).max(dim=-1).values
        return bcos_out


class GNLayerNormUncentered2d(nn.Module):
    """Bias-free, uncentered 2D group normalization with one group across all channels and space.

    Matches ``NoBias(GNLayerNormUncentered2d)`` from ``rmaser/aloe-arch``: divides the feature map
    by ``sqrt(var(x) + eps)`` without subtracting the mean, then multiplies by a learnable
    per-channel ``weight``. In explanation mode, variance is computed on ``x.detach()``.
    """

    def __init__(self, num_channels: int, eps: float = 1e-5) -> None:
        """Initialize the bias-free uncentered 2D normalization layer.

        Args:
            num_channels: Number of channels in the 2D feature map.
            eps: Small constant added inside the variance square root.
        """
        super().__init__()
        self.num_groups = 1
        self.num_channels = num_channels
        self.eps = eps
        self._explanation_mode = False
        self.weight = nn.Parameter(torch.ones(num_channels))

    @property
    def is_explanation_mode(self) -> bool:
        """Return whether variance estimation is currently detached."""
        return self._explanation_mode

    def set_explanation_mode(self, *, enabled: bool) -> None:
        """Toggle explanation mode for this normalization layer.

        Args:
            enabled: When ``True``, compute variance on detached activations.
        """
        self._explanation_mode = enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Scale ``x`` by its inverse per-sample standard deviation and per-channel weight.

        Args:
            x: Feature map shaped ``(batch, num_channels, height, width)``.

        Returns:
            Normalized feature map of identical shape and dtype.
        """
        ref = x.detach() if self._explanation_mode else x
        var = ref.var(dim=(1, 2, 3), unbiased=False, keepdim=True)
        std = (var + self.eps).sqrt()
        return self.weight.view(1, -1, 1, 1) * (x / std)


class NoBiasDetachableLayerNorm(nn.Module):
    """Bias-free LayerNorm that detaches its variance denominator in explanation mode.

    Matches ``NoBiasDetachableLayerNorm`` from ``rmaser/aloe-arch``. Because mean subtraction
    ``x - mean(x)`` is linear in ``x`` and ``std`` is detached in explanation mode, the layer is
    strictly linear with zero bias during attribution.
    """

    def __init__(self, normalized_shape: int, eps: float = 1e-5) -> None:
        """Initialize the bias-free detachable LayerNorm.

        Args:
            normalized_shape: Size of the trailing feature dimension.
            eps: Small constant added inside the variance square root.
        """
        super().__init__()
        self.normalized_shape = (normalized_shape,)
        self.eps = eps
        self._explanation_mode = False
        self.weight = nn.Parameter(torch.ones(normalized_shape))

    @property
    def is_explanation_mode(self) -> bool:
        """Return whether the LayerNorm denominator is currently detached."""
        return self._explanation_mode

    def set_explanation_mode(self, *, enabled: bool) -> None:
        """Toggle explanation mode for this LayerNorm.

        Args:
            enabled: When ``True``, detach the per-token standard deviation.
        """
        self._explanation_mode = enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize along the trailing dimension without additive bias.

        Args:
            x: Tensor shaped ``(..., normalized_shape)``.

        Returns:
            Normalized tensor of identical shape and dtype.
        """
        if not self._explanation_mode:
            return F.layer_norm(x, self.normalized_shape, self.weight, None, self.eps)
        var, mean = torch.var_mean(x, dim=-1, unbiased=False, keepdim=True)
        std = (var.detach() + self.eps).sqrt()
        return self.weight * ((x - mean) / std)


class DetachableReLU(nn.Module):
    """ReLU activation whose indicator gate ``(x > 0)`` is detached in explanation mode."""

    def __init__(self) -> None:
        """Initialize the detachable ReLU module."""
        super().__init__()
        self._explanation_mode = False

    @property
    def is_explanation_mode(self) -> bool:
        """Return whether the activation gate is currently detached."""
        return self._explanation_mode

    def set_explanation_mode(self, *, enabled: bool) -> None:
        """Toggle explanation mode for this activation.

        Args:
            enabled: When ``True``, detach the piecewise-linear indicator gate.
        """
        self._explanation_mode = enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply ReLU, detaching the indicator gate in explanation mode.

        Args:
            x: Input tensor of arbitrary shape.

        Returns:
            Activated tensor of identical shape and dtype.
        """
        if not self._explanation_mode:
            return F.relu(x)
        gate = (x > 0).to(dtype=x.dtype).detach()
        return gate * x


class DetachableGELU(nn.Module):
    """Exact GELU activation whose multiplicative erf gate is detached in explanation mode."""

    def __init__(self) -> None:
        """Initialize the detachable exact GELU module."""
        super().__init__()
        self._explanation_mode = False

    @property
    def is_explanation_mode(self) -> bool:
        """Return whether the GELU gate is currently detached."""
        return self._explanation_mode

    def set_explanation_mode(self, *, enabled: bool) -> None:
        """Toggle explanation mode for this activation.

        Args:
            enabled: When ``True``, detach the ``0.5 * (1 + erf(x / sqrt(2)))`` gate.
        """
        self._explanation_mode = enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply exact GELU, detaching its multiplicative gate in explanation mode.

        Args:
            x: Input tensor of arbitrary shape.

        Returns:
            Activated tensor of identical shape and dtype.
        """
        if not self._explanation_mode:
            return F.gelu(x)
        gate = (0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))).detach()
        return gate * x


class LayerScale(nn.Module):
    """Per-channel learnable residual multiplier matching DINOv3/ALOE ``lambda1`` keys."""

    def __init__(self, dim: int, init_value: float = 1.0) -> None:
        """Initialize the per-channel residual scale vector.

        Args:
            dim: Embedding channel count.
            init_value: Constant initialization value for ``lambda1``.
        """
        super().__init__()
        self.lambda1 = nn.Parameter(torch.full((dim,), float(init_value)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Multiply each token feature channel by ``self.lambda1``.

        Args:
            x: Tensor shaped ``(..., dim)``.

        Returns:
            Scaled tensor of identical shape.
        """
        return x * self.lambda1


class RegisterTokens(nn.Module):
    """Learned DINOv3 register tokens stored under ``self.tokens``."""

    def __init__(self, num_registers: int, hidden_size: int) -> None:
        """Initialize the learned register tokens.

        Args:
            num_registers: Number of register tokens (4 for ALOEv2-DINOv3).
            hidden_size: Transformer embedding dimension.

        Raises:
            ValueError: If ``num_registers <= 0``.
        """
        super().__init__()
        if num_registers <= 0:
            raise ValueError(f"RegisterTokens requires num_registers > 0; got {num_registers}.")
        self.num_registers = num_registers
        self.tokens = nn.Parameter(torch.empty(1, num_registers, hidden_size))
        nn.init.normal_(self.tokens, std=1e-6)

    def forward(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Expand the register tokens across ``batch_size``.

        Args:
            batch_size: Number of images in the batch.
            device: Target tensor device.
            dtype: Target tensor dtype.

        Returns:
            Tensor shaped ``(batch_size, num_registers, hidden_size)``.
        """
        return self.tokens.to(device=device, dtype=dtype).expand(batch_size, -1, -1)


class _AloeConvBlock(nn.Module):
    """Single conv-norm-act stage of ``AloeConvStem`` matching checkpoint parameter names."""

    def __init__(self, in_ch: int, out_ch: int, b: float, stride: int) -> None:
        """Initialize one ALOEv2 B-cos conv-stem block.

        Args:
            in_ch: Input channel count.
            out_ch: Output channel count.
            b: B-cos alignment exponent.
            stride: Spatial stride (2 when channels expand, else 1).
        """
        super().__init__()
        self.conv = BcosUnnormedConv2dV2(
            in_ch,
            out_ch,
            kernel_size=3,
            stride=stride,
            padding=1,
            b=b,
        )
        self.norm = GNLayerNormUncentered2d(out_ch)
        self.act = DetachableReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run conv, uncentered group norm, and detachable ReLU.

        Args:
            x: Feature map shaped ``(batch, in_ch, H, W)``.

        Returns:
            Feature map shaped ``(batch, out_ch, H / stride, W / stride)``.
        """
        return self.act(self.norm(self.conv(x)))


class AloeConvStem(nn.Module):
    """Six-layer ALOEv2 B-cos convolutional stem exposing multi-scale spatial features.

    With the default channel schedule ``(64, 128, 128, 256, 256, 512)`` on a 6-channel input:
    block 0 outputs ``(64, H/2, W/2)``, block 2 outputs ``(128, H/4, W/4)``, block 4 outputs
    ``(256, H/8, W/8)``, and block 5 outputs ``(512, H/16, W/16)``.
    """

    def __init__(
        self,
        in_channels: int = 6,
        channel_schedule: Sequence[int] = (64, 128, 128, 256, 256, 512),
        b_conv: float = 2.0,
    ) -> None:
        """Initialize the sequential ALOEv2 B-cos conv stem.

        Args:
            in_channels: Number of complementary input channels (6 for 3-channel images).
            channel_schedule: Output channel width of each 3x3 conv block.
            b_conv: B-cos alignment exponent for stem convolutions.

        Raises:
            ValueError: If ``channel_schedule`` is empty.
        """
        super().__init__()
        if not channel_schedule:
            raise ValueError("AloeConvStem requires a non-empty channel_schedule.")

        blocks: list[nn.Module] = []
        strides: list[int] = []
        prev = in_channels
        for out_ch in channel_schedule:
            stride = 2 if out_ch > prev else 1
            blocks.append(_AloeConvBlock(prev, out_ch, b=b_conv, stride=stride))
            strides.append(stride)
            prev = out_ch

        self.stem = nn.Sequential(*blocks)
        self.out_channels = prev
        self.channel_schedule = tuple(channel_schedule)
        self.strides = tuple(strides)
        self.downsampling_factor = math.prod(strides)
        # Collect the last block at each intermediate downsampling scale (H/2, H/4, H/8).
        self.skip_indices: tuple[int, ...] = self._resolve_skip_indices()
        self.skip_channels: tuple[int, ...] = tuple(
            self.channel_schedule[idx] for idx in self.skip_indices
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run all stem blocks and return only the deepest ``H/16`` feature map.

        Args:
            x: 6-channel complementary image tensor shaped ``(batch, 6, H, W)``.

        Returns:
            Stem output tensor shaped ``(batch, out_channels, H/16, W/16)``.
        """
        return self.stem(x)

    def forward_pyramid(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run all stem blocks while collecting the intermediate ``(H/2, H/4, H/8)`` skip maps.

        Args:
            x: 6-channel complementary image tensor shaped ``(batch, 6, H, W)``.

        Returns:
            Tuple ``(final_feat, skips)`` where ``final_feat`` has shape
            ``(batch, 512, H/16, W/16)`` and ``skips`` holds ``[s_half, s_quarter, s_eighth]``.
        """
        skips: list[torch.Tensor] = []
        skip_set = set(self.skip_indices)
        feat = x
        for idx, block in enumerate(self.stem):
            feat = block(feat)
            if idx in skip_set:
                skips.append(feat)
        return feat, skips

    def _resolve_skip_indices(self) -> tuple[int, ...]:
        """Return the last block index at each intermediate spatial scale before the final stride.

        Returns:
            Sorted tuple of stem block indices (e.g. ``(0, 2, 4)`` for the 6-block ALOE stem).
        """
        scale_to_last_idx: dict[int, int] = {}
        current_scale = 1
        for idx, stride in enumerate(self.strides):
            current_scale *= stride
            if current_scale < self.downsampling_factor:
                scale_to_last_idx[current_scale] = idx
        return tuple(scale_to_last_idx[scale] for scale in sorted(scale_to_last_idx))


class AloeVisionEmbeddings(nn.Module):
    """ALOEv2-DINOv3 patch embedding, CLS token, register tokens, and 2D RoPE table builder."""

    def __init__(self, spec: AloeBackboneSpec, *, in_channels: int = 6) -> None:
        """Initialize the conv stem, B-cos patch projection, CLS token, and registers.

        Args:
            spec: ALOEv2-DINOv3 architectural specification.
            in_channels: Number of complementary input channels entering the conv stem.
        """
        super().__init__()
        self.spec = spec
        self.patch_size = spec.patch_size
        self.head_dim = spec.hidden_size // spec.num_attention_heads
        self.rope_theta = spec.rope_theta

        self.conv_stem = AloeConvStem(
            in_channels=in_channels,
            channel_schedule=spec.conv_stem_channels,
            b_conv=spec.b_conv,
        )
        tile_size = max(
            1,
            (self.patch_size + self.conv_stem.downsampling_factor - 1)
            // self.conv_stem.downsampling_factor,
        )
        self.tile_size = tile_size
        flat_dim = self.conv_stem.out_channels * tile_size * tile_size

        self.patch_embedding = BcosUnnormedLinearV2(flat_dim, spec.hidden_size, b=spec.b_linear)
        nn.init.xavier_uniform_(self.patch_embedding.linear.weight)

        self.cls_token = nn.Parameter(torch.empty(1, 1, spec.hidden_size))
        nn.init.normal_(self.cls_token, std=1e-6)

        self.register_tokens = RegisterTokens(spec.num_registers, spec.hidden_size)
        self.num_prefix_tokens = 1 + spec.num_registers

    def get_position_embeddings(
        self,
        grid_h: int,
        grid_w: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute 2D RoPE ``(cos, sin)`` tables for ``[CLS, registers, patches]``.

        Args:
            grid_h: Patch grid height (``H // patch_size``).
            grid_w: Patch grid width (``W // patch_size``).
            device: Target tensor device.
            dtype: Target tensor dtype.

        Returns:
            Tuple ``(cos, sin)`` each shaped ``(1, num_prefix + grid_h * grid_w, head_dim)``.
        """
        return _compute_rope_2d_tables(
            head_dim=self.head_dim,
            grid_h=grid_h,
            grid_w=grid_w,
            num_prefix=self.num_prefix_tokens,
            device=device,
            dtype=dtype,
            theta=self.rope_theta,
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor], tuple[int, int]]:
        """Embed a 6-channel image into transformer tokens and return multi-scale stem skips.

        Args:
            pixel_values: Complementary input shaped ``(batch, 6, H, W)``.

        Returns:
            Tuple ``(tokens, stem_skips, (grid_h, grid_w))`` where ``tokens`` has shape
            ``(batch, 1 + num_registers + grid_h * grid_w, hidden_size)``.
        """
        dtype = self.patch_embedding.linear.weight.dtype
        batch_size = pixel_values.shape[0]
        device = pixel_values.device

        stem_feat, stem_skips = self.conv_stem.forward_pyramid(pixel_values.to(dtype=dtype))
        _, channels, feat_h, feat_w = stem_feat.shape
        grid_h = feat_h // self.tile_size
        grid_w = feat_w // self.tile_size

        if self.tile_size == 1:
            patches = stem_feat.permute(0, 2, 3, 1).contiguous().view(batch_size, -1, channels)
        else:
            patches = (
                stem_feat.reshape(
                    batch_size,
                    channels,
                    grid_h,
                    self.tile_size,
                    grid_w,
                    self.tile_size,
                )
                .permute(0, 2, 4, 1, 3, 5)
                .contiguous()
                .view(batch_size, grid_h * grid_w, channels * self.tile_size * self.tile_size)
            )

        patch_embeds = self.patch_embedding(patches)
        cls_tokens = self.cls_token.to(device=device, dtype=dtype).expand(batch_size, -1, -1)
        reg_tokens = self.register_tokens(batch_size, device, dtype)
        tokens = torch.cat((cls_tokens, reg_tokens, patch_embeds), dim=1)
        return tokens, stem_skips, (grid_h, grid_w)


class AloeAttention(nn.Module):
    """Bias-free ALOEv2 multi-head self-attention with 2D RoPE and B-cos output projection.

    In explanation mode, ``q`` and ``k`` are detached before RoPE and attention-weight formation so
    the softmax attention weights act as a frozen dynamic linear mixing matrix over ``v``.
    """

    def __init__(self, spec: AloeBackboneSpec) -> None:
        """Initialize fused QKV projection and B-cos output projection.

        Args:
            spec: ALOEv2-DINOv3 architectural specification.

        Raises:
            ValueError: If ``hidden_size`` is not divisible by ``num_attention_heads``.
        """
        super().__init__()
        if spec.hidden_size % spec.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({spec.hidden_size}) must be divisible by "
                f"num_attention_heads ({spec.num_attention_heads}).",
            )
        self.embed_dim = spec.hidden_size
        self.num_heads = spec.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim**-0.5
        self._explanation_mode = False

        self.qkv_proj = nn.Linear(self.embed_dim, 3 * self.embed_dim, bias=False)
        with torch.no_grad():
            qkv_view = self.qkv_proj.weight.view(3, self.embed_dim, self.embed_dim)
            for idx in range(3):
                nn.init.xavier_uniform_(qkv_view[idx])

        self.out_proj = BcosUnnormedLinearV2(self.embed_dim, self.embed_dim, b=spec.b_linear)
        nn.init.xavier_uniform_(self.out_proj.linear.weight)

    @property
    def is_explanation_mode(self) -> bool:
        """Return whether attention queries and keys are currently detached."""
        return self._explanation_mode

    def set_explanation_mode(self, *, enabled: bool) -> None:
        """Toggle explanation mode for this attention block.

        Args:
            enabled: When ``True``, detach ``q`` and ``k`` so attention weights are frozen.
        """
        self._explanation_mode = enabled

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        output_attentions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run fused QKV, optional 2D RoPE, scaled dot-product attention, and B-cos ``out_proj``.

        Args:
            hidden_states: Token sequence shaped ``(batch, seq_len, embed_dim)``.
            position_embeddings: Optional 2D RoPE ``(cos, sin)`` tables.
            output_attentions: When ``True``, materialize and return the attention weight matrix.

        Returns:
            Tuple ``(output, attn_weights)`` where ``output`` has shape
            ``(batch, seq_len, embed_dim)`` and ``attn_weights`` is ``None`` unless requested.
        """
        batch_size, seq_len, embed_dim = hidden_states.shape
        q, k, v = self.qkv_proj(hidden_states).split(self.embed_dim, dim=-1)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        if self._explanation_mode:
            q = q.detach()
            k = k.detach()

        if position_embeddings is not None:
            cos, sin = position_embeddings
            q, k = _apply_rotary_pos_emb(q, k, cos, sin)

        attn_weights: torch.Tensor | None = None
        if output_attentions or self._explanation_mode:
            attn_output, attn_weights = _eager_attention_forward(q, k, v, self.scale)
            if not output_attentions:
                attn_weights = None
        else:
            attn_output = F.scaled_dot_product_attention(
                q,
                k,
                v,
                scale=self.scale,
            )
            attn_output = attn_output.transpose(1, 2).contiguous()

        attn_output = attn_output.reshape(batch_size, seq_len, embed_dim)
        return self.out_proj(attn_output), attn_weights


class AloeMLP(nn.Module):
    """Bias-free two-layer B-cos MLP with detachable GELU activation."""

    def __init__(self, spec: AloeBackboneSpec) -> None:
        """Initialize the ALOEv2 transformer feed-forward block.

        Args:
            spec: ALOEv2-DINOv3 architectural specification.
        """
        super().__init__()
        self.activation_fn = DetachableGELU()
        self.fc1 = BcosUnnormedLinearV2(spec.hidden_size, spec.intermediate_size, b=spec.b_linear)
        self.fc2 = BcosUnnormedLinearV2(spec.intermediate_size, spec.hidden_size, b=spec.b_linear)
        nn.init.xavier_uniform_(self.fc1.linear.weight)
        nn.init.xavier_uniform_(self.fc2.linear.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Expand through B-cos ``fc1``, apply detachable GELU, and project back via ``fc2``.

        Args:
            x: Token tensor shaped ``(batch, seq_len, hidden_size)``.

        Returns:
            Token tensor of identical shape.
        """
        return self.fc2(self.activation_fn(self.fc1(x)))


class AloeEncoderLayer(nn.Module):
    """Pre-norm ALOEv2-DINOv3 transformer block with bias-free LayerNorm and LayerScale."""

    def __init__(self, spec: AloeBackboneSpec) -> None:
        """Initialize one ALOEv2 transformer layer.

        Args:
            spec: ALOEv2-DINOv3 architectural specification.
        """
        super().__init__()
        self.embed_dim = spec.hidden_size
        self.layer_norm1 = NoBiasDetachableLayerNorm(spec.hidden_size, eps=spec.layer_norm_eps)
        self.self_attn = AloeAttention(spec)
        self.layer_norm2 = NoBiasDetachableLayerNorm(spec.hidden_size, eps=spec.layer_norm_eps)
        self.mlp = AloeMLP(spec)
        self.layer_scale1 = LayerScale(spec.hidden_size, init_value=spec.layer_scale_init)
        self.layer_scale2 = LayerScale(spec.hidden_size, init_value=spec.layer_scale_init)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        output_attentions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run pre-norm attention + LayerScale residual, then pre-norm MLP + LayerScale residual.

        Args:
            hidden_states: Token sequence shaped ``(batch, seq_len, hidden_size)``.
            position_embeddings: Optional 2D RoPE ``(cos, sin)`` tables.
            output_attentions: Whether to return this layer's attention weight matrix.

        Returns:
            Tuple ``(updated_hidden_states, attn_weights)``.
        """
        residual = hidden_states
        normed = self.layer_norm1(hidden_states)
        attn_out, attn_weights = self.self_attn(
            normed,
            position_embeddings=position_embeddings,
            output_attentions=output_attentions,
        )
        hidden_states = residual + self.layer_scale1(attn_out)

        residual = hidden_states
        mlp_out = self.mlp(self.layer_norm2(hidden_states))
        hidden_states = residual + self.layer_scale2(mlp_out)
        return hidden_states, attn_weights


class AloeEncoderStack(nn.Module):
    """Stack of ``AloeEncoderLayer`` blocks matching ``vision_model.encoder.layers.*`` keys."""

    def __init__(self, spec: AloeBackboneSpec) -> None:
        """Initialize the transformer layer stack.

        Args:
            spec: ALOEv2-DINOv3 architectural specification.
        """
        super().__init__()
        self.layers = nn.ModuleList(
            [AloeEncoderLayer(spec) for _ in range(spec.num_hidden_layers)],
        )

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        output_last_attention: bool = False,
        tap_blocks: Sequence[int] = (),
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor]]:
        """Run all transformer encoder layers in sequence.

        Args:
            inputs_embeds: Initial token embeddings shaped ``(batch, seq_len, hidden_size)``.
            position_embeddings: Optional 2D RoPE ``(cos, sin)`` tables.
            output_last_attention: When ``True``, return attention weights from the final layer.
            tap_blocks: One-based block numbers whose outputs are returned (block ``k`` is the
                output of ``layers[k - 1]``, before ``post_layernorm``).

        Returns:
            Tuple ``(last_hidden_state, last_layer_attention, taps)`` where ``taps`` holds the
            requested block outputs in ascending block order.
        """
        hidden_states = inputs_embeds
        last_attn: torch.Tensor | None = None
        taps: list[torch.Tensor] = []
        last_idx = len(self.layers) - 1
        for idx, layer in enumerate(self.layers):
            want_attn = output_last_attention and idx == last_idx
            hidden_states, attn = layer(
                hidden_states,
                position_embeddings=position_embeddings,
                output_attentions=want_attn,
            )
            if want_attn:
                last_attn = attn
            if idx + 1 in tap_blocks:
                taps.append(hidden_states)
        return hidden_states, last_attn, taps


class AloeVisionTransformer(nn.Module):
    """Exact pure-PyTorch twin of ALOE's ``vision_model`` module hierarchy."""

    def __init__(self, spec: AloeBackboneSpec, *, in_channels: int = 6) -> None:
        """Initialize embeddings, encoder stack, and bias-free post-LayerNorm.

        Args:
            spec: ALOEv2-DINOv3 architectural specification.
            in_channels: Complementary input channel count (6 for 3-channel images).
        """
        super().__init__()
        self.spec = spec
        self.embeddings = AloeVisionEmbeddings(spec, in_channels=in_channels)
        self.encoder = AloeEncoderStack(spec)
        self.post_layernorm = NoBiasDetachableLayerNorm(spec.hidden_size, eps=spec.layer_norm_eps)

    def forward(
        self,
        pixel_values: torch.Tensor,
        *,
        output_last_attention: bool = False,
        tap_blocks: Sequence[int] = (),
    ) -> tuple[
        torch.Tensor,
        list[torch.Tensor],
        tuple[int, int],
        torch.Tensor | None,
        list[torch.Tensor],
    ]:
        """Run embeddings, 2D RoPE, transformer stack, and post-LayerNorm.

        Args:
            pixel_values: 6-channel complementary image tensor shaped ``(batch, 6, H, W)``.
            output_last_attention: When ``True``, also return last-layer attention weights.
            tap_blocks: One-based block numbers whose pre-norm outputs are also returned.

        Returns:
            Tuple ``(last_hidden_state, stem_skips, (grid_h, grid_w), last_attention, taps)``.
        """
        tokens, stem_skips, (grid_h, grid_w) = self.embeddings(pixel_values)
        position_embeddings = self.embeddings.get_position_embeddings(
            grid_h,
            grid_w,
            pixel_values.device,
            tokens.dtype,
        )
        encoded, last_attn, taps = self.encoder(
            tokens,
            position_embeddings=position_embeddings,
            output_last_attention=output_last_attention,
            tap_blocks=tap_blocks,
        )
        last_hidden_state = self.post_layernorm(encoded)
        return last_hidden_state, stem_skips, (grid_h, grid_w), last_attn, taps


class AloeDinoV3Encoder(nn.Module):
    """Multi-scale ALOEv2-DINOv3 encoder matching SMP's feature-pyramid interface.

    Accepts either a raw ``[0, 1]`` tensor of ``in_channels``, which the encoder ImageNet
    mean/std-normalizes (fixed buffers) and expands to ``[xn, 1 - xn]`` as the published
    checkpoints expect, or a pre-expanded ``2 * in_channels`` tensor taken to be ``[xn, 1 - xn]``
    already (used by ``explain_aloe_model``). Its ``state_dict`` contains the exact 112
    ``vision_model.*`` parameter keys of ``rmaser/aloe-v2-dinov3-small`` / ``-base`` so pretrained
    safetensors checkpoints load with ``strict=True``; the normalization buffers are not
    persistent.
    """

    input_mean: torch.Tensor
    input_std: torch.Tensor

    def __init__(
        self,
        encoder_backbone: str = "aloe_v2_dinov3_small",
        *,
        in_channels: int = 3,
        decoder_tap_blocks: Sequence[int] | None = None,
    ) -> None:
        """Initialize the ALOEv2-DINOv3 multi-scale encoder.

        Args:
            encoder_backbone: One of ``ALOE_BACKBONE_SPECS`` keys.
            in_channels: Number of raw input image channels before normalization and
                ``AddInverse``; must be 3 because the normalization uses ImageNet statistics.
            decoder_tap_blocks: One-based transformer block numbers (block ``k`` is the output of
                the ``k``-th layer, before ``post_layernorm``) whose patch-token grids are
                concatenated channel-wise into the ``H/16`` decoder input. ``None`` feeds the
                decoder only the final post-norm patch-token grid.

        Raises:
            ValueError: If ``encoder_backbone`` is not registered in ``ALOE_BACKBONE_SPECS``,
                ``in_channels`` is not 3, or ``decoder_tap_blocks`` is empty, repeats a block, or
                names a block outside ``1..num_hidden_layers``.
        """
        super().__init__()
        if encoder_backbone not in ALOE_BACKBONE_SPECS:
            raise ValueError(
                f"Unsupported ALOE backbone {encoder_backbone!r}; expected one of "
                f"{tuple(ALOE_BACKBONE_SPECS)}.",
            )
        if in_channels != len(_IMAGENET_MEAN):
            raise ValueError(
                f"AloeDinoV3Encoder normalizes with {len(_IMAGENET_MEAN)}-channel ImageNet "
                f"statistics; got in_channels={in_channels}.",
            )
        spec = ALOE_BACKBONE_SPECS[encoder_backbone]
        self.decoder_tap_blocks: tuple[int, ...] | None = None
        if decoder_tap_blocks is not None:
            blocks = tuple(decoder_tap_blocks)
            if (
                not blocks
                or len(set(blocks)) != len(blocks)
                or not all(1 <= block <= spec.num_hidden_layers for block in blocks)
            ):
                raise ValueError(
                    f"decoder_tap_blocks must be non-empty, unique block numbers in "
                    f"1..{spec.num_hidden_layers}; got {list(blocks)}.",
                )
            self.decoder_tap_blocks = tuple(sorted(blocks))
        self.spec = spec
        self.encoder_backbone = encoder_backbone
        self.in_channels = in_channels
        self.patch_size = spec.patch_size

        self.register_buffer(
            "input_mean",
            torch.tensor(_IMAGENET_MEAN).view(1, -1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "input_std",
            torch.tensor(_IMAGENET_STD).view(1, -1, 1, 1),
            persistent=False,
        )
        self.add_inverse = AddInverse()
        self.vision_model = AloeVisionTransformer(spec, in_channels=2 * in_channels)
        num_taps = 1 if self.decoder_tap_blocks is None else len(self.decoder_tap_blocks)
        self.out_channels: tuple[int, ...] = (
            in_channels,
            *self.vision_model.embeddings.conv_stem.skip_channels,
            num_taps * spec.hidden_size,
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Extract multi-scale features ``[input, s1(H/2), s2(H/4), s3(H/8), s4(H/16)]``.

        Args:
            x: Raw ``[0, 1]`` input shaped ``(batch, in_channels, H, W)`` or ``[xn, 1 - xn]``
                input shaped ``(batch, 2 * in_channels, H, W)`` with ``H`` and ``W`` divisible by
                16.

        Returns:
            List of five tensors ``[x, s1, s2, s3, s4]`` where ``s1..s3`` come from the B-cos
            conv stem and ``s4`` is the 2D reshaped DINOv3 transformer patch token grid (the
            channel-wise concatenation of the tapped block grids when ``decoder_tap_blocks`` is
            set).
        """
        features, _, _, _ = self.forward_with_tokens(x, output_last_attention=False)
        return features

    def forward_with_tokens(
        self,
        x: torch.Tensor,
        *,
        output_last_attention: bool = False,
    ) -> tuple[list[torch.Tensor], torch.Tensor, tuple[int, int], torch.Tensor | None]:
        """Extract multi-scale features alongside post-LayerNorm tokens and optional attention.

        Args:
            x: Raw ``[0, 1]`` or ``[xn, 1 - xn]`` input image tensor with spatial dimensions
                divisible by 16.
            output_last_attention: When ``True``, compute and return last-layer attention weights.

        Returns:
            Tuple ``(features, last_hidden_state, (grid_h, grid_w), last_attention)``.

        Raises:
            ValueError: If channel count or spatial divisibility by ``patch_size`` is invalid.
        """
        x6 = self._prepare_complementary_input(x)
        height, width = x6.shape[-2], x6.shape[-1]
        if height % self.patch_size != 0 or width % self.patch_size != 0:
            raise ValueError(
                f"AloeDinoV3Encoder requires H and W divisible by {self.patch_size}; "
                f"got ({height}, {width}).",
            )

        last_hidden, stem_skips, (grid_h, grid_w), last_attn, taps = self.vision_model(
            x6,
            output_last_attention=output_last_attention,
            tap_blocks=self.decoder_tap_blocks or (),
        )
        num_prefix = self.vision_model.embeddings.num_prefix_tokens
        decoder_tokens = [last_hidden] if self.decoder_tap_blocks is None else taps
        patch_grid = torch.cat(
            [_patch_token_grid(tokens, num_prefix, grid_h, grid_w) for tokens in decoder_tokens],
            dim=1,
        )
        features = [x, *stem_skips, patch_grid]
        return features, last_hidden, (grid_h, grid_w), last_attn

    def normalize_and_expand(self, x: torch.Tensor) -> torch.Tensor:
        """Map a raw ``[0, 1]`` image to the published input contract ``[xn, 1 - xn]``.

        Args:
            x: Image tensor shaped ``(batch, in_channels, H, W)`` with values in ``[0, 1]``.

        Returns:
            Tensor shaped ``(batch, 2 * in_channels, H, W)`` holding the ImageNet mean/std
            normalized image followed by its complement.
        """
        return self.add_inverse((x - self.input_mean) / self.input_std)

    def _prepare_complementary_input(self, x: torch.Tensor) -> torch.Tensor:
        """Convert a raw ``[0, 1]`` image to ``[xn, 1 - xn]`` or pass through a pre-expanded input.

        Args:
            x: Input tensor shaped ``(batch, C, H, W)`` or ``(batch, 2 * C, H, W)``.

        Returns:
            Complementary 6-channel tensor shaped ``(batch, 2 * C, H, W)``.

        Raises:
            ValueError: If ``x.shape[1]`` matches neither ``in_channels`` nor ``2 * in_channels``.
        """
        if x.shape[1] == self.in_channels:
            return self.normalize_and_expand(x)
        if x.shape[1] == 2 * self.in_channels:
            return x
        raise ValueError(
            f"Expected {self.in_channels} raw channels or {2 * self.in_channels} "
            f"complementary channels; got {x.shape[1]}.",
        )


class AloeBcosDecoder(nn.Module):
    """Bias-free multi-scale B-cos decoder restoring ``H/16..H/2`` features to ``(H, W)``."""

    def __init__(
        self,
        encoder_channels: Sequence[int],
        decoder_channels: Sequence[int] = _DEFAULT_ALOE_DECODER_CHANNELS,
        *,
        b: float = 2.0,
        max_out: int = 1,
    ) -> None:
        """Initialize the bias-free B-cos pyramid decoder.

        Args:
            encoder_channels: Encoder ``out_channels`` tuple with index 0 as the raw input.
            decoder_channels: Output channel widths from deepest (``H/8``) to full resolution.
            b: B-cos alignment exponent for decoder convolutions.
            max_out: Parallel MaxOut filter count per decoder output channel.

        Raises:
            ValueError: If ``len(decoder_channels)`` does not equal ``len(encoder_channels) - 1``.
        """
        super().__init__()
        stage_channels = list(encoder_channels[1:])[::-1]
        if len(decoder_channels) != len(stage_channels):
            raise ValueError(
                f"Expected {len(stage_channels)} decoder_channels to match encoder stages; "
                f"got {len(decoder_channels)}.",
            )
        in_channels = [stage_channels[0], *decoder_channels[:-1]]
        skip_channels = [*stage_channels[1:], 0]
        self.blocks = nn.ModuleList(
            [
                BcosDecoderBlock(in_ch, skip_ch, out_ch, b=b, max_out=max_out)
                for in_ch, skip_ch, out_ch in zip(
                    in_channels,
                    skip_channels,
                    decoder_channels,
                    strict=True,
                )
            ],
        )

    def forward(self, features: Sequence[torch.Tensor]) -> torch.Tensor:
        """Decode encoder feature pyramid back to full input resolution ``(H, W)``.

        Args:
            features: Encoder output list ``[input, s1(H/2), s2(H/4), s3(H/8), s4(H/16)]``.

        Returns:
            Decoded full-resolution feature map shaped ``(batch, decoder_channels[-1], H, W)``.
        """
        skips = list(features[1:])[::-1]
        x = skips[0]
        for block, skip in zip(self.blocks, [*skips[1:], None], strict=True):
            x = block(x, skip)
        return x


class AloeBcosSeg(nn.Module):
    """End-to-end dynamically linear ALOEv2-DINOv3 B-cos semantic segmentation network.

    Exposes ``encoder``, ``decoder``, and ``segmentation_head`` matching SMP conventions so both
    ``MetadataFusionModel`` (``bcos_film``, ``film``, ``cmfi``, etc.) and ``SegmentationModule``
    freezing hooks work seamlessly.
    """

    def __init__(
        self,
        encoder_backbone: str = "aloe_v2_dinov3_small",
        *,
        in_channels: int = 3,
        n_classes: int = 2,
        b_decoder: float = 2.0,
        max_out: int = 1,
        decoder_channels: Sequence[int] = _DEFAULT_ALOE_DECODER_CHANNELS,
        decoder_tap_blocks: Sequence[int] | None = None,
    ) -> None:
        """Initialize the ALOEv2-DINOv3 encoder, bias-free B-cos decoder, and segmentation head.

        Args:
            encoder_backbone: Registered ALOE backbone name.
            in_channels: Number of raw input image channels.
            n_classes: Number of output segmentation classes.
            b_decoder: B-cos alignment exponent for decoder and segmentation head.
            max_out: Parallel MaxOut filter count for decoder convolutions.
            decoder_channels: Output widths of the four decoder stages.
            decoder_tap_blocks: One-based transformer block numbers whose pre-norm patch-token
                grids, concatenated channel-wise, feed the decoder's ``H/16`` input; ``None``
                feeds it the final post-norm patch-token grid. See ``AloeDinoV3Encoder``.
        """
        super().__init__()
        self.encoder_backbone = encoder_backbone
        self.in_channels = in_channels
        self.n_classes = n_classes
        self.b_decoder = b_decoder
        self.max_out = max_out

        self.encoder = AloeDinoV3Encoder(
            encoder_backbone=encoder_backbone,
            in_channels=in_channels,
            decoder_tap_blocks=decoder_tap_blocks,
        )
        self.decoder = AloeBcosDecoder(
            self.encoder.out_channels,
            decoder_channels=decoder_channels,
            b=b_decoder,
            max_out=max_out,
        )
        self.segmentation_head = BcosConv2d(
            decoder_channels[-1],
            n_classes,
            kernel_size=1,
            padding=0,
            b=b_decoder,
            max_out=1,
        )

    def explanation_mode(self, *, enabled: bool = True) -> AbstractContextManager[None]:
        """Enter or exit exact dynamic-linearity explanation mode on this model.

        Args:
            enabled: Whether to detach all dynamic scales, norms, gates, and attention Q/K.

        Returns:
            Context manager restoring every submodule's previous explanation state on exit.
        """
        return explanation_mode(self, enabled=enabled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict per-pixel segmentation logits at the exact input resolution ``(H, W)``.

        Args:
            x: Raw ``[0, 1]`` input shaped ``(batch, in_channels, H, W)`` or ``[xn, 1 - xn]``
                input shaped ``(batch, 2 * in_channels, H, W)``.

        Returns:
            Segmentation logits shaped ``(batch, n_classes, H, W)``.
        """
        features = self.encoder(x)
        decoded = self.decoder(features)
        return self.segmentation_head(decoded)

    def explain_map(
        self,
        x: torch.Tensor,
        metadata: torch.Tensor | None = None,
        target_class: int = 1,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute positive pixelwise B-cos contribution map for ``target_class``.

        Args:
            x: Input image tensor shaped ``(batch, in_channels, H, W)`` in ``[0, 1]``.
            metadata: Unused on an unwrapped ``AloeBcosSeg``; pass a wrapped
                ``MetadataFusionModel`` to :func:`explain_aloe_model` when conditioning on
                metadata.
            target_class: Class index to explain.
            mask: Optional spatial weighting mask shaped ``(batch, H, W)`` or ``(batch, 1, H, W)``.

        Returns:
            Non-negative contribution map ``F.relu(signed_contrib)`` shaped ``(batch, 1, H, W)``.
        """
        _, positive_contrib, _, _ = self.explain_signed_and_verify(
            x,
            metadata=metadata,
            target_class=target_class,
            mask=mask,
        )
        return positive_contrib

    def explain_signed_and_verify(
        self,
        x: torch.Tensor,
        metadata: torch.Tensor | None = None,
        target_class: int = 1,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Compute signed and positive B-cos contributions, dynamic weights, and linearity error.

        Routes through :func:`explain_aloe_model`, so the returned error is the joint residual
        that accounts for the CLS and register tokens as well as the image.

        Args:
            x: Input image tensor shaped ``(batch, in_channels, H, W)`` in ``[0, 1]``.
            metadata: Optional metadata tensor (must be ``None`` on an unwrapped ``AloeBcosSeg``).
            target_class: Class index to explain.
            mask: Optional spatial weighting mask shaped ``(batch, H, W)`` or ``(batch, 1, H, W)``.

        Returns:
            Tuple ``(signed_contrib, positive_contrib, dynamic_weights_6ch, linearity_abs_error)``
            where ``dynamic_weights_6ch`` is the gradient with respect to ``[xn, 1 - xn]`` and
            ``linearity_abs_error`` is ``joint_linearity_abs_error`` of
            :func:`explain_aloe_model`.
        """
        decomp = explain_aloe_model(
            self,
            x,
            metadata=metadata,
            target_class=target_class,
            mask=mask,
        )
        return (
            decomp["signed_contrib"],
            decomp["positive_contrib"],
            decomp["dynamic_weights_6ch"],
            decomp["joint_linearity_abs_error"],
        )

    def explain_with_prefix_decomposition(
        self,
        x: torch.Tensor,
        metadata: torch.Tensor | None = None,
        target_class: int = 1,
        mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Compute exact image-plus-prefix (CLS + registers) dynamic-linear attribution.

        Args:
            x: Input image tensor shaped ``(batch, in_channels, H, W)`` in ``[0, 1]``.
            metadata: Optional metadata tensor (must be ``None`` on an unwrapped ``AloeBcosSeg``).
            target_class: Class index to explain.
            mask: Optional spatial weighting mask shaped ``(batch, H, W)`` or ``(batch, 1, H, W)``.

        Returns:
            Dictionary from :func:`explain_aloe_model` containing pixelwise contributions,
            per-prefix-token attributions, and both image-only and joint linearity residuals.
        """
        return explain_aloe_model(
            self,
            x,
            metadata=metadata,
            target_class=target_class,
            mask=mask,
        )

    @torch.no_grad()
    def get_attention_maps(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Extract last-layer CLS-to-patch attention maps and token L2 norm statistics.

        Args:
            x: Raw ``[0, 1]`` input shaped ``(batch, in_channels, H, W)`` or ``[xn, 1 - xn]``
                input shaped ``(batch, 2 * in_channels, H, W)``.

        Returns:
            Dictionary with keys:

            * ``"cls_to_patch"``: ``(batch, num_heads, grid_h, grid_w)`` CLS attention on patches.
            * ``"cls_to_patch_mean"``: ``(batch, 1, grid_h, grid_w)`` head-averaged CLS attention.
            * ``"last_layer_attention"``: ``(batch, num_heads, seq_len, seq_len)`` full matrix.
            * ``"cls_norm"``: ``(batch, 1)`` post-LayerNorm CLS token L2 norm.
            * ``"register_norms"``: ``(batch, num_registers)`` post-LayerNorm register token norms.
            * ``"patch_norms"``: ``(batch, grid_h, grid_w)`` post-LayerNorm patch token norms.
        """
        _, last_hidden, (grid_h, grid_w), last_attn = self.encoder.forward_with_tokens(
            x,
            output_last_attention=True,
        )
        assert last_attn is not None
        num_prefix = self.encoder.vision_model.embeddings.num_prefix_tokens
        batch_size = x.shape[0]
        num_heads = last_attn.shape[1]

        cls_to_patch = last_attn[:, :, 0, num_prefix:].reshape(
            batch_size,
            num_heads,
            grid_h,
            grid_w,
        )
        cls_to_patch_mean = cls_to_patch.mean(dim=1, keepdim=True)

        token_norms = torch.linalg.vector_norm(last_hidden, dim=-1)
        cls_norm = token_norms[:, :1]
        register_norms = token_norms[:, 1:num_prefix]
        patch_norms = token_norms[:, num_prefix:].reshape(batch_size, grid_h, grid_w)

        return {
            "cls_to_patch": cls_to_patch,
            "cls_to_patch_mean": cls_to_patch_mean,
            "last_layer_attention": last_attn,
            "cls_norm": cls_norm,
            "register_norms": register_norms,
            "patch_norms": patch_norms,
        }


def build_aloe_bcos_seg(
    encoder_backbone: str = "aloe_v2_dinov3_small",
    *,
    pretrained_weights: str | Path | None = None,
    in_channels: int = 3,
    n_classes: int = 2,
    b_decoder: float = 2.0,
    max_out: int = 1,
    activation: str | None = None,
    decoder_tap_blocks: Sequence[int] | None = None,
) -> AloeBcosSeg:
    """Build an ``AloeBcosSeg`` model and optionally load pretrained ALOEv2 weights strictly.

    Args:
        encoder_backbone: ``"aloe_v2_dinov3_small"`` or ``"aloe_v2_dinov3_base"``.
        pretrained_weights: ``"aloe"`` (downloads/reuses HF ``model.safetensors``), a local
            checkpoint path, or ``None`` for random init.
        in_channels: Number of raw input image channels.
        n_classes: Number of segmentation classes.
        b_decoder: B-cos alignment exponent for decoder and segmentation head.
        max_out: Parallel MaxOut filter count for decoder convolutions.
        activation: Must be ``None`` because B-cos models emit linear logits directly.
        decoder_tap_blocks: One-based transformer block numbers whose pre-norm patch-token grids
            feed the decoder, or ``None`` for the final post-norm grid only.

    Returns:
        Instantiated ``AloeBcosSeg`` model.

    Raises:
        ValueError: If ``activation`` is not ``None``, ``encoder_backbone`` is unsupported, or
            ``pretrained_weights`` is an unsupported named selector.
    """
    if activation is not None:
        raise ValueError(
            f"AloeBcosSeg emits linear logits and does not support activation={activation!r}.",
        )

    model = AloeBcosSeg(
        encoder_backbone=encoder_backbone,
        in_channels=in_channels,
        n_classes=n_classes,
        b_decoder=b_decoder,
        max_out=max_out,
        decoder_tap_blocks=decoder_tap_blocks,
    )
    if pretrained_weights is not None:
        load_aloe_encoder_weights(model.encoder, pretrained_weights)
    return model


def load_aloe_encoder_weights(
    encoder: AloeDinoV3Encoder,
    source: str | Path,
) -> int:
    """Load ALOEv2-DINOv3 weights into ``encoder`` with ``strict=True``.

    Args:
        encoder: Target ``AloeDinoV3Encoder`` instance.
        source: Either the named selector ``"aloe"``, which resolves ``model.safetensors`` from
            ``encoder.spec.hf_repo_id``, or a path to a local ``.safetensors`` / PyTorch
            checkpoint file.

    Returns:
        Number of parameter tensors loaded into ``encoder``.

    Raises:
        ValueError: If ``source`` is an unrecognized named weight selector.
        FileNotFoundError: If ``source`` names a local checkpoint file that does not exist.
        RuntimeError: If the state dict does not match ``encoder``'s 112 keys with ``strict=True``.
    """
    if isinstance(source, Path):
        weight_path = source
    elif source in _ALOE_NAMED_WEIGHTS:
        weight_path = _resolve_aloe_safetensors_path(encoder.spec.hf_repo_id)
    elif "/" in source or "\\" in source or source.endswith((".safetensors", ".pth", ".pt")):
        weight_path = Path(source)
    else:
        raise ValueError(
            f"Unsupported pretrained_weights={source!r} for AloeBcosSeg; expected one of "
            f"{sorted(_ALOE_NAMED_WEIGHTS)}, a checkpoint path, or None.",
        )

    if not weight_path.is_file():
        raise FileNotFoundError(f"ALOE checkpoint file not found: {weight_path}")

    state_dict = _load_safetensors_or_torch(weight_path)
    encoder.load_state_dict(state_dict, strict=True)
    logging.getLogger(__name__).info(
        f"Loaded {len(state_dict)} ALOE encoder tensors with strict=True from {weight_path}",
    )
    return len(state_dict)


def _extract_aloe_prefix_attributions(
    x_6ch: torch.Tensor,
    embeddings: AloeVisionEmbeddings,
    captured_tokens: list[torch.Tensor],
    grad_cls: torch.Tensor | None,
    grad_reg: torch.Tensor | None,
    score: torch.Tensor,
) -> tuple[torch.Tensor, list[str], torch.Tensor]:
    """Extract per-token and total prefix attributions across CLS and register tokens.

    Args:
        x_6ch: Prepared 6-channel complementary image tensor.
        embeddings: ALOE vision embedding module holding CLS and register tokens.
        captured_tokens: Captured forward token tensors with retained gradients.
        grad_cls: Gradient with respect to ``embeddings.cls_token``, or ``None``.
        grad_reg: Gradient with respect to ``embeddings.register_tokens.tokens``, or ``None``.
        score: Scalar target class margin tensor used for prefix dtype/device alignment.

    Returns:
        Tuple ``(prefix_attr, prefix_labels, prefix_total)``.
    """
    num_prefix = embeddings.num_prefix_tokens
    prefix_labels = ["cls", *(f"reg_{idx}" for idx in range(embeddings.spec.num_registers))]
    tok_grad = captured_tokens[0].grad if captured_tokens else None
    if captured_tokens and tok_grad is not None:
        tok = captured_tokens[0]
        prefix_attr = (tok[:, :num_prefix].detach() * tok_grad[:, :num_prefix].detach()).sum(
            dim=-1,
        )
    else:
        cls_term = (
            torch.zeros(x_6ch.shape[0], 1, device=x_6ch.device, dtype=x_6ch.dtype)
            if grad_cls is None
            else (grad_cls.detach() * embeddings.cls_token.detach())
            .sum(dim=-1)
            .expand(x_6ch.shape[0], -1)
        )
        reg_term = (
            torch.zeros(
                x_6ch.shape[0],
                embeddings.spec.num_registers,
                device=x_6ch.device,
                dtype=x_6ch.dtype,
            )
            if grad_reg is None
            else (grad_reg.detach() * embeddings.register_tokens.tokens.detach())
            .sum(dim=-1)
            .expand(x_6ch.shape[0], -1)
        )
        prefix_attr = torch.cat((cls_term, reg_term), dim=1)

    prefix_total = torch.tensor(0.0, device=score.device, dtype=score.dtype)
    if grad_cls is not None:
        prefix_total = prefix_total + (grad_cls.detach() * embeddings.cls_token.detach()).sum()
    if grad_reg is not None:
        prefix_total = (
            prefix_total + (grad_reg.detach() * embeddings.register_tokens.tokens.detach()).sum()
        )
    return prefix_attr, prefix_labels, prefix_total


def explain_aloe_model(
    model: nn.Module,
    x: torch.Tensor,
    metadata: torch.Tensor | None = None,
    target_class: int = 1,
    mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compute exact dynamic-linear attribution separating image pixels and CLS/register tokens.

    In explanation mode, ``AloeBcosSeg`` (standalone or wrapped with ``bcos_film``) satisfies the
    exact linear decomposition:

    ``score == (grad_x6 * x6).sum() + (grad_cls * cls).sum() + (grad_reg * reg).sum()``

    matching ALOE's ``explanation.py`` prefix-token accounting. ``x6`` is the model's own input
    ``[xn, 1 - xn]`` (ImageNet-normalized image plus its complement), as in the reference
    ``explain``, so ``signed_contrib`` and ``dynamic_weights_6ch`` are with respect to ``xn``.

    Args:
        model: ``AloeBcosSeg`` or ``MetadataFusionModel`` wrapping an ``AloeBcosSeg``.
        x: Input image tensor shaped ``(batch, C, H, W)`` in ``[0, 1]``, or an already
            ``[xn, 1 - xn]`` tensor shaped ``(batch, 2 * C, H, W)``.
        metadata: Optional metadata tensor shaped ``(batch, metadata_dim)`` for fused models.
        target_class: Class index whose margin/logit is explained.
        mask: Optional spatial weighting mask shaped ``(batch, H, W)`` or ``(batch, 1, H, W)``.

    Returns:
        Dictionary containing ``signed_contrib``, ``positive_contrib``, ``dynamic_weights_6ch``,
        ``prefix_token_attributions`` (``(batch, 1 + num_registers)``), ``prefix_token_labels``,
        ``score``, ``image_linearity_abs_error``, and ``joint_linearity_abs_error``.

    Raises:
        ValueError: If ``metadata`` is passed to an unwrapped model, the input channel count is
            invalid, or ``target_class`` is out of range.
        TypeError: If ``model`` does not wrap or inherit from ``AloeBcosSeg``.
    """
    base_model = getattr(model, "base_model", model)
    if not isinstance(base_model, AloeBcosSeg):
        raise TypeError(
            f"explain_aloe_model expects AloeBcosSeg or a wrapper around it; got "
            f"{type(base_model).__name__}.",
        )

    x_6ch, is_fused = _prepare_bcos_6ch_input(
        model,
        x,
        metadata,
        expand_fn=base_model.encoder.normalize_and_expand,
        model_label="AloeBcosSeg",
    )
    embeddings = base_model.encoder.vision_model.embeddings
    captured_tokens: list[torch.Tensor] = []

    def _capture_tokens(_module: nn.Module, _args: tuple[Any, ...], output: Any) -> None:
        """Retain gradients on the embedded ``[CLS, registers, patches]`` token sequence."""
        tokens = output[0] if isinstance(output, tuple) else output
        if isinstance(tokens, torch.Tensor) and tokens.requires_grad:
            tokens.retain_grad()
            captured_tokens.append(tokens)

    handle = embeddings.register_forward_hook(_capture_tokens)
    try:
        with torch.enable_grad(), explanation_mode(model, enabled=True):
            if is_fused:
                detached_meta = None if metadata is None else metadata.detach()
                logits = model(x_6ch, detached_meta)
            else:
                logits = model(x_6ch)

            score = _resolve_bcos_region_and_score(logits, target_class, mask)
            grad_inputs = [x_6ch, embeddings.cls_token, embeddings.register_tokens.tokens]
            grad_x6, grad_cls, grad_reg = torch.autograd.grad(
                score,
                grad_inputs,
                retain_graph=False,
                create_graph=False,
                allow_unused=True,
            )
    finally:
        handle.remove()

    assert grad_x6 is not None
    signed_contrib = (grad_x6 * x_6ch.detach()).sum(dim=1, keepdim=True)
    positive_contrib = F.relu(signed_contrib)
    prefix_attr, prefix_labels, prefix_total = _extract_aloe_prefix_attributions(
        x_6ch,
        embeddings,
        captured_tokens,
        grad_cls,
        grad_reg,
        score,
    )

    score_val = score.detach()
    img_sum = signed_contrib.sum()
    image_err = float((img_sum - score_val).abs().item())
    joint_err = float((img_sum + prefix_total - score_val).abs().item())

    return {
        "signed_contrib": signed_contrib,
        "positive_contrib": positive_contrib,
        "dynamic_weights_6ch": grad_x6.detach(),
        "prefix_token_attributions": prefix_attr.detach(),
        "prefix_token_labels": prefix_labels,
        "score": float(score_val.item()),
        "image_linearity_abs_error": image_err,
        "joint_linearity_abs_error": joint_err,
    }


def _patch_token_grid(
    tokens: torch.Tensor,
    num_prefix: int,
    grid_h: int,
    grid_w: int,
) -> torch.Tensor:
    """Drop the CLS and register tokens and reshape the patch tokens into a 2D feature map.

    Args:
        tokens: Token sequence shaped ``(batch, num_prefix + grid_h * grid_w, hidden_size)``.
        num_prefix: Number of leading CLS and register tokens.
        grid_h: Patch grid height.
        grid_w: Patch grid width.

    Returns:
        Feature map shaped ``(batch, hidden_size, grid_h, grid_w)``.
    """
    batch_size, _, hidden_size = tokens.shape
    return (
        tokens[:, num_prefix:, :]
        .transpose(1, 2)
        .contiguous()
        .view(batch_size, hidden_size, grid_h, grid_w)
    )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Apply standard RoPE half-rotation ``[x1, x2] -> [-x2, x1]`` on the last dimension.

    Args:
        x: Tensor whose trailing dimension is even.

    Returns:
        Half-rotated tensor of identical shape.
    """
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 2D rotary position embeddings to query and key tensors.

    Args:
        q: Query tensor shaped ``(batch, num_heads, seq_len, head_dim)``.
        k: Key tensor shaped ``(batch, num_heads, seq_len, head_dim)``.
        cos: Cosine table shaped ``(1, seq_len, head_dim)``.
        sin: Sine table shaped ``(1, seq_len, head_dim)``.

    Returns:
        Tuple of rotated ``(q, k)`` tensors.
    """
    cos_b = cos.unsqueeze(1)
    sin_b = sin.unsqueeze(1)
    q_rot = q * cos_b + _rotate_half(q) * sin_b
    k_rot = k * cos_b + _rotate_half(k) * sin_b
    return q_rot, k_rot


def _compute_rope_2d_tables(
    *,
    head_dim: int,
    grid_h: int,
    grid_w: int,
    num_prefix: int,
    device: torch.device,
    dtype: torch.dtype,
    theta: float = 100.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute DINOv3-compatible 2D RoPE ``(cos, sin)`` tables with identity prefix rows.

    Args:
        head_dim: Per-head channel width (must be divisible by 4).
        grid_h: Patch grid height.
        grid_w: Patch grid width.
        num_prefix: Number of leading non-patch tokens (CLS + registers).
        device: Target tensor device.
        dtype: Target tensor dtype.
        theta: RoPE frequency base (``100.0`` for DINOv3 / ALOEv2).

    Returns:
        Tuple ``(cos, sin)`` each shaped ``(1, num_prefix + grid_h * grid_w, head_dim)``.

    Raises:
        ValueError: If ``head_dim`` is not divisible by 4.
    """
    if head_dim % 4 != 0:
        raise ValueError(f"2D RoPE requires head_dim divisible by 4; got {head_dim}.")

    inv_freq = 1.0 / (
        theta ** torch.arange(0.0, 1.0, 4.0 / head_dim, device=device, dtype=torch.float32)
    )
    coords_h = torch.arange(0.5, grid_h, device=device, dtype=torch.float32) / grid_h
    coords_w = torch.arange(0.5, grid_w, device=device, dtype=torch.float32) / grid_w
    coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1)
    patch_coords = 2.0 * coords.flatten(0, 1) - 1.0

    angles = 2.0 * math.pi * patch_coords[:, :, None] * inv_freq[None, None, :]
    angles = angles.flatten(1, 2).tile(2)
    patch_cos = torch.cos(angles)
    patch_sin = torch.sin(angles)

    if num_prefix > 0:
        pref_cos = torch.ones(num_prefix, head_dim, device=device, dtype=torch.float32)
        pref_sin = torch.zeros(num_prefix, head_dim, device=device, dtype=torch.float32)
        cos = torch.cat((pref_cos, patch_cos), dim=0).unsqueeze(0).to(dtype=dtype)
        sin = torch.cat((pref_sin, patch_sin), dim=0).unsqueeze(0).to(dtype=dtype)
    else:
        cos = patch_cos.unsqueeze(0).to(dtype=dtype)
        sin = patch_sin.unsqueeze(0).to(dtype=dtype)
    return cos, sin


def _eager_attention_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scaled dot-product attention with FP32 softmax and materialized weights.

    Args:
        query: Tensor shaped ``(batch, num_heads, seq_len, head_dim)``.
        key: Tensor shaped ``(batch, num_heads, seq_len, head_dim)``.
        value: Tensor shaped ``(batch, num_heads, seq_len, head_dim)``.
        scaling: Scalar attention scaling factor ``head_dim ** -0.5``.

    Returns:
        Tuple ``(attn_output, attn_weights)`` with ``attn_output`` shaped
        ``(batch, seq_len, num_heads, head_dim)`` and ``attn_weights`` shaped
        ``(batch, num_heads, seq_len, seq_len)``.
    """
    attn_scores = torch.matmul(query, key.transpose(-1, -2)) * scaling
    attn_weights = F.softmax(attn_scores, dim=-1, dtype=torch.float32).to(dtype=query.dtype)
    attn_output = torch.matmul(attn_weights, value)
    return attn_output.transpose(1, 2).contiguous(), attn_weights


def _resolve_aloe_safetensors_path(repo_id: str) -> Path:
    """Resolve ``model.safetensors`` from project cache, user HF cache, or Hugging Face Hub.

    Checks the active project-local HF cache first, then the default user cache
    (``~/.cache/huggingface/hub``) offline so pre-downloaded snapshots are reused without network
    traffic, and falls back to downloading into the active HF cache.

    Args:
        repo_id: Hugging Face model repository identifier.

    Returns:
        Local filesystem path to ``model.safetensors``.
    """
    try:
        cached = hf_hub_download(
            repo_id=repo_id,
            filename="model.safetensors",
            local_files_only=True,
        )
        return Path(cached)
    except Exception as exc:
        logging.getLogger(__name__).debug(f"ALOE safetensors not found in active HF cache for {repo_id}: {exc}")

    user_cache = Path.home() / ".cache" / "huggingface" / "hub"
    if user_cache.is_dir():
        try:
            cached_user = hf_hub_download(
                repo_id=repo_id,
                filename="model.safetensors",
                cache_dir=str(user_cache),
                local_files_only=True,
            )
            return Path(cached_user)
        except Exception as exc:
            logging.getLogger(__name__).debug(f"ALOE safetensors not found in user HF cache for {repo_id}: {exc}")

    return Path(hf_hub_download(repo_id=repo_id, filename="model.safetensors"))


def _load_safetensors_or_torch(path: Path) -> dict[str, torch.Tensor]:
    """Read an encoder state dictionary from a ``.safetensors`` or PyTorch checkpoint file.

    Args:
        path: Local checkpoint file path.

    Returns:
        Mapping of parameter names to CPU tensors.

    Raises:
        TypeError: If a PyTorch file does not contain a state dictionary mapping.
    """
    if path.suffix == ".safetensors":
        return dict(load_safetensors(str(path), device="cpu"))
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        raise TypeError(f"Expected a state_dict mapping in {path}; got {type(raw).__name__}.")
    for key in ("state_dict", "model"):
        nested = raw.get(key)
        if isinstance(nested, dict):
            return nested
    return raw
