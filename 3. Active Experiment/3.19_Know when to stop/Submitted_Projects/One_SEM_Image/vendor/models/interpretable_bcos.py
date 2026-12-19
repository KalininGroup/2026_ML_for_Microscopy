"""End-to-end anti-aliased B-cos U-Net for inherently interpretable SEM segmentation.

Every layer from the 6-channel complementary input ``[x, 1 - x]`` through the ResNet encoder,
U-Net decoder and segmentation head is bias-free and dynamically linear:

``y(x) = W(x) @ [x, 1 - x]``

In explanation mode, all input-dependent cosine scaling factors and uncentered normalization
denominators are detached so ``torch.autograd.grad(score, x_6ch)`` recovers the exact linear
weight matrix ``W(x)`` satisfying ``(W(x) * x_6ch).sum() == score`` to floating-point precision.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from contextlib import AbstractContextManager, contextmanager
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models as tv_models

import logging

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

__all__ = [
    "AddInverse",
    "BatchNormUncentered2d",
    "BcosBasicBlock",
    "BcosBottleneck",
    "BcosConv2d",
    "BcosDecoderBlock",
    "BcosResNetEncoder",
    "BcosUnet",
    "BcosUnetDecoder",
    "BcosUnetRaw",
    "BlurPool2d",
    "DetachedRMSNorm2d",
    "build_bcos_unet",
    "explain_bcos_model",
    "explanation_mode",
    "transfer_resnet_weights_to_bcos_encoder",
]

_DEFAULT_DECODER_CHANNELS = (256, 128, 64, 32, 16)


class AddInverse(nn.Module):
    """Append the pixelwise complement ``1 - x`` along the channel dimension.

    Transforms a ``[0, 1]`` image of ``C`` channels into ``[x, 1 - x]`` of ``2C`` channels so dark
    and bright grayscale SEM features occupy distinct angular directions for cosine similarity.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Concatenate ``x`` and ``1 - x`` along the channel axis.

        Args:
            x: Input tensor shaped ``(batch, channels, height, width)`` with values in ``[0, 1]``.

        Returns:
            Tensor shaped ``(batch, 2 * channels, height, width)``.
        """
        return torch.cat((x, 1.0 - x), dim=1)


class BlurPool2d(nn.Module):
    """Anti-aliased depthwise downsampling with a fixed 3x3 binomial low-pass kernel.

    Uses the normalized outer product ``[1, 2, 1]^T [1, 2, 1] / 16`` with zero bias (Zhang, ICML
    2019). Because it is a fixed, bias-free linear operator, it preserves exact dynamic linearity
    while suppressing checkerboard aliasing on periodic textures.
    """

    kernel: torch.Tensor

    def __init__(self, channels: int, stride: int = 2) -> None:
        """Initialize the fixed depthwise binomial filter.

        Args:
            channels: Number of channels to filter depthwise.
            stride: Spatial downsampling stride.

        Raises:
            ValueError: If ``channels`` or ``stride`` is not positive.
        """
        super().__init__()
        if channels <= 0:
            raise ValueError(f"BlurPool2d requires positive channels; got {channels}.")
        if stride <= 0:
            raise ValueError(f"BlurPool2d requires positive stride; got {stride}.")
        self.channels = channels
        self.stride = stride
        k1d = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32)
        k2d = torch.outer(k1d, k1d) / 16.0
        kernel = k2d.view(1, 1, 3, 3).repeat(channels, 1, 1, 1)
        self.register_buffer("kernel", kernel, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply low-pass filtering and strided subsampling.

        Args:
            x: Feature map shaped ``(batch, channels, height, width)``.

        Returns:
            Anti-aliased feature map downsampled by ``self.stride``.
        """
        return F.conv2d(
            x,
            self.kernel.to(dtype=x.dtype),
            bias=None,
            stride=self.stride,
            padding=1,
            groups=self.channels,
        )


class BatchNormUncentered2d(nn.Module):
    """Bias-free, mean-free 2D batch normalization using the uncentered second moment.

    Divides each channel by ``sqrt(E[x^2] + eps)`` and scales by a learnable ``weight`` without
    subtracting the mean or adding a shift bias, following B-cos v2. In explanation mode, the
    batch-mode RMS denominator is detached and running statistics are not updated, preserving exact
    dynamic linearity ``y = W(x)x``.
    """

    running_mean_sq: torch.Tensor
    num_batches_tracked: torch.Tensor

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        *,
        affine: bool = True,
    ) -> None:
        """Initialize uncentered batch normalization parameters and running buffers.

        Args:
            num_features: Number of input channels.
            eps: Small constant added inside the square root for numerical stability.
            momentum: Exponential moving average momentum for ``running_mean_sq``.
            affine: Whether to include a learnable per-channel multiplicative scale ``weight``.
        """
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self._explanation_mode = False

        self.weight: nn.Parameter | None
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
        else:
            self.register_parameter("weight", None)
        self.register_buffer("running_mean_sq", torch.ones(num_features))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))

    @property
    def is_explanation_mode(self) -> bool:
        """Return whether the layer currently detaches its normalization denominator."""
        return self._explanation_mode

    def set_explanation_mode(self, *, enabled: bool) -> None:
        """Toggle explanation mode for this normalization layer.

        Args:
            enabled: When ``True``, detach the batch RMS denominator and freeze running updates.
        """
        self._explanation_mode = enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Scale each channel by the inverse uncentered root-mean-square.

        Args:
            x: Feature map shaped ``(batch, num_features, height, width)``.

        Returns:
            Scaled feature map of the same shape and dtype as ``x``.
        """
        acc_dtype = torch.float32 if x.dtype in {torch.float16, torch.bfloat16} else x.dtype
        if self.training:
            batch_ms = x.to(dtype=acc_dtype).pow(2).mean(dim=(0, 2, 3))
            if not self._explanation_mode:
                with torch.no_grad():
                    detached_ms = batch_ms.detach().to(dtype=self.running_mean_sq.dtype)
                    if int(self.num_batches_tracked.item()) == 0:
                        self.running_mean_sq.copy_(detached_ms)
                    else:
                        self.running_mean_sq.mul_(1.0 - self.momentum).add_(
                            detached_ms,
                            alpha=self.momentum,
                        )
                    self.num_batches_tracked.add_(1)
            rms = (batch_ms + self.eps).sqrt()
            if self._explanation_mode:
                rms = rms.detach()
        else:
            rms = (self.running_mean_sq.to(dtype=acc_dtype) + self.eps).sqrt()

        scale = (1.0 / rms).view(1, -1, 1, 1)
        if self.weight is not None:
            scale = self.weight.to(dtype=acc_dtype).view(1, -1, 1, 1) * scale
        return x * scale.to(dtype=x.dtype)


class DetachedRMSNorm2d(nn.Module):
    """Bias-free, mean-free per-sample spatial RMS normalization with detached explanation scale.

    Divides each sample and channel by its spatial RMS ``sqrt(mean_{h,w}(x^2) + eps)`` and applies
    a learnable multiplicative ``weight``. In explanation mode the RMS denominator is detached so
    the transformation remains strictly linear in the input.
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        *,
        affine: bool = True,
    ) -> None:
        """Initialize spatial RMS normalization.

        Args:
            num_features: Number of channels.
            eps: Small constant added inside the square root for numerical stability.
            affine: Whether to include a learnable per-channel multiplicative scale ``weight``.
        """
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self._explanation_mode = False
        self.weight: nn.Parameter | None
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
        else:
            self.register_parameter("weight", None)

    @property
    def is_explanation_mode(self) -> bool:
        """Return whether the layer currently detaches its RMS denominator."""
        return self._explanation_mode

    def set_explanation_mode(self, *, enabled: bool) -> None:
        """Toggle explanation mode for this normalization layer.

        Args:
            enabled: When ``True``, detach the per-sample spatial RMS denominator.
        """
        self._explanation_mode = enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize each sample and channel by its spatial RMS.

        Args:
            x: Feature map shaped ``(batch, num_features, height, width)``.

        Returns:
            Scaled feature map of the same shape and dtype as ``x``.
        """
        acc_dtype = torch.float32 if x.dtype in {torch.float16, torch.bfloat16} else x.dtype
        rms = (x.to(dtype=acc_dtype).pow(2).mean(dim=(-2, -1), keepdim=True) + self.eps).sqrt()
        if self._explanation_mode:
            rms = rms.detach()
        scale = 1.0 / rms
        if self.weight is not None:
            scale = self.weight.to(dtype=acc_dtype).view(1, -1, 1, 1) * scale
        return x * scale.to(dtype=x.dtype)


class BcosConv2d(nn.Module):
    """Bias-free B-cos 2D convolution with unit-normalized weights and optional MaxOut.

    Computes ``(|cos(x_patch, w_hat)|^(b - 1)) * (w_hat · x_patch)`` where ``w_hat`` is the
    L2-normalized filter vector. When ``max_out > 1``, evaluates ``max_out`` parallel B-cos filters
    per output channel and takes the elementwise maximum, which remains piecewise dynamically
    linear with exact argmax routing.
    """

    _patch_ones: torch.Tensor | None

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        b: float = 2.0,
        max_out: int = 1,
        eps: float = 1e-6,
    ) -> None:
        """Initialize a B-cos convolution layer.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels after optional MaxOut reduction.
            kernel_size: Convolution kernel height and width.
            stride: Convolution stride.
            padding: Zero-padding added to both sides of the input.
            b: Alignment exponent ``B`` (``b >= 1``). ``b = 2.0`` gives ``|cos| * linear_out``.
            max_out: Number of parallel B-cos filters per output channel reduced by maximum.
            eps: Small constant for weight and patch norm stability.

        Raises:
            ValueError: If ``b < 1`` or ``max_out < 1``.
        """
        super().__init__()
        if b < 1.0:
            raise ValueError(f"BcosConv2d requires b >= 1.0; got {b}.")
        if max_out < 1:
            raise ValueError(f"BcosConv2d requires max_out >= 1; got {max_out}.")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _to_pair(kernel_size)
        self.stride = _to_pair(stride)
        self.padding = _to_pair(padding)
        self.b = float(b)
        self.max_out = int(max_out)
        self.eps = float(eps)
        self._explanation_mode = False

        k_h, k_w = self.kernel_size
        self.weight = nn.Parameter(torch.empty(out_channels * self.max_out, in_channels, k_h, k_w))
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="linear")

        if self.kernel_size != (1, 1):
            self.register_buffer(
                "_patch_ones",
                torch.ones(1, 1, k_h, k_w, dtype=torch.float32),
                persistent=False,
            )
        else:
            self.register_buffer("_patch_ones", None, persistent=False)

    @property
    def is_explanation_mode(self) -> bool:
        """Return whether the layer currently detaches its cosine dynamic scale."""
        return self._explanation_mode

    def set_explanation_mode(self, *, enabled: bool) -> None:
        """Toggle explanation mode for this B-cos convolution.

        Args:
            enabled: When ``True``, detach ``|cos|^(b - 1)`` so backward returns exact ``W(x)``.
        """
        self._explanation_mode = enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply unit-normalized B-cos convolution and optional MaxOut.

        Args:
            x: Input feature map shaped ``(batch, in_channels, height, width)``.

        Returns:
            Output feature map shaped ``(batch, out_channels, height_out, width_out)``.
        """
        w_norm = self.weight.flatten(1).norm(p=2, dim=1).view(-1, 1, 1, 1)
        w_hat = self.weight / (w_norm + self.eps)
        linear_out = F.conv2d(x, w_hat, bias=None, stride=self.stride, padding=self.padding)

        if self.b != 1.0:
            x_sq_sum = x.pow(2).sum(dim=1, keepdim=True)
            if self._patch_ones is None:
                p_h, p_w = self.padding
                if p_h > 0 or p_w > 0:
                    x_sq_sum = F.pad(x_sq_sum, (p_w, p_w, p_h, p_h))
                s_h, s_w = self.stride
                x_norm_sq = x_sq_sum[:, :, ::s_h, ::s_w]
            else:
                x_norm_sq = F.conv2d(
                    x_sq_sum,
                    self._patch_ones.to(dtype=x.dtype),
                    bias=None,
                    stride=self.stride,
                    padding=self.padding,
                )
            x_norm = (x_norm_sq.clamp_min(0.0) + self.eps).sqrt()
            cos = (linear_out / x_norm).clamp(-1.0, 1.0)
            abs_cos = cos.abs()
            dynamic_scale = (
                abs_cos if self.b == 2.0 else abs_cos.clamp_min(self.eps).pow(self.b - 1.0)
            )
            if self._explanation_mode:
                dynamic_scale = dynamic_scale.detach()
            out = dynamic_scale * linear_out
        else:
            out = linear_out

        if self.max_out > 1:
            batch, _, height, width = out.shape
            out = out.view(batch, self.out_channels, self.max_out, height, width).max(dim=2).values
        return out


class BcosBasicBlock(nn.Module):
    """Bias-free B-cos residual block matching ResNet-18 and ResNet-34 topology."""

    expansion: int = 1

    def __init__(
        self,
        in_channels: int,
        planes: int,
        stride: int = 1,
        b: float = 2.0,
        max_out: int = 1,
        *,
        anti_aliased: bool = True,
    ) -> None:
        """Initialize a two-convolution B-cos basic residual block.

        Args:
            in_channels: Input channel count.
            planes: Output channel count.
            stride: Spatial downsampling stride (``1`` or ``2``).
            b: B-cos alignment exponent.
            max_out: Parallel MaxOut filter count per output channel.
            anti_aliased: When ``True`` and ``stride > 1``, downsample with ``BlurPool2d`` instead
                of strided convolutions.
        """
        super().__init__()
        use_blur = anti_aliased and stride > 1
        conv_stride = 1 if use_blur else stride

        self.conv1 = BcosConv2d(
            in_channels,
            planes,
            kernel_size=3,
            stride=conv_stride,
            padding=1,
            b=b,
            max_out=max_out,
        )
        self.bn1 = BatchNormUncentered2d(planes)
        self.blur1: BlurPool2d | None = BlurPool2d(planes, stride=stride) if use_blur else None
        self.conv2 = BcosConv2d(
            planes,
            planes,
            kernel_size=3,
            stride=1,
            padding=1,
            b=b,
            max_out=max_out,
        )
        self.bn2 = BatchNormUncentered2d(planes)

        self.downsample_blur: BlurPool2d | None = None
        self.downsample_conv: BcosConv2d | None = None
        self.downsample_bn: BatchNormUncentered2d | None = None
        if stride != 1 or in_channels != planes:
            if use_blur:
                self.downsample_blur = BlurPool2d(in_channels, stride=stride)
            self.downsample_conv = BcosConv2d(
                in_channels,
                planes,
                kernel_size=1,
                stride=1 if use_blur else stride,
                padding=0,
                b=b,
                max_out=max_out,
            )
            self.downsample_bn = BatchNormUncentered2d(planes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the B-cos residual block without any ReLU or additive bias.

        Args:
            x: Input feature map.

        Returns:
            Sum of the residual B-cos branch and the identity or projected shortcut.
        """
        identity = x
        out = self.bn1(self.conv1(x))
        if self.blur1 is not None:
            out = self.blur1(out)
        out = self.bn2(self.conv2(out))

        if self.downsample_conv is not None and self.downsample_bn is not None:
            if self.downsample_blur is not None:
                identity = self.downsample_blur(identity)
            identity = self.downsample_bn(self.downsample_conv(identity))

        return out + identity


class BcosBottleneck(nn.Module):
    """Bias-free B-cos bottleneck residual block matching ResNet-50 topology."""

    expansion: int = 4

    def __init__(
        self,
        in_channels: int,
        planes: int,
        stride: int = 1,
        b: float = 2.0,
        max_out: int = 1,
        *,
        anti_aliased: bool = True,
    ) -> None:
        """Initialize a three-convolution B-cos bottleneck residual block.

        Args:
            in_channels: Input channel count.
            planes: Bottleneck intermediate width (output width is ``4 * planes``).
            stride: Spatial downsampling stride (``1`` or ``2``).
            b: B-cos alignment exponent.
            max_out: Parallel MaxOut filter count per output channel.
            anti_aliased: When ``True`` and ``stride > 1``, downsample with ``BlurPool2d`` instead
                of strided convolutions.
        """
        super().__init__()
        out_channels = planes * self.expansion
        use_blur = anti_aliased and stride > 1
        conv_stride = 1 if use_blur else stride

        self.conv1 = BcosConv2d(
            in_channels,
            planes,
            kernel_size=1,
            stride=1,
            padding=0,
            b=b,
            max_out=max_out,
        )
        self.bn1 = BatchNormUncentered2d(planes)
        self.conv2 = BcosConv2d(
            planes,
            planes,
            kernel_size=3,
            stride=conv_stride,
            padding=1,
            b=b,
            max_out=max_out,
        )
        self.bn2 = BatchNormUncentered2d(planes)
        self.blur2: BlurPool2d | None = BlurPool2d(planes, stride=stride) if use_blur else None
        self.conv3 = BcosConv2d(
            planes,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            b=b,
            max_out=max_out,
        )
        self.bn3 = BatchNormUncentered2d(out_channels)

        self.downsample_blur: BlurPool2d | None = None
        self.downsample_conv: BcosConv2d | None = None
        self.downsample_bn: BatchNormUncentered2d | None = None
        if stride != 1 or in_channels != out_channels:
            if use_blur:
                self.downsample_blur = BlurPool2d(in_channels, stride=stride)
            self.downsample_conv = BcosConv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=1 if use_blur else stride,
                padding=0,
                b=b,
                max_out=max_out,
            )
            self.downsample_bn = BatchNormUncentered2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the B-cos bottleneck block without any ReLU or additive bias.

        Args:
            x: Input feature map.

        Returns:
            Sum of the residual B-cos branch and the identity or projected shortcut.
        """
        identity = x
        out = self.bn1(self.conv1(x))
        out = self.bn2(self.conv2(out))
        if self.blur2 is not None:
            out = self.blur2(out)
        out = self.bn3(self.conv3(out))

        if self.downsample_conv is not None and self.downsample_bn is not None:
            if self.downsample_blur is not None:
                identity = self.downsample_blur(identity)
            identity = self.downsample_bn(self.downsample_conv(identity))

        return out + identity


_RESNET_SPECS: dict[str, tuple[type[BcosBasicBlock | BcosBottleneck], tuple[int, ...]]] = {
    "resnet18": (BcosBasicBlock, (2, 2, 2, 2)),
    "resnet34": (BcosBasicBlock, (3, 4, 6, 3)),
    "resnet50": (BcosBottleneck, (3, 4, 6, 3)),
}


class BcosResNetEncoder(nn.Module):
    """Multi-scale B-cos ResNet encoder following SMP's six-stage feature convention.

    Accepts either a ``[0, 1]`` image of ``in_channels`` (converted internally via ``AddInverse``)
    or a pre-expanded ``2 * in_channels`` tensor ``[x, 1 - x]`` (used during exact explanation
    attribution so gradients are taken directly with respect to the 6-channel input).
    """

    def __init__(
        self,
        encoder_backbone: str = "resnet34",
        *,
        in_channels: int = 3,
        b: float = 2.0,
        max_out: int = 1,
        anti_aliased: bool = True,
    ) -> None:
        """Initialize the B-cos ResNet encoder stages.

        Args:
            encoder_backbone: One of ``"resnet18"``, ``"resnet34"``, or ``"resnet50"``.
            in_channels: Number of raw input image channels before ``AddInverse``.
            b: B-cos alignment exponent.
            max_out: Parallel MaxOut filter count per output channel.
            anti_aliased: Use ``BlurPool2d`` for every stride-2 downsampling when ``True``, or
                standard strided conv/pool when ``False`` for the aliasing ablation.

        Raises:
            ValueError: If ``encoder_backbone`` is not supported.
        """
        super().__init__()
        if encoder_backbone not in _RESNET_SPECS:
            raise ValueError(
                f"Unsupported B-cos ResNet encoder {encoder_backbone!r}; expected one of "
                f"{tuple(_RESNET_SPECS)}.",
            )
        block_cls, layers = _RESNET_SPECS[encoder_backbone]
        self.encoder_backbone = encoder_backbone
        self.in_channels = in_channels
        self.b = b
        self.max_out = max_out
        self.anti_aliased = anti_aliased

        self.add_inverse = AddInverse()
        self.conv1 = BcosConv2d(
            2 * in_channels,
            64,
            kernel_size=7,
            stride=1 if anti_aliased else 2,
            padding=3,
            b=b,
            max_out=max_out,
        )
        self.bn1 = BatchNormUncentered2d(64)
        self.stem_blur: BlurPool2d | None = BlurPool2d(64, stride=2) if anti_aliased else None
        self.maxpool = nn.MaxPool2d(
            kernel_size=3,
            stride=1 if anti_aliased else 2,
            padding=1,
        )
        self.pool_blur: BlurPool2d | None = BlurPool2d(64, stride=2) if anti_aliased else None

        self._current_channels = 64
        self.layer1 = self._make_stage(block_cls, 64, layers[0], stride=1)
        self.layer2 = self._make_stage(block_cls, 128, layers[1], stride=2)
        self.layer3 = self._make_stage(block_cls, 256, layers[2], stride=2)
        self.layer4 = self._make_stage(block_cls, 512, layers[3], stride=2)

        expansion = block_cls.expansion
        self.out_channels: tuple[int, ...] = (
            in_channels,
            64,
            64 * expansion,
            128 * expansion,
            256 * expansion,
            512 * expansion,
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Extract multi-scale encoder features matching SMP's stage list convention.

        Args:
            x: Raw input shaped ``(batch, in_channels, H, W)`` or complementary input shaped
                ``(batch, 2 * in_channels, H, W)``.

        Returns:
            List ``[input, stage1, stage2, stage3, stage4, stage5]`` at resolutions
            ``1, 1/2, 1/4, 1/8, 1/16, 1/32``.

        Raises:
            ValueError: If ``x.shape[1]`` matches neither ``in_channels`` nor ``2 * in_channels``.
        """
        if x.shape[1] == self.in_channels:
            x6 = self.add_inverse(x)
        elif x.shape[1] == 2 * self.in_channels:
            x6 = x
        else:
            raise ValueError(
                f"Expected {self.in_channels} raw channels or {2 * self.in_channels} "
                f"complementary channels; got {x.shape[1]}.",
            )

        s1 = self.bn1(self.conv1(x6))
        if self.stem_blur is not None:
            s1 = self.stem_blur(s1)

        pooled = self.maxpool(s1)
        if self.pool_blur is not None:
            pooled = self.pool_blur(pooled)

        s2 = self.layer1(pooled)
        s3 = self.layer2(s2)
        s4 = self.layer3(s3)
        s5 = self.layer4(s4)
        return [x, s1, s2, s3, s4, s5]

    def _make_stage(
        self,
        block_cls: type[BcosBasicBlock | BcosBottleneck],
        planes: int,
        num_blocks: int,
        *,
        stride: int,
    ) -> nn.Sequential:
        """Build one ResNet stage of ``num_blocks`` B-cos residual blocks.

        Args:
            block_cls: Residual block class (basic or bottleneck).
            planes: Base width of the stage.
            num_blocks: Number of residual blocks in the stage.
            stride: Spatial stride of the first block.

        Returns:
            Sequential container holding the stage's blocks.
        """
        blocks: list[nn.Module] = [
            block_cls(
                self._current_channels,
                planes,
                stride=stride,
                b=self.b,
                max_out=self.max_out,
                anti_aliased=self.anti_aliased,
            ),
        ]
        self._current_channels = planes * block_cls.expansion
        blocks.extend(
            block_cls(
                self._current_channels,
                planes,
                stride=1,
                b=self.b,
                max_out=self.max_out,
                anti_aliased=self.anti_aliased,
            )
            for _ in range(1, num_blocks)
        )
        return nn.Sequential(*blocks)


class BcosDecoderBlock(nn.Module):
    """Bias-free U-Net decoder block using bilinear upsampling and two B-cos convolutions."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        b: float = 2.0,
        max_out: int = 1,
    ) -> None:
        """Initialize one bias-free B-cos decoder block.

        Args:
            in_channels: Channel count from the coarser decoder stage.
            skip_channels: Channel count from the matching encoder skip (``0`` for the last stage).
            out_channels: Output channel count of this block.
            b: B-cos alignment exponent.
            max_out: Parallel MaxOut filter count per output channel.
        """
        super().__init__()
        self.conv1 = BcosConv2d(
            in_channels + skip_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            b=b,
            max_out=max_out,
        )
        self.bn1 = BatchNormUncentered2d(out_channels)
        self.conv2 = BcosConv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            b=b,
            max_out=max_out,
        )
        self.bn2 = BatchNormUncentered2d(out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        """Bilinearly upsample, fuse the optional skip connection, and apply B-cos convolutions.

        Args:
            x: Coarser decoder feature map.
            skip: Optional higher-resolution encoder feature map.

        Returns:
            Decoded feature map at the skip resolution (or 2x upsampled when ``skip`` is ``None``).
        """
        if skip is not None:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat((x, skip), dim=1)
        else:
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        x = self.bn1(self.conv1(x))
        return self.bn2(self.conv2(x))


class BcosUnetDecoder(nn.Module):
    """Bias-free multi-stage B-cos U-Net decoder matching SMP's feature list interface."""

    def __init__(
        self,
        encoder_channels: Sequence[int],
        decoder_channels: Sequence[int] = _DEFAULT_DECODER_CHANNELS,
        *,
        b: float = 2.0,
        max_out: int = 1,
    ) -> None:
        """Initialize the five-stage B-cos U-Net decoder.

        Args:
            encoder_channels: Encoder ``out_channels`` tuple, with index 0 as the unused input.
            decoder_channels: Output widths of each decoder stage from deepest to finest.
            b: B-cos alignment exponent.
            max_out: Parallel MaxOut filter count per output channel.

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
        """Decode encoder features from bottleneck back to full input resolution.

        Args:
            features: Encoder output list ``[input, s1, s2, s3, s4, s5]``.

        Returns:
            Decoded full-resolution feature map shaped ``(batch, decoder_channels[-1], H, W)``.
        """
        skips = list(features[1:])[::-1]
        x = skips[0]
        for block, skip in zip(self.blocks, [*skips[1:], None], strict=True):
            x = block(x, skip)
        return x


class BcosUnet(nn.Module):
    """End-to-end bias-free, anti-aliased B-cos U-Net with exact dynamic-linear explanations.

    Exposes ``encoder``, ``decoder`` and ``segmentation_head`` matching SMP U-Net conventions so
    ``MetadataFusionModel`` (including exact-linearity ``bcos_film``) and ``SegmentationModule``
    freezing hooks work seamlessly.
    """

    def __init__(
        self,
        encoder_backbone: str = "resnet34",
        *,
        in_channels: int = 3,
        n_classes: int = 2,
        b: float = 2.0,
        max_out: int = 1,
        anti_aliased: bool = True,
        decoder_channels: Sequence[int] = _DEFAULT_DECODER_CHANNELS,
    ) -> None:
        """Initialize the B-cos U-Net encoder, decoder, and bias-free segmentation head.

        Args:
            encoder_backbone: ResNet backbone (``"resnet18"``, ``"resnet34"``, or ``"resnet50"``).
            in_channels: Number of raw input image channels.
            n_classes: Number of segmentation classes.
            b: B-cos alignment exponent.
            max_out: Parallel MaxOut filter count per output channel.
            anti_aliased: Whether to use ``BlurPool2d`` downsampling in the encoder.
            decoder_channels: Output widths of the five U-Net decoder stages.
        """
        super().__init__()
        self.encoder_backbone = encoder_backbone
        self.in_channels = in_channels
        self.n_classes = n_classes
        self.b = b
        self.max_out = max_out
        self.anti_aliased = anti_aliased

        self.encoder = BcosResNetEncoder(
            encoder_backbone=encoder_backbone,
            in_channels=in_channels,
            b=b,
            max_out=max_out,
            anti_aliased=anti_aliased,
        )
        self.decoder = BcosUnetDecoder(
            self.encoder.out_channels,
            decoder_channels=decoder_channels,
            b=b,
            max_out=max_out,
        )
        self.segmentation_head = BcosConv2d(
            decoder_channels[-1],
            n_classes,
            kernel_size=1,
            padding=0,
            b=b,
            max_out=1,
        )

    def explanation_mode(self, *, enabled: bool = True) -> AbstractContextManager[None]:
        """Enter or exit exact dynamic-linearity explanation mode on this model.

        Args:
            enabled: Whether to detach all B-cos dynamic scales and uncentered norm denominators.

        Returns:
            Context manager restoring every submodule's previous explanation state on exit.
        """
        return explanation_mode(self, enabled=enabled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict per-pixel segmentation logits.

        Args:
            x: Raw input shaped ``(batch, in_channels, H, W)`` or complementary input shaped
                ``(batch, 2 * in_channels, H, W)``.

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
        """Compute exact positive pixelwise B-cos contribution map for ``target_class``.

        Args:
            x: Input image tensor shaped ``(batch, in_channels, H, W)`` in ``[0, 1]``.
            metadata: Unused on an unwrapped ``BcosUnet``; pass a wrapped ``MetadataFusionModel``
                to :func:`explain_bcos_model` when conditioning on metadata.
            target_class: Class index to explain.
            mask: Optional spatial weighting mask shaped ``(batch, H, W)`` or ``(batch, 1, H, W)``.
                When ``None``, sums over the predicted foreground region (falling back to all
                pixels for samples with no predicted foreground).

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

        Args:
            x: Input image tensor shaped ``(batch, in_channels, H, W)`` in ``[0, 1]``.
            metadata: Optional metadata tensor (must be ``None`` on an unwrapped ``BcosUnet``).
            target_class: Class index to explain.
            mask: Optional spatial weighting mask shaped ``(batch, H, W)`` or ``(batch, 1, H, W)``.

        Returns:
            Tuple ``(signed_contrib, positive_contrib, dynamic_weights_6ch, linearity_abs_error)``.
        """
        return explain_bcos_model(
            self,
            x,
            metadata=metadata,
            target_class=target_class,
            mask=mask,
        )


class BcosUnetRaw(BcosUnet):
    """Non-anti-aliased B-cos U-Net ablation (strided conv/pool without ``BlurPool2d``)."""

    def __init__(
        self,
        encoder_backbone: str = "resnet34",
        *,
        in_channels: int = 3,
        n_classes: int = 2,
        b: float = 2.0,
        max_out: int = 1,
        decoder_channels: Sequence[int] = _DEFAULT_DECODER_CHANNELS,
    ) -> None:
        """Initialize a B-cos U-Net with ``anti_aliased=False``.

        Args:
            encoder_backbone: ResNet backbone (``"resnet18"``, ``"resnet34"``, or ``"resnet50"``).
            in_channels: Number of raw input image channels.
            n_classes: Number of segmentation classes.
            b: B-cos alignment exponent.
            max_out: Parallel MaxOut filter count per output channel.
            decoder_channels: Output widths of the five U-Net decoder stages.
        """
        super().__init__(
            encoder_backbone=encoder_backbone,
            in_channels=in_channels,
            n_classes=n_classes,
            b=b,
            max_out=max_out,
            anti_aliased=False,
            decoder_channels=decoder_channels,
        )


@contextmanager
def explanation_mode(model: nn.Module, *, enabled: bool = True) -> Iterator[None]:
    """Context manager toggling explanation mode across every detachable submodule of ``model``.

    Works on standalone ``BcosUnet``, ``BcosUnetRaw``, ``AloeBcosSeg`` instances and
    ``MetadataFusionModel`` wrappers around them. Any submodule exposing both
    ``is_explanation_mode`` and ``set_explanation_mode(enabled=...)`` is toggled and restored on
    exit.

    Args:
        model: Root PyTorch module containing B-cos or ALOE detachable layers.
        enabled: Whether explanation mode should be active inside the context.

    Yields:
        ``None`` while explanation mode is set to ``enabled``.
    """
    bcos_layers: list[Any] = [
        module
        for module in model.modules()
        if hasattr(module, "set_explanation_mode") and hasattr(module, "is_explanation_mode")
    ]
    previous = [bool(layer.is_explanation_mode) for layer in bcos_layers]
    try:
        for layer in bcos_layers:
            layer.set_explanation_mode(enabled=enabled)
        yield
    finally:
        for layer, was_enabled in zip(bcos_layers, previous, strict=True):
            layer.set_explanation_mode(enabled=was_enabled)


def _prepare_bcos_6ch_input(
    model: nn.Module,
    x: torch.Tensor,
    metadata: torch.Tensor | None,
    *,
    expand_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    model_label: str = "B-cos model",
) -> tuple[torch.Tensor, bool]:
    """Validate and prepare a gradient-tracking ``2 * in_channels`` B-cos input tensor.

    Args:
        model: B-cos model or ``MetadataFusionModel`` wrapper.
        x: Raw ``in_channels`` image tensor or pre-expanded ``2 * in_channels`` tensor.
        metadata: Optional conditioning vector passed by the caller.
        expand_fn: Optional callable converting raw ``in_channels`` tensors into ``2C`` format;
            defaults to :class:`AddInverse`.
        model_label: Human-readable model label used in error messages.

    Returns:
        Tuple ``(x_6ch, is_fused)`` where ``x_6ch`` is detached and has ``requires_grad=True``,
        and ``is_fused`` reports whether ``model`` is a ``MetadataFusionModel`` wrapper.

    Raises:
        ValueError: If ``x.shape[1]`` matches neither ``in_channels`` nor ``2 * in_channels``, or
            if ``metadata`` is supplied to an unwrapped model.
    """
    base_model = getattr(model, "base_model", model)
    expected_raw = getattr(base_model, "in_channels", 3)
    if x.shape[1] == expected_raw:
        expander = AddInverse() if expand_fn is None else expand_fn
        x_6ch = expander(x.detach()).requires_grad_()
    elif x.shape[1] == 2 * expected_raw:
        x_6ch = x.detach().clone().requires_grad_()
    else:
        raise ValueError(
            f"Expected {expected_raw} raw channels or {2 * expected_raw} complementary channels; "
            f"got {x.shape[1]}.",
        )

    is_fused = hasattr(model, "fusion_modules")
    if metadata is not None and not is_fused:
        raise ValueError(
            f"metadata was provided to an unwrapped {model_label}; pass the MetadataFusionModel "
            f"wrapper instead.",
        )
    return x_6ch, is_fused


def _resolve_bcos_region_and_score(
    logits: torch.Tensor,
    target_class: int,
    mask: torch.Tensor | None,
) -> torch.Tensor:
    """Compute the scalar target class-margin sum over the selected or predicted foreground region.

    Args:
        logits: Predicted logit map shaped ``(batch, n_classes, H, W)``.
        target_class: Class index being explained.
        mask: Optional spatial weighting mask shaped ``(batch, H, W)`` or ``(batch, 1, H, W)``.

    Returns:
        Zero-dimensional scalar tensor representing ``(pixel_score * region).sum()``.

    Raises:
        ValueError: If ``target_class`` is outside ``[0, n_classes - 1]``.
    """
    n_classes = logits.shape[1]
    if not 0 <= target_class < n_classes:
        raise ValueError(
            f"target_class={target_class} is out of range for {n_classes} output classes.",
        )

    if n_classes > 1:
        other_classes = [idx for idx in range(n_classes) if idx != target_class]
        pixel_score = logits[:, target_class] - logits[:, other_classes].mean(dim=1)
    else:
        pixel_score = logits[:, 0]

    if mask is not None:
        region = mask.squeeze(1) if mask.ndim == 4 else mask
        region = region.to(device=logits.device, dtype=logits.dtype).detach()
    else:
        pred_fg = (
            logits.detach().argmax(dim=1) == target_class
            if n_classes > 1
            else logits.detach()[:, 0] > 0
        )
        region = pred_fg.to(dtype=logits.dtype)
        empty = region.flatten(1).sum(dim=1) == 0
        if empty.any():
            region[empty] = 1.0
        region = region.detach()

    return (pixel_score * region).sum()


def explain_bcos_model(
    model: nn.Module,
    x: torch.Tensor,
    metadata: torch.Tensor | None = None,
    target_class: int = 1,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Compute B-cos explanations for a ``BcosUnet``, ``AloeBcosSeg``, or fused wrapper.

    Args:
        model: ``BcosUnet``, ``BcosUnetRaw``, ``AloeBcosSeg``, or ``MetadataFusionModel`` wrapping
            one.
        x: Input image tensor shaped ``(batch, C, H, W)`` in ``[0, 1]`` (or already ``2 * C``).
        metadata: Optional metadata tensor shaped ``(batch, metadata_dim)`` for fused models.
        target_class: Class index whose margin/logit is explained.
        mask: Optional spatial mask shaped ``(batch, H, W)`` or ``(batch, 1, H, W)``. When
            ``None``, uses the predicted foreground region per sample (or all pixels when no
            foreground pixel is predicted).

    Returns:
        Tuple ``(signed_contrib, positive_contrib, dynamic_weights_6ch, linearity_abs_error)``
        where ``signed_contrib`` and ``positive_contrib`` have shape ``(batch, 1, H, W)``,
        ``dynamic_weights_6ch`` has shape ``(batch, 2 * C, H, W)``, and ``linearity_abs_error`` is
        ``|signed_contrib.sum() - score|``.

    Raises:
        ValueError: If ``metadata`` is passed to an unwrapped model, or ``target_class`` is out of
            range for the model's output classes.
    """
    x_6ch, is_fused = _prepare_bcos_6ch_input(model, x, metadata, model_label="B-cos model")

    with torch.enable_grad(), explanation_mode(model, enabled=True):
        if is_fused:
            detached_meta = None if metadata is None else metadata.detach()
            logits = model(x_6ch, detached_meta)
        else:
            logits = model(x_6ch)

        score = _resolve_bcos_region_and_score(logits, target_class, mask)
        (dynamic_weights_6ch,) = torch.autograd.grad(
            score,
            x_6ch,
            retain_graph=False,
            create_graph=False,
        )

    signed_contrib = (dynamic_weights_6ch * x_6ch.detach()).sum(dim=1, keepdim=True)
    positive_contrib = F.relu(signed_contrib)
    linearity_abs_error = float((signed_contrib.sum() - score.detach()).abs().item())
    return signed_contrib, positive_contrib, dynamic_weights_6ch, linearity_abs_error


def _unwrap_state_dict(source_state: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """Extract normalized tensor parameters from a checkpoint or ResNet ``state_dict``.

    Args:
        source_state: Mapping containing raw parameter tensors or a nested ``state_dict`` /
            ``model`` mapping.

    Returns:
        Flat mapping from unprefixed ResNet parameter keys to tensors.
    """
    raw_state: Mapping[str, Any] = source_state
    for wrapper_key in ("state_dict", "model"):
        nested = raw_state.get(wrapper_key)
        if isinstance(nested, Mapping):
            raw_state = nested
            break

    normalized: dict[str, torch.Tensor] = {}
    for key, value in raw_state.items():
        if not isinstance(value, torch.Tensor):
            continue
        clean_key = key
        for prefix in ("module.", "encoder."):
            clean_key = clean_key.removeprefix(prefix)
        normalized[clean_key] = value
    return normalized


def _collect_bcos_conv_map(encoder: BcosResNetEncoder) -> dict[str, BcosConv2d]:
    """Build a mapping from torchvision ResNet conv weight names to ``BcosConv2d`` modules.

    Args:
        encoder: Target ``BcosResNetEncoder`` instance.

    Returns:
        Mapping from ``"<prefix>.weight"`` strings to target ``BcosConv2d`` layers.
    """
    conv_map: dict[str, BcosConv2d] = {"conv1.weight": encoder.conv1}
    for stage_idx in range(1, 5):
        stage = getattr(encoder, f"layer{stage_idx}")
        for block_idx, block in enumerate(stage):
            prefix = f"layer{stage_idx}.{block_idx}"
            conv_map[f"{prefix}.conv1.weight"] = block.conv1
            conv_map[f"{prefix}.conv2.weight"] = block.conv2
            if hasattr(block, "conv3"):
                conv_map[f"{prefix}.conv3.weight"] = block.conv3
            if block.downsample_conv is not None:
                conv_map[f"{prefix}.downsample.0.weight"] = block.downsample_conv
    return conv_map


def _adapt_resnet_conv_weight(
    src_key: str,
    src_weight: torch.Tensor,
    target_conv: BcosConv2d,
    encoder: BcosResNetEncoder,
) -> torch.Tensor | None:
    """B-cosify a source ResNet conv kernel to match ``target_conv.weight`` shape.

    Args:
        src_key: Normalized ResNet parameter key ending in ``".weight"``.
        src_weight: Source 4D convolution kernel tensor.
        target_conv: Destination ``BcosConv2d`` module.
        encoder: Parent ``BcosResNetEncoder`` providing raw input channel count.

    Returns:
        Converted weight tensor ready to copy, or ``None`` if shapes are incompatible.
    """
    weight = src_weight
    if (
        src_key == "conv1.weight"
        and weight.shape[1] == encoder.in_channels
        and target_conv.weight.shape[1] == 2 * encoder.in_channels
    ):
        weight = torch.cat((weight, -weight), dim=1) / math.sqrt(2.0)

    if (
        target_conv.max_out > 1
        and weight.shape[0] * target_conv.max_out == target_conv.weight.shape[0]
    ):
        weight = weight.repeat_interleave(target_conv.max_out, dim=0)

    if weight.shape != target_conv.weight.shape:
        logging.getLogger(__name__).warning(
            f"Skipping B-cosification of {src_key}: source shape {tuple(weight.shape)} "
            f"does not match target shape {tuple(target_conv.weight.shape)}.",
        )
        return None
    return weight.to(dtype=target_conv.weight.dtype)


def transfer_resnet_weights_to_bcos_encoder(
    encoder: BcosResNetEncoder,
    source_state: Mapping[str, Any],
) -> int:
    """B-cosify standard ResNet convolutional weights into a ``BcosResNetEncoder``.

    Following Arya et al. (NeurIPS 2024), transfers every matching convolutional kernel from a
    standard torchvision or MicroscopyNet ResNet state dict into its corresponding ``BcosConv2d``
    layer. For the 6-channel complementary stem, duplicates the 3-channel kernel as
    ``[w, -w] / sqrt(2)`` so the initial directional response matches centered 3-channel inputs.

    Args:
        encoder: Target ``BcosResNetEncoder`` to populate in place.
        source_state: Standard ResNet state dict (or dict with ``state_dict``/``model`` key).

    Returns:
        Number of ``BcosConv2d`` layers whose weights were transferred.

    Raises:
        RuntimeError: If zero convolutional layers in ``source_state`` matched ``encoder``.
    """
    normalized = _unwrap_state_dict(source_state)
    conv_map = _collect_bcos_conv_map(encoder)

    transferred = 0
    with torch.no_grad():
        for src_key, target_conv in conv_map.items():
            src_weight = normalized.get(src_key)
            if src_weight is None or src_weight.ndim != 4:
                continue
            adapted = _adapt_resnet_conv_weight(src_key, src_weight, target_conv, encoder)
            if adapted is None:
                continue
            target_conv.weight.copy_(adapted)
            transferred += 1

    if transferred == 0:
        raise RuntimeError(
            f"No ResNet convolutional weights matched target {encoder.encoder_backbone} "
            f"B-cos encoder; check source state_dict keys.",
        )

    logging.getLogger(__name__).info(
        f"B-cosified {transferred} ResNet conv layer(s) into {encoder.encoder_backbone} encoder.",
    )
    return transferred


def build_bcos_unet(
    encoder_backbone: str = "resnet34",
    *,
    pretrained_weights: str | None = None,
    in_channels: int = 3,
    n_classes: int = 2,
    b: float = 2.0,
    max_out: int = 1,
    anti_aliased: bool = True,
    activation: str | None = None,
) -> BcosUnet:
    """Build a ``BcosUnet`` or ``BcosUnetRaw`` and optionally B-cosify ImageNet weights.

    Args:
        encoder_backbone: ResNet backbone name (``"resnet18"``, ``"resnet34"``, ``"resnet50"``).
        pretrained_weights: Optional ``"imagenet"`` selector to load torchvision ResNet weights
            and transfer them via B-cosification. MicroscopyNet downloads and checkpoint files are
            handled by :func:`src.utils.train.load_model`.
        in_channels: Number of raw input image channels.
        n_classes: Number of segmentation classes.
        b: B-cos alignment exponent.
        max_out: Parallel MaxOut filter count per output channel.
        anti_aliased: Construct ``BcosUnet`` when ``True`` and ``BcosUnetRaw`` when ``False``.
        activation: Must be ``None`` because B-cos models emit linear logits directly.

    Returns:
        Instantiated ``BcosUnet`` (or ``BcosUnetRaw``).

    Raises:
        ValueError: If ``activation`` is not ``None`` or ``encoder_backbone`` is unsupported.
    """
    if activation is not None:
        raise ValueError(
            f"B-cos U-Net emits linear logits and does not support activation={activation!r}.",
        )

    model_cls: type[BcosUnet] = BcosUnet if anti_aliased else BcosUnetRaw
    model = model_cls(
        encoder_backbone=encoder_backbone,
        in_channels=in_channels,
        n_classes=n_classes,
        b=b,
        max_out=max_out,
    )

    if pretrained_weights == "imagenet":
        state_dict = _load_torchvision_resnet_state_dict(encoder_backbone)
        transfer_resnet_weights_to_bcos_encoder(model.encoder, state_dict)

    return model


def _load_torchvision_resnet_state_dict(encoder_backbone: str) -> dict[str, torch.Tensor]:
    """Load ImageNet-pretrained torchvision ResNet weights for B-cosification.

    Args:
        encoder_backbone: One of ``"resnet18"``, ``"resnet34"``, or ``"resnet50"``.

    Returns:
        State dictionary of the ImageNet-pretrained torchvision ResNet.

    Raises:
        ValueError: If ``encoder_backbone`` has no torchvision loader registered here.
    """
    loaders = {
        "resnet18": lambda: tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT),
        "resnet34": lambda: tv_models.resnet34(weights=tv_models.ResNet34_Weights.DEFAULT),
        "resnet50": lambda: tv_models.resnet50(weights=tv_models.ResNet50_Weights.DEFAULT),
    }
    if encoder_backbone not in loaders:
        raise ValueError(
            f"No torchvision ImageNet weights registered for {encoder_backbone!r}; "
            f"expected one of {tuple(loaders)}.",
        )
    return loaders[encoder_backbone]().state_dict()


def _to_pair(value: int | tuple[int, int]) -> tuple[int, int]:
    """Convert an integer or 2-tuple spatial parameter into a ``(height, width)`` tuple.

    Args:
        value: Single integer applied to both spatial axes, or an explicit 2-tuple.

    Returns:
        Two-element tuple ``(height, width)``.
    """
    if isinstance(value, tuple):
        return value
    return (value, value)
