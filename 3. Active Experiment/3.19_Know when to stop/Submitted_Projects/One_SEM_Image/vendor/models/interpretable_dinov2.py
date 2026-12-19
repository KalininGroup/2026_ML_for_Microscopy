"""DINOv2 and 2D ALiBi-debiased ViT segmentation models with native interpretability."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import timm
import torch
from segmentation_models_pytorch.base.modules import Activation
from torch import nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "DEFAULT_DECODER_CHANNELS",
    "DEFAULT_PYRAMID_CHANNELS",
    "DINOV2_ARCHITECTURES",
    "Dinov2AlibiSeg",
    "Dinov2FeatureEncoder",
    "Dinov2FpnDecoder",
    "Dinov2Seg",
    "build_dinov2_model",
]

DINOV2_ARCHITECTURES = ("Dinov2Seg", "Dinov2AlibiSeg")
DEFAULT_PYRAMID_CHANNELS = (96, 192, 256, 384)
DEFAULT_DECODER_CHANNELS = 128


class Dinov2FeatureEncoder(nn.Module):
    """Wrap a timm DINOv2 ViT backbone as an SMP-compatible multi-scale encoder.

    Inputs of arbitrary resolution (such as 256x256) are bilinearly resized to the nearest
    positive multiple of the ViT patch size (252x252 for patch size 14), processed through the
    transformer blocks, and projected from four evenly spaced depths into a 4-stage spatial
    pyramid at resolutions ``(H/4, H/8, H/16, H/16)``. The returned feature list prepends the
    unmodified input image at index 0 so ``out_channels`` matches the SMP encoder contract
    ``(in_channels, C1, C2, C3, C4)`` required by ``MetadataFusionModel``.

    When ``use_alibi=True``, absolute spatial positional embeddings on patch tokens are removed
    (keeping CLS and any register tokens intact) and a 2D Euclidean relative-distance ALiBi
    attention bias ``-m_h * ||p_i - p_j||_2`` (with zero bias for prefix tokens) is injected into
    every transformer block.
    """

    def __init__(
        self,
        encoder_backbone: str,
        *,
        pretrained: bool = False,
        in_channels: int = 3,
        use_alibi: bool = False,
        pyramid_channels: tuple[int, int, int, int] = DEFAULT_PYRAMID_CHANNELS,
    ) -> None:
        """Build the ViT backbone, optional 2D ALiBi slopes, and 4-stage pyramid adapters.

        Args:
            encoder_backbone: Timm DINOv2 model name, optionally prefixed with ``tu-``.
            pretrained: Whether to load pretrained weights via ``timm``.
            in_channels: Number of input image channels.
            use_alibi: Whether to replace absolute patch positional embeddings with 2D ALiBi.
            pyramid_channels: Output channel widths ``(C1, C2, C3, C4)`` of the four pyramid
                stages from shallow to deep.

        Raises:
            ValueError: If the requested timm model is not a compatible VisionTransformer or if
                ``pyramid_channels`` does not have length 4.
        """
        super().__init__()
        if len(pyramid_channels) != 4:
            raise ValueError(
                f"pyramid_channels must specify 4 stages, got {len(pyramid_channels)}.",
            )

        self.backbone_name = encoder_backbone.removeprefix("tu-")
        self.use_alibi = use_alibi
        self.in_channels = in_channels
        self.out_channels: tuple[int, ...] = (in_channels, *pyramid_channels)

        vit: Any = timm.create_model(
            self.backbone_name,
            pretrained=pretrained,
            dynamic_img_size=True,
            num_classes=0,
            in_chans=in_channels,
        )
        required_attrs = ("patch_embed", "blocks", "norm", "embed_dim")
        missing = [attr for attr in required_attrs if not hasattr(vit, attr)]
        if missing:
            raise ValueError(
                f"Backbone {encoder_backbone!r} is not a compatible VisionTransformer; "
                f"missing attributes: {', '.join(missing)}.",
            )
        self.vit: Any = vit

        raw_patch = vit.patch_embed.patch_size
        self.patch_size: tuple[int, int] = (
            (int(raw_patch), int(raw_patch))
            if isinstance(raw_patch, int)
            else (int(raw_patch[0]), int(raw_patch[1]))
        )
        self.embed_dim = int(vit.embed_dim)
        self.num_prefix_tokens = int(getattr(vit, "num_prefix_tokens", 1))
        self.num_reg_tokens = int(getattr(vit, "num_reg_tokens", 0))
        self.num_heads = int(vit.blocks[0].attn.num_heads)
        self.extract_indices = _extract_block_indices(len(vit.blocks))

        if self.use_alibi:
            self._disable_spatial_pos_embed()
            self.register_buffer(
                "alibi_slopes",
                _alibi_slopes(self.num_heads),
                persistent=False,
            )
        else:
            self.alibi_slopes: torch.Tensor | None = None

        self.stage_adapters = nn.ModuleList(
            [_PyramidStageAdapter(self.embed_dim, channels) for channels in pyramid_channels],
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Extract the input image followed by the four multi-scale pyramid feature maps.

        Args:
            x: Input image tensor shaped ``(batch, in_channels, height, width)``.

        Returns:
            List ``[x, stage1, stage2, stage3, stage4]`` at resolutions
            ``(H, H/4, H/8, H/16, H/16)``.
        """
        features, _ = self.forward_with_diagnostics(x, capture_attention=False)
        return features

    def forward_with_diagnostics(
        self,
        x: torch.Tensor,
        *,
        capture_attention: bool = True,
    ) -> tuple[list[torch.Tensor], dict[str, torch.Tensor]]:
        """Run the encoder and optionally capture final-block tokens and attention weights.

        Args:
            x: Input image tensor shaped ``(batch, in_channels, height, width)``.
            capture_attention: Whether to compute explicit multi-head attention weights in the
                final transformer block. When ``False``, all blocks run through timm's native
                fused SDPA path.

        Returns:
            A pair ``(features, diagnostics)`` where ``features`` is the 5-element SMP-style
            feature list and ``diagnostics`` holds ``patch_tokens`` shaped
            ``(batch, embed_dim, grid_h, grid_w)`` plus ``last_attn`` shaped
            ``(batch, num_heads, num_tokens, num_tokens)`` when ``capture_attention`` is ``True``.
        """
        orig_h, orig_w = x.shape[-2], x.shape[-1]
        resized = _resize_to_patch_grid(x, self.patch_size)
        grid_h = resized.shape[-2] // self.patch_size[0]
        grid_w = resized.shape[-1] // self.patch_size[1]

        tokens = self._embed_tokens(resized)
        attn_bias: torch.Tensor | None = None
        if self.use_alibi:
            assert self.alibi_slopes is not None
            attn_bias = _build_alibi_bias(
                grid_h,
                grid_w,
                self.num_prefix_tokens,
                self.alibi_slopes,
                tokens.dtype,
            )

        selected_set = set(self.extract_indices)
        captured_stages: dict[int, torch.Tensor] = {}
        last_block_idx = len(self.vit.blocks) - 1
        last_attn: torch.Tensor | None = None

        for idx, block in enumerate(self.vit.blocks):
            if capture_attention and idx == last_block_idx:
                tokens, last_attn = _run_block_with_attention(block, tokens, attn_bias)
            else:
                tokens = block(tokens, attn_mask=attn_bias)
            if idx == last_block_idx:
                tokens = self.vit.norm(tokens)
            if idx in selected_set:
                captured_stages[idx] = _tokens_to_spatial(
                    tokens,
                    self.num_prefix_tokens,
                    grid_h,
                    grid_w,
                )

        stage_sizes = (
            (max(1, orig_h // 4), max(1, orig_w // 4)),
            (max(1, orig_h // 8), max(1, orig_w // 8)),
            (max(1, orig_h // 16), max(1, orig_w // 16)),
            (max(1, orig_h // 16), max(1, orig_w // 16)),
        )
        features: list[torch.Tensor] = [x]
        for block_idx, adapter, target_size in zip(
            self.extract_indices,
            self.stage_adapters,
            stage_sizes,
            strict=True,
        ):
            features.append(adapter(captured_stages[block_idx], target_size))

        diagnostics: dict[str, torch.Tensor] = {
            "patch_tokens": captured_stages[last_block_idx],
        }
        if last_attn is not None:
            diagnostics["last_attn"] = last_attn
        return features, diagnostics

    def _disable_spatial_pos_embed(self) -> None:
        """Remove learned absolute spatial positional embeddings while preserving CLS/registers."""
        pos_embed = getattr(self.vit, "pos_embed", None)
        if pos_embed is None:
            return
        if not getattr(self.vit, "no_embed_class", False) and self.vit.cls_token is not None:
            # Non-register DINOv2 stores a CLS positional slot at index 0; fold it into cls_token
            # before dropping pos_embed so the pretrained CLS representation stays intact.
            with torch.no_grad():
                self.vit.cls_token.data.add_(pos_embed.data[:, :1, :])
        self.vit.pos_embed = None

    def _embed_tokens(self, resized: torch.Tensor) -> torch.Tensor:
        """Patchify an aligned image tensor and prepend CLS/register tokens and optional PE.

        Args:
            resized: Image tensor whose height and width are multiples of ``self.patch_size``.

        Returns:
            Token sequence shaped ``(batch, num_prefix_tokens + grid_h * grid_w, embed_dim)``.
        """
        patch_tokens = self.vit.patch_embed(resized)
        tokens: torch.Tensor = self.vit._pos_embed(patch_tokens)  # noqa: SLF001
        if self.vit.pos_embed is None:
            tokens = self.vit.pos_drop(tokens)
        return self.vit.norm_pre(tokens)


class Dinov2FpnDecoder(nn.Module):
    """Lightweight multi-scale FPN decoder that upsamples back to the exact input resolution."""

    def __init__(
        self,
        encoder_channels: Sequence[int],
        decoder_channels: int = DEFAULT_DECODER_CHANNELS,
    ) -> None:
        """Initialize lateral projections, top-down smoothers, and progressive upsampling blocks.

        Args:
            encoder_channels: Channel sequence ``(in_channels, C1, C2, C3, C4)`` from the encoder.
            decoder_channels: Shared FPN pyramid width.

        Raises:
            ValueError: If ``encoder_channels`` does not describe four pyramid stages after the
                input image or if ``decoder_channels`` is smaller than 2.
        """
        super().__init__()
        if len(encoder_channels) != 5:
            raise ValueError(
                "Dinov2FpnDecoder expects 5 encoder channel entries (input + 4 stages), "
                f"got {len(encoder_channels)}.",
            )
        if decoder_channels < 2:
            raise ValueError(f"decoder_channels must be at least 2, got {decoder_channels}.")

        stage_channels = encoder_channels[1:]
        self.out_channels = decoder_channels // 2
        self.laterals = nn.ModuleList(
            [nn.Conv2d(ch, decoder_channels, kernel_size=1, bias=False) for ch in stage_channels],
        )
        self.smoothers = nn.ModuleList(
            [_conv_gn_gelu(decoder_channels, decoder_channels) for _ in stage_channels],
        )
        self.fuse = _conv_gn_gelu(decoder_channels * 4, decoder_channels)
        self.up_half = _conv_gn_gelu(decoder_channels, self.out_channels)
        self.up_full = _conv_gn_gelu(self.out_channels, self.out_channels)

    def forward(self, features: Sequence[torch.Tensor]) -> torch.Tensor:
        """Decode the four pyramid stages and upsample to ``features[0].shape[-2:]``.

        Args:
            features: Feature list ``[image, stage1, stage2, stage3, stage4]``.

        Returns:
            Decoded feature map shaped ``(batch, out_channels, height, width)``.
        """
        orig_h, orig_w = features[0].shape[-2], features[0].shape[-1]
        stages = features[1:]

        p4 = self.laterals[3](stages[3])
        p3 = self.laterals[2](stages[2]) + F.interpolate(
            p4,
            size=stages[2].shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        p2 = self.laterals[1](stages[1]) + F.interpolate(
            p3,
            size=stages[1].shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        p1 = self.laterals[0](stages[0]) + F.interpolate(
            p2,
            size=stages[0].shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        smoothed = [
            smoother(level)
            for smoother, level in zip(self.smoothers, (p1, p2, p3, p4), strict=True)
        ]
        quarter_size = stages[0].shape[-2:]
        aligned = [
            level
            if level.shape[-2:] == quarter_size
            else F.interpolate(level, size=quarter_size, mode="bilinear", align_corners=False)
            for level in smoothed
        ]

        fused = self.fuse(torch.cat(aligned, dim=1))
        half_size = (max(1, orig_h // 2), max(1, orig_w // 2))
        half = self.up_half(
            F.interpolate(fused, size=half_size, mode="bilinear", align_corners=False),
        )
        return self.up_full(
            F.interpolate(half, size=(orig_h, orig_w), mode="bilinear", align_corners=False),
        )


class Dinov2Seg(nn.Module):
    """DINOv2 ViT segmentation model exposing SMP-compatible components and native XAI methods."""

    def __init__(
        self,
        encoder_name: str = "vit_small_patch14_reg4_dinov2",
        encoder_weights: str | None = None,
        in_channels: int = 3,
        classes: int = 2,
        activation: str | None = None,
        *,
        use_alibi: bool = False,
        pyramid_channels: tuple[int, int, int, int] = DEFAULT_PYRAMID_CHANNELS,
        decoder_channels: int = DEFAULT_DECODER_CHANNELS,
    ) -> None:
        """Initialize the DINOv2 encoder, FPN decoder, and segmentation head.

        Args:
            encoder_name: Timm DINOv2 model name, with or without a ``tu-`` prefix.
            encoder_weights: Optional weights selector: ``"imagenet"`` or ``"dinov2"`` loads timm
                pretrained weights; ``None`` initializes without downloading.
            in_channels: Number of input image channels.
            classes: Number of output segmentation classes.
            activation: Optional SMP activation name applied after the segmentation head.
            use_alibi: Whether to enable 2D ALiBi positional debiasing.
            pyramid_channels: Output channel widths of the four pyramid stages.
            decoder_channels: Internal width of the FPN decoder.

        Raises:
            ValueError: If ``encoder_weights`` is an unsupported non-null selector.
        """
        super().__init__()
        pretrained = _resolve_pretrained_flag(encoder_weights)
        self.n_classes = classes
        self.use_alibi = use_alibi
        self.encoder = Dinov2FeatureEncoder(
            encoder_name,
            pretrained=pretrained,
            in_channels=in_channels,
            use_alibi=use_alibi,
            pyramid_channels=pyramid_channels,
        )
        self.decoder = Dinov2FpnDecoder(
            self.encoder.out_channels,
            decoder_channels=decoder_channels,
        )
        head_conv = nn.Conv2d(self.decoder.out_channels, classes, kernel_size=1)
        self.segmentation_head: nn.Module = (
            nn.Sequential(head_conv, Activation(activation)) if activation else head_conv
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Segment an image batch into per-pixel class logits.

        Args:
            x: Input image tensor shaped ``(batch, in_channels, height, width)``.

        Returns:
            Segmentation logits shaped ``(batch, classes, height, width)``.
        """
        features = self.encoder(x)
        decoded = self.decoder(features)
        return self.segmentation_head(decoded)

    def get_attention_maps(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Extract last-block attention, token-norm, and PCA diagnostic maps.

        Args:
            x: Input image tensor shaped ``(batch, in_channels, height, width)``.

        Returns:
            Dictionary containing:
                - ``cls_attention``: Last-block CLS-to-patch attention shaped
                  ``(batch, num_heads, grid_h, grid_w)``.
                - ``cls_attention_upsampled``: Head-averaged CLS attention bilinearly upsampled
                  to ``(batch, 1, height, width)``.
                - ``patch_norm``: L2 norm of final-block patch tokens shaped
                  ``(batch, 1, grid_h, grid_w)``, useful for diagnosing high-norm artifact tokens.
                - ``pca_map``: Orientation-canonicalized first principal component of final-block
                  patch tokens normalized to ``[0, 1]`` and upsampled to
                  ``(batch, 1, height, width)``.
        """
        with torch.no_grad():
            _, diagnostics = self.encoder.forward_with_diagnostics(x, capture_attention=True)
            patch_tokens = diagnostics["patch_tokens"]
            last_attn = diagnostics["last_attn"]

            batch, _, grid_h, grid_w = patch_tokens.shape
            prefix = self.encoder.num_prefix_tokens
            cls_attention = last_attn[:, :, 0, prefix:].reshape(
                batch,
                self.encoder.num_heads,
                grid_h,
                grid_w,
            )
            mean_cls = cls_attention.mean(dim=1, keepdim=True)
            cls_attention_upsampled = F.interpolate(
                mean_cls,
                size=x.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            patch_norm = patch_tokens.norm(p=2, dim=1, keepdim=True)
            pca_map = _first_pc_map(patch_tokens, mean_cls, target_size=(x.shape[-2], x.shape[-1]))
            return {
                "cls_attention": cls_attention,
                "cls_attention_upsampled": cls_attention_upsampled,
                "patch_norm": patch_norm,
                "pca_map": pca_map,
            }

    def explain_map(
        self,
        x: torch.Tensor,
        metadata: torch.Tensor | None = None,
        target_class: int = 1,
    ) -> torch.Tensor:
        """Compute a class-specific non-negative spatial attribution map for ``target_class``.

        Combines positive gradient-weighted final-block patch-token activations (LayerCAM) with
        positive gradient-weighted last-block self-attention over patch keys, upsampled to the
        input spatial size. Runs without modifying parameter ``.grad`` attributes and works even
        inside ``torch.no_grad()`` or when model weights are frozen.

        Args:
            x: Input image tensor shaped ``(batch, in_channels, height, width)``.
            metadata: Optional metadata tensor accepted for API parity with fusion-wrapped models;
                unused on the unconditioned model.
            target_class: Segmentation class index to explain.

        Returns:
            Non-negative attribution map shaped ``(batch, 1, height, width)`` normalized to
            ``[0, 1]`` per sample.

        Raises:
            ValueError: If ``target_class`` is outside ``[0, classes - 1]``.
        """
        del metadata
        self._validate_target_class(target_class)
        with torch.enable_grad():
            x_in = x.detach().requires_grad_()
            features, diagnostics = self.encoder.forward_with_diagnostics(
                x_in,
                capture_attention=True,
            )
            logits = self.segmentation_head(self.decoder(features))
            return self.attribution_from_logits(
                logits,
                diagnostics,
                target_class,
                (x.shape[-2], x.shape[-1]),
            )

    def attribution_from_logits(
        self,
        logits: torch.Tensor,
        diagnostics: dict[str, torch.Tensor],
        target_class: int,
        output_size: tuple[int, int],
    ) -> torch.Tensor:
        """Compute a detached spatial attribution map from differentiable logits and diagnostics.

        Args:
            logits: Differentiable segmentation logits shaped ``(batch, classes, H, W)``.
            diagnostics: Diagnostic tensors returned by ``encoder.forward_with_diagnostics``.
            target_class: Segmentation class index to explain.
            output_size: Target spatial size ``(height, width)`` of the returned map.

        Returns:
            Non-negative attribution map shaped ``(batch, 1, height, width)``.
        """
        self._validate_target_class(target_class)
        patch_tokens = diagnostics["patch_tokens"]
        last_attn = diagnostics["last_attn"]
        target_score = logits[:, target_class].float().sum()

        grad_tokens, grad_attn = torch.autograd.grad(
            target_score,
            (patch_tokens, last_attn),
            retain_graph=False,
            allow_unused=True,
        )

        batch, _, grid_h, grid_w = patch_tokens.shape
        if grad_tokens is None:
            token_cam = torch.zeros(
                (batch, 1, grid_h, grid_w),
                device=patch_tokens.device,
                dtype=torch.float32,
            )
        else:
            token_cam = F.relu(
                (grad_tokens.float() * patch_tokens.float()).sum(dim=1, keepdim=True),
            )
        token_cam = _normalize_spatial_map(token_cam)

        if grad_attn is not None:
            prefix = self.encoder.num_prefix_tokens
            attn_patch = last_attn[:, :, :, prefix:].float()
            grad_attn_patch = grad_attn[:, :, :, prefix:].float()
            attn_cam = (
                F.relu(grad_attn_patch * attn_patch)
                .mean(dim=(1, 2))
                .reshape(batch, 1, grid_h, grid_w)
            )
            combined = 0.5 * token_cam + 0.5 * _normalize_spatial_map(attn_cam)
        else:
            combined = token_cam

        upsampled = F.interpolate(
            combined,
            size=output_size,
            mode="bilinear",
            align_corners=False,
        )
        return _normalize_spatial_map(upsampled.clamp_min(0.0)).detach()

    def _validate_target_class(self, target_class: int) -> None:
        """Validate that ``target_class`` is a valid output channel index.

        Args:
            target_class: Requested class index.

        Raises:
            ValueError: If ``target_class`` is out of bounds.
        """
        if not (0 <= target_class < self.n_classes):
            raise ValueError(
                f"target_class must be in [0, {self.n_classes - 1}], got {target_class}.",
            )


class Dinov2AlibiSeg(Dinov2Seg):
    """DINOv2 segmentation model with 2D relative-distance ALiBi positional debiasing."""

    def __init__(
        self,
        encoder_name: str = "vit_small_patch14_reg4_dinov2",
        encoder_weights: str | None = None,
        in_channels: int = 3,
        classes: int = 2,
        activation: str | None = None,
        *,
        pyramid_channels: tuple[int, int, int, int] = DEFAULT_PYRAMID_CHANNELS,
        decoder_channels: int = DEFAULT_DECODER_CHANNELS,
    ) -> None:
        """Initialize the ALiBi-debiased DINOv2 segmentation model.

        Args:
            encoder_name: Timm DINOv2 model name, with or without a ``tu-`` prefix.
            encoder_weights: Optional weights selector (``"imagenet"``, ``"dinov2"``, or ``None``).
            in_channels: Number of input image channels.
            classes: Number of output segmentation classes.
            activation: Optional SMP activation name applied after the segmentation head.
            pyramid_channels: Output channel widths of the four pyramid stages.
            decoder_channels: Internal width of the FPN decoder.
        """
        super().__init__(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=activation,
            use_alibi=True,
            pyramid_channels=pyramid_channels,
            decoder_channels=decoder_channels,
        )


def build_dinov2_model(
    model_architecture: str,
    encoder_backbone: str,
    *,
    encoder_weights: str | None = None,
    in_channels: int = 3,
    classes: int = 2,
    activation: str | None = None,
) -> Dinov2Seg:
    """Instantiate a DINOv2 segmentation architecture by name.

    Args:
        model_architecture: Either ``"Dinov2Seg"`` or ``"Dinov2AlibiSeg"``.
        encoder_backbone: Timm DINOv2 backbone name, optionally prefixed with ``tu-``.
        encoder_weights: Optional weights selector (``"imagenet"``, ``"dinov2"``, or ``None``).
        in_channels: Number of input image channels.
        classes: Number of output segmentation classes.
        activation: Optional SMP activation name.

    Returns:
        Instantiated ``Dinov2Seg`` or ``Dinov2AlibiSeg`` module.

    Raises:
        ValueError: If ``model_architecture`` is not a supported DINOv2 segmentation class.
    """
    if model_architecture == "Dinov2Seg":
        return Dinov2Seg(
            encoder_name=encoder_backbone,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=activation,
        )
    if model_architecture == "Dinov2AlibiSeg":
        return Dinov2AlibiSeg(
            encoder_name=encoder_backbone,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=activation,
        )
    raise ValueError(
        f"Unsupported DINOv2 architecture {model_architecture!r}; "
        f"expected one of {DINOV2_ARCHITECTURES}.",
    )


class _PyramidStageAdapter(nn.Module):
    """Project a ViT token grid to one FPN pyramid stage at a requested spatial size."""

    def __init__(self, embed_dim: int, out_channels: int) -> None:
        """Build the 1x1 channel projection and 3x3 spatial refinement block.

        Args:
            embed_dim: Transformer token embedding dimension.
            out_channels: Output channel count for this pyramid stage.
        """
        super().__init__()
        groups = _group_count(out_channels)
        self.proj = nn.Sequential(
            nn.Conv2d(embed_dim, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
        )
        self.refine = _conv_gn_gelu(out_channels, out_channels)

    def forward(self, spatial_tokens: torch.Tensor, target_size: tuple[int, int]) -> torch.Tensor:
        """Project, resample, and smooth one ViT block's spatial feature grid.

        Args:
            spatial_tokens: Tensor shaped ``(batch, embed_dim, grid_h, grid_w)``.
            target_size: Desired output spatial size ``(height, width)``.

        Returns:
            Pyramid feature map shaped ``(batch, out_channels, height, width)``.
        """
        projected = self.proj(spatial_tokens)
        if projected.shape[-2:] != target_size:
            projected = F.interpolate(
                projected,
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )
        return self.refine(projected)


def _resolve_pretrained_flag(encoder_weights: str | None) -> bool:
    """Translate ``encoder_weights`` into timm's boolean ``pretrained`` flag.

    Args:
        encoder_weights: ``None`` for random initialization, or ``"imagenet"`` / ``"dinov2"``
            for pretrained timm weights.

    Returns:
        ``True`` when pretrained weights should be loaded, ``False`` otherwise.

    Raises:
        ValueError: If a non-null selector other than ``imagenet`` or ``dinov2`` is given.
    """
    if encoder_weights is None:
        return False
    normalized = encoder_weights.strip().lower()
    if normalized in {"imagenet", "dinov2"}:
        return True
    raise ValueError(
        f"Unsupported pretrained_weights {encoder_weights!r} for DINOv2 models; "
        "expected 'dinov2', 'imagenet', a checkpoint file, or null.",
    )


def _extract_block_indices(depth: int) -> tuple[int, int, int, int]:
    """Select four evenly spaced 0-based transformer block indices ending at the last block.

    Args:
        depth: Total number of transformer blocks in the ViT backbone.

    Returns:
        Four non-decreasing 0-based block indices (e.g. ``(2, 5, 8, 11)`` for depth 12).

    Raises:
        ValueError: If the backbone has fewer than one transformer block.
    """
    if depth < 1:
        raise ValueError(f"VisionTransformer must have at least 1 block, got {depth}.")
    indices = [max(0, min(depth - 1, round((stage + 1) * depth / 4) - 1)) for stage in range(4)]
    return (indices[0], indices[1], indices[2], indices[3])


def _resize_to_patch_grid(x: torch.Tensor, patch_size: tuple[int, int]) -> torch.Tensor:
    """Resize an image tensor to the nearest positive multiple of the patch size.

    Args:
        x: Input image tensor shaped ``(batch, channels, height, width)``.
        patch_size: Patch dimensions ``(patch_h, patch_w)``.

    Returns:
        Resized image tensor (or ``x`` unchanged when already aligned).
    """
    patch_h, patch_w = patch_size
    height, width = x.shape[-2], x.shape[-1]
    target_h = max(patch_h, round(height / patch_h) * patch_h)
    target_w = max(patch_w, round(width / patch_w) * patch_w)
    if (height, width) == (target_h, target_w):
        return x
    return F.interpolate(x, size=(target_h, target_w), mode="bilinear", align_corners=False)


def _alibi_slopes(num_heads: int) -> torch.Tensor:
    """Compute standard geometric ALiBi head slopes for any positive head count.

    Follows Press et al. (2022): powers of two use ``2**(-8 * k / H)``, and non-powers of two
    (such as 6 heads in ViT-Small or 12 in ViT-Base) append interleaved slopes from the next
    power of two.

    Args:
        num_heads: Number of attention heads per transformer block.

    Returns:
        Float32 tensor of shape ``(num_heads,)`` with strictly positive head slopes.

    Raises:
        ValueError: If ``num_heads`` is not positive.
    """
    if num_heads < 1:
        raise ValueError(f"num_heads must be positive, got {num_heads}.")

    def _power_of_two_slopes(count: int) -> list[float]:
        """Return ``count`` geometric slopes ``2**(-8 * k / count)`` for ``k = 1..count``."""
        ratio = 2.0 ** (-(2.0 ** -(math.log2(count) - 3.0)))
        return [ratio**step for step in range(1, count + 1)]

    closest_pow2 = 2 ** math.floor(math.log2(num_heads))
    if closest_pow2 == num_heads:
        slopes = _power_of_two_slopes(num_heads)
    else:
        base_slopes = _power_of_two_slopes(closest_pow2)
        extra_slopes = _power_of_two_slopes(2 * closest_pow2)[0::2][: num_heads - closest_pow2]
        slopes = base_slopes + extra_slopes
    return torch.tensor(slopes, dtype=torch.float32)


def _build_alibi_bias(
    grid_h: int,
    grid_w: int,
    num_prefix_tokens: int,
    slopes: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build the 2D Euclidean ALiBi additive attention bias ``-m_h * ||p_i - p_j||_2``.

    Prefix tokens (CLS and any register tokens) receive exact zero bias both as queries and as
    keys so global summary tokens can attend freely across the entire patch grid.

    Args:
        grid_h: Patch grid height ``H_p``.
        grid_w: Patch grid width ``W_p``.
        num_prefix_tokens: Number of non-spatial prefix tokens (CLS + registers).
        slopes: Positive per-head ALiBi slopes shaped ``(num_heads,)``.
        dtype: Target tensor dtype matching the transformer activations.

    Returns:
        Additive attention bias shaped ``(1, num_heads, total_tokens, total_tokens)``.
    """
    device = slopes.device
    rows = torch.arange(grid_h, device=device, dtype=torch.float32)
    cols = torch.arange(grid_w, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(rows, cols, indexing="ij")
    coords = torch.stack((grid_y.reshape(-1), grid_x.reshape(-1)), dim=-1)
    distances = torch.cdist(coords, coords, p=2.0)

    num_patches = grid_h * grid_w
    total_tokens = num_prefix_tokens + num_patches
    bias = torch.zeros(
        (1, slopes.numel(), total_tokens, total_tokens),
        device=device,
        dtype=torch.float32,
    )
    bias[0, :, num_prefix_tokens:, num_prefix_tokens:] = (
        -slopes.to(torch.float32)[:, None, None] * distances[None, :, :]
    )
    return bias.to(dtype=dtype)


def _run_block_with_attention(
    block: Any,
    tokens: torch.Tensor,
    attn_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one timm ViT block while returning its explicit multi-head attention weights.

    Args:
        block: A timm ``vision_transformer.Block`` instance.
        tokens: Token sequence shaped ``(batch, num_tokens, embed_dim)``.
        attn_mask: Optional additive attention bias shaped ``(1, num_heads, N, N)``.

    Returns:
        Tuple ``(updated_tokens, attn_weights)`` where ``attn_weights`` has shape
        ``(batch, num_heads, num_tokens, num_tokens)`` and stays attached to the autograd graph.
    """
    attn_module = block.attn
    normed = block.norm1(tokens)
    batch, num_tokens, _ = normed.shape
    gate = attn_module.gate(normed).sigmoid() if attn_module.gate is not None else None
    qkv = (
        attn_module.qkv(normed)
        .reshape(batch, num_tokens, 3, attn_module.num_heads, attn_module.head_dim)
        .permute(2, 0, 3, 1, 4)
    )
    query, key, value = qkv.unbind(0)
    query, key = attn_module.q_norm(query), attn_module.k_norm(key)

    scores = (query * attn_module.scale) @ key.transpose(-2, -1)
    if attn_mask is not None:
        scores = scores + attn_mask.to(dtype=scores.dtype)
    attn_weights = scores.softmax(dim=-1)
    attn_dropped = attn_module.attn_drop(attn_weights)

    attn_out = (attn_dropped @ value).transpose(1, 2).reshape(batch, num_tokens, -1)
    attn_out = attn_module.norm(attn_out)
    if gate is not None:
        attn_out = attn_out * gate
    attn_out = attn_module.proj_drop(attn_module.proj(attn_out))

    tokens = tokens + block.drop_path1(block.ls1(attn_out))
    tokens = tokens + block.drop_path2(block.ls2(block.mlp(block.norm2(tokens))))
    return tokens, attn_weights


def _tokens_to_spatial(
    tokens: torch.Tensor,
    num_prefix_tokens: int,
    grid_h: int,
    grid_w: int,
) -> torch.Tensor:
    """Drop prefix tokens and reshape patch tokens into a 2D feature map.

    Args:
        tokens: Token sequence shaped ``(batch, num_prefix_tokens + grid_h * grid_w, embed_dim)``.
        num_prefix_tokens: Number of leading CLS and register tokens to discard.
        grid_h: Patch grid height ``H_p``.
        grid_w: Patch grid width ``W_p``.

    Returns:
        Spatial feature tensor shaped ``(batch, embed_dim, grid_h, grid_w)``.
    """
    patch_tokens = tokens[:, num_prefix_tokens:, :]
    batch, _, dim = patch_tokens.shape
    return patch_tokens.transpose(1, 2).reshape(batch, dim, grid_h, grid_w)


def _first_pc_map(
    patch_tokens: torch.Tensor,
    reference_map: torch.Tensor,
    *,
    target_size: tuple[int, int],
) -> torch.Tensor:
    """Compute the sign-aligned first principal component map of final-block patch tokens.

    Args:
        patch_tokens: Patch feature grid shaped ``(batch, embed_dim, grid_h, grid_w)``.
        reference_map: Non-negative reference map shaped ``(batch, 1, grid_h, grid_w)`` (such as
            mean CLS attention) used to break the sign ambiguity of the first principal component.
        target_size: Output spatial size ``(height, width)``.

    Returns:
        Per-sample ``[0, 1]``-normalized PC1 feature map shaped ``(batch, 1, height, width)``.
    """
    batch, dim, grid_h, grid_w = patch_tokens.shape
    maps: list[torch.Tensor] = []
    for sample_idx in range(batch):
        flat = patch_tokens[sample_idx].float().reshape(dim, -1).transpose(0, 1)
        centered = flat - flat.mean(dim=0, keepdim=True)
        if torch.allclose(centered, torch.zeros_like(centered)):
            pc_scores = torch.zeros(grid_h * grid_w, device=flat.device, dtype=torch.float32)
        else:
            _, _, vh = torch.linalg.svd(centered, full_matrices=False)
            pc_scores = centered @ vh[0]
            ref = reference_map[sample_idx].float().reshape(-1)
            ref_centered = ref - ref.mean()
            if torch.dot(pc_scores, ref_centered).item() < 0.0:
                pc_scores = -pc_scores
        pc_min = pc_scores.min()
        pc_span = (pc_scores.max() - pc_min).clamp_min(1e-8)
        pc_norm = ((pc_scores - pc_min) / pc_span).reshape(1, 1, grid_h, grid_w)
        maps.append(pc_norm)

    stacked = torch.cat(maps, dim=0)
    return F.interpolate(
        stacked,
        size=target_size,
        mode="bilinear",
        align_corners=False,
    ).clamp(0.0, 1.0)


def _normalize_spatial_map(spatial_map: torch.Tensor) -> torch.Tensor:
    """Scale each sample in a non-negative ``(batch, 1, H, W)`` map by its maximum value.

    Args:
        spatial_map: Non-negative spatial map shaped ``(batch, 1, height, width)``.

    Returns:
        Tensor of the same shape with each sample scaled into ``[0, 1]``.
    """
    peak = spatial_map.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    return spatial_map / peak


def _group_count(channels: int, max_groups: int = 16) -> int:
    """Choose the largest GroupNorm group count up to ``max_groups`` that divides ``channels``.

    Args:
        channels: Number of feature channels.
        max_groups: Upper bound on the group count.

    Returns:
        Positive divisor of ``channels``.
    """
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def _conv_gn_gelu(in_channels: int, out_channels: int) -> nn.Sequential:
    """Build a 3x3 convolution followed by GroupNorm and GELU.

    Args:
        in_channels: Input channel count.
        out_channels: Output channel count.

    Returns:
        Sequential ``Conv2d -> GroupNorm -> GELU`` block.
    """
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.GroupNorm(_group_count(out_channels), out_channels),
        nn.GELU(),
    )
