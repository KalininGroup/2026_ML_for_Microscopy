"""Variant contract (same for every variant):
  build_model(cfg) -> nn.Module          REQUIRED. Input (N,1,512,512) in [0,1], output logits (N,2,H,W).
  build_loss(cfg) -> fn(logits, target)  optional. Default: CE + Dice, ignore 255.
  train_transform(img, mask)             optional. Default: random flips + 90 deg rotations.
  build_optimizer(cfg, params)           optional. Default: AdamW(lr, weight_decay) + cosine schedule.

This variant (try 6): try 5 with the plain CE term replaced by a boundary-weighted CE.
  model = smp.Unet(resnet34, imagenet, in_channels=1, classes=2, decoder_attention_type="scse")
  loss  = 1.0 * boundaryCE + 1.0 * LovaszLoss(multiclass, per_image=False, ignore_index=255)
Boundary-weighted CE: martensite/ferrite masks are dilated with a k x k max-pool
(k = cfg['boundary_width'], default 5); the band B where both dilations are positive (pixels within
2 px of both phases) gets pixel weight 1 + cfg['boundary_weight'] (default 2.0 -> 3), others weight 1,
ignore pixels (255) weight 0. Ignore pixels belong to neither mask, so they create no false boundaries.
CE = sum(w * ce_pix) / sum(w). The Lovasz term is unweighted as before.

Motivation (this change): Ronneberger, Fischer, Brox, 'U-Net: Convolutional Networks for Biomedical
Image Segmentation', MICCAI 2015, DOI: 10.1007/978-3-319-24574-4_28 (pixel-wise weight map
emphasising object borders in the cross-entropy loss).
Motivation (attention, from try 2): Roy, Navab, Wachinger, 'Concurrent Spatial and Channel Squeeze &
Excitation in Fully Convolutional Networks', MICCAI 2018, DOI: 10.1007/978-3-030-00928-1_48.
Motivation (loss, from try 1): Berman, Rannen Triki, Blaschko, 'The Lovasz-Softmax loss: A tractable
surrogate for the optimization of the intersection-over-union measure in neural networks', CVPR 2018,
DOI: 10.1109/CVPR.2018.00464.
Everything else (augmentation, optimizer, schedule) uses the B0 defaults."""
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp


def build_model(cfg):
    arch = cfg.get("arch", "Unet")
    kwargs = dict(
        encoder_name=cfg.get("encoder", "resnet34"),
        encoder_weights="imagenet" if cfg.get("pretrained", True) else None,
        in_channels=1,
        classes=2,
    )
    attn = cfg.get("decoder_attention", None)
    if arch == "Unet" and attn is not None and str(attn).lower() not in ("none", "null", ""):
        kwargs["decoder_attention_type"] = attn
    return getattr(smp, arch)(**kwargs)


def build_loss(cfg):
    lovasz = smp.losses.LovaszLoss(mode="multiclass", per_image=False, ignore_index=255)
    w_ce = 1.0
    w_lovasz = 1.0
    k = int(cfg.get("boundary_width", 5))
    bw = float(cfg.get("boundary_weight", 2.0))

    def boundary_weight_map(target):
        with torch.no_grad():
            m = (target == 1).float()[:, None]
            f = (target == 0).float()[:, None]
            valid = (target != 255).float()
            dil_m = F.max_pool2d(m, k, stride=1, padding=k // 2)
            dil_f = F.max_pool2d(f, k, stride=1, padding=k // 2)
            B = ((dil_m > 0) & (dil_f > 0)).float().squeeze(1)
            w = (1.0 + bw * B) * valid
        return w

    def loss_fn(logits, target):
        target = target.long()
        w = boundary_weight_map(target)
        ce_pix = F.cross_entropy(logits, target, ignore_index=255, reduction="none")
        ce = (w * ce_pix).sum() / w.sum().clamp_min(1.0)
        # LovaszLoss applies softmax internally (from_logits=True by default) -> pass raw logits
        return w_ce * ce + w_lovasz * lovasz(logits, target)

    return loss_fn
