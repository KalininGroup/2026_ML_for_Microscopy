"""Variant contract (same for every variant):
  build_model(cfg) -> nn.Module          REQUIRED. Input (N,1,512,512) in [0,1], output logits (N,2,H,W).
  build_loss(cfg) -> fn(logits, target)  optional. Default: CE + Dice, ignore 255.
  train_transform(img, mask)             optional. Default: random flips + 90 deg rotations.
  build_optimizer(cfg, params)           optional. Default: AdamW(lr, weight_decay) + cosine schedule.

This variant: B0 with the Dice term swapped for Lovasz-Softmax.
  loss = 1.0 * CE(ignore_index=255) + 1.0 * LovaszLoss(multiclass, per_image=False, ignore_index=255)
Motivation: Berman, Rannen Triki, Blaschko, 'The Lovasz-Softmax loss: A tractable surrogate for the
optimization of the intersection-over-union measure in neural networks', CVPR 2018,
DOI: 10.1109/CVPR.2018.00464.
Everything else (model, augmentation, optimizer, schedule) uses the B0 defaults."""
import torch
import segmentation_models_pytorch as smp


def build_model(cfg):
    return getattr(smp, cfg.get("arch", "Unet"))(
        encoder_name=cfg.get("encoder", "resnet34"),
        encoder_weights="imagenet" if cfg.get("pretrained", True) else None,
        in_channels=1,
        classes=2,
    )


def build_loss(cfg):
    ce = torch.nn.CrossEntropyLoss(ignore_index=255)
    lovasz = smp.losses.LovaszLoss(mode="multiclass", per_image=False, ignore_index=255)
    w_ce = 1.0
    w_lovasz = 1.0

    def loss_fn(logits, target):
        target = target.long()
        # LovaszLoss applies softmax internally (from_logits=True by default) -> pass raw logits
        return w_ce * ce(logits, target) + w_lovasz * lovasz(logits, target)

    return loss_fn
