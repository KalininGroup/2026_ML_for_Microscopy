"""Variant contract (same for every variant):
  build_model(cfg) -> nn.Module          REQUIRED. Input (N,1,512,512) in [0,1], output logits (N,2,H,W).
  build_loss(cfg) -> fn(logits, target)  optional. Default: CE + Dice, ignore 255.
  train_transform(img, mask)             optional. Default: random flips + 90 deg rotations.
  build_optimizer(cfg, params)           optional. Default: AdamW(lr, weight_decay) + cosine schedule.
B0 uses only the defaults."""
import segmentation_models_pytorch as smp


def build_model(cfg):
    return getattr(smp, cfg.get("arch", "Unet"))(
        encoder_name=cfg.get("encoder", "resnet34"),
        encoder_weights="imagenet" if cfg.get("pretrained", True) else None,
        in_channels=1,
        classes=2,
    )
