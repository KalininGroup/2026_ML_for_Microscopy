"""Variant contract (same for every variant):
  build_model(cfg) -> nn.Module          REQUIRED. Input (N,1,512,512) in [0,1], output logits (N,2,H,W).
  build_loss(cfg) -> fn(logits, target)  optional. Default: CE + Dice, ignore 255.
  train_transform(img, mask)             optional. Default: random flips + 90 deg rotations.
  build_optimizer(cfg, params)           optional. Default: AdamW(lr, weight_decay) + cosine schedule.

This variant: B0 network and training plus D4 test-time augmentation at inference (unchanged),
with one change: concurrent spatial and channel squeeze-and-excitation (scSE) attention in every
U-Net decoder block, selected by the config key `decoder_attention` (scse; smp default reduction 16).
Motivation: Roy et al., "Concurrent Spatial and Channel Squeeze & Excitation in Fully Convolutional
Networks", DOI 10.1007/978-3-030-00928-1_48.
In eval mode the model averages softmax probabilities over the 8 symmetries of the square
(4 rotations x horizontal flip) and returns log of the mean probability as logits.
Loss, train_transform and optimizer are the trainer defaults (as in B0)."""
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


class D4TTA(nn.Module):
    """Wraps a segmentation net. Training: plain forward. Eval: D4 test-time augmentation."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        if self.training:
            return self.net(x)

        p_sum = None
        for k in (0, 1, 2, 3):
            for flip in (False, True):
                xt = torch.rot90(x, k, dims=(2, 3))
                if flip:
                    xt = torch.flip(xt, dims=(3,))
                y = self.net(xt)
                # invert in reverse order: undo flip first, then undo rotation
                if flip:
                    y = torch.flip(y, dims=(3,))
                y = torch.rot90(y, -k, dims=(2, 3))
                p = torch.softmax(y.float(), dim=1)
                p_sum = p if p_sum is None else p_sum + p

        p_mean = p_sum / 8.0
        return torch.log(p_mean.clamp_min(1e-7))


def build_model(cfg):
    kwargs = dict(
        encoder_name=cfg.get("encoder", "resnet34"),
        encoder_weights="imagenet" if cfg.get("pretrained", True) else None,
        in_channels=1,
        classes=2,
    )
    decoder_attention = cfg.get("decoder_attention", None)
    if decoder_attention is not None:
        # scSE attention in each decoder block of smp.Unet
        kwargs["decoder_attention_type"] = decoder_attention
    net = getattr(smp, cfg.get("arch", "Unet"))(**kwargs)
    return D4TTA(net)
