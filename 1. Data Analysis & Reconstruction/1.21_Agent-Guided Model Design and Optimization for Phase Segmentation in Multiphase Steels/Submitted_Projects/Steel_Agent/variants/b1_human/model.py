"""B1 try 8 (hypothesis H9): kept state of try 4 (MicroNet encoder) + test-time augmentation by mirroring.

Tries 5-7 were discarded. Training is exactly try 4. New: in eval mode (val and test), the prediction is the mean
softmax over the 4 mirror versions of the image (none, flip x, flip y, flip both), each flipped back, as in nnU-Net's
fixed inference ("Test time augmentation by mirroring along all axes is applied"; Isensee et al. 2021, Nature Methods
18, 203-211, doi:10.1038/s41592-020-01008-z), the method Medghalchi et al. 2024 used on this dataset.
forward() returns log(mean softmax), so argmax works as before. In training mode nothing changes.
Encoder (kept from try 4): ResNet34 pretrained on ImageNet and then fine-tuned on MicroNet (>100k micrographs),
Stuckner et al. 2022, npj Comput Mater 8, 200, doi:10.1038/s41524-022-00878-5. Weights: NASA, MIT licence,
github.com/nasa/pretrained-microscopy-models (same URL as pmm.util.get_pretrained_microscopynet_url).
The 3-channel first conv is summed to 1 channel, as segmentation_models_pytorch does for ImageNet weights.

Variant contract: build_model(cfg) REQUIRED; loss / train_transform / optimizer: defaults."""
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

URL = ("https://nasa-public-data.s3.amazonaws.com/microscopy_segmentation_models/"
       "{encoder}_pretrained_imagenet-microscopynet_v1.0.pth.tar")


def _build_unet(cfg):
    weights = cfg.get("encoder_weights", "imagenet")
    pretrained = cfg.get("pretrained", True)
    model = getattr(smp, cfg.get("arch", "Unet"))(
        encoder_name=cfg.get("encoder", "resnet34"),
        encoder_weights="imagenet" if pretrained and weights == "imagenet" else None,
        in_channels=1,
        classes=2,
    )
    if pretrained and weights == "imagenet-micronet":
        sd = torch.hub.load_state_dict_from_url(URL.format(encoder=cfg.get("encoder", "resnet34")),
                                                map_location="cpu", weights_only=True)
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}  # classifier head is not used
        sd["conv1.weight"] = sd["conv1.weight"].sum(1, keepdim=True)    # RGB -> 1 grey channel
        model.encoder.load_state_dict(sd, strict=True)
    return model


class MirrorTTA(nn.Module):
    def __init__(self, net, use_tta=True):
        super().__init__()
        self.net, self.use_tta = net, use_tta

    def forward(self, x):
        if self.training or not self.use_tta:
            return self.net(x)
        prob = 0
        for dims in ([], [3], [2], [2, 3]):  # mirror along all axes (2D: x, y, both)
            xi = torch.flip(x, dims) if dims else x
            p = self.net(xi).softmax(1)
            prob = prob + (torch.flip(p, dims) if dims else p)
        return (prob / 4).clamp(min=1e-8).log()


def build_model(cfg):
    return MirrorTTA(_build_unet(cfg), use_tta=bool(cfg.get("mirror_tta", True)))
