"""Carbide segmentation of HCCI SEM images with the exported U-Net.

    from carbide_predictor import predict
    prob = predict({"bse_low": image1, "se_high": image2})

`prob` is the probability of carbide for each pixel (0 to 1), at the size of the input.
bse_low is required; bse_high, se_low and se_high are optional, and any that are
missing are handled by the model.

Keep carbide_unet_v2.pt next to this file. Needs torch and numpy; tifffile to read .tif.
The model was trained only on synthetic images (make_synthetic_hcci_v2.py).
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VIEWS = ["bse_low", "bse_high", "se_low", "se_high"]
WEIGHTS = Path(__file__).resolve().with_name("carbide_unet_v2.pt")


class ChannelMask(nn.Module):
    """Sets missing frames to zero. Has the same stored state as in training."""

    def __init__(self):
        super().__init__()
        self.register_buffer("keep_indices", torch.tensor([0]))

    def forward(self, x, channel_mask):
        return x * channel_mask[:, :, None, None], channel_mask


class DoubleConv(nn.Module):

    def __init__(self, in_ch, out_ch):

        super().__init__()

        self.net = nn.Sequential(

            nn.Conv2d(
                in_ch, out_ch, 3, padding=1
            ),

            nn.GroupNorm(4, out_ch),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_ch, out_ch, 3, padding=1
            ),

            nn.GroupNorm(4, out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        return self.net(x)


class MultiChannelUNet(nn.Module):

    def __init__(
        self,
        base=8
    ):

        super().__init__()

        self.channel_mask = ChannelMask()

        self.enc1 = DoubleConv(8, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)

        self.bottleneck = DoubleConv(
            base * 4, base * 8
        )

        self.pool = nn.MaxPool2d(2)

        self.up3 = nn.ConvTranspose2d(
            base * 8, base * 4, 2, stride=2
        )

        self.dec3 = DoubleConv(
            base * 8, base * 4
        )

        self.up2 = nn.ConvTranspose2d(
            base * 4, base * 2, 2, stride=2
        )

        self.dec2 = DoubleConv(
            base * 4, base * 2
        )

        self.up1 = nn.ConvTranspose2d(
            base * 2, base, 2, stride=2
        )

        self.dec1 = DoubleConv(
            base * 2, base
        )

        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x, channel_mask):

        x, mask = self.channel_mask(
            x, channel_mask
        )

        # Explicit channel availability
        availability = mask[:, :, None, None]

        availability = availability.expand_as(x)

        x = torch.cat(
            [x, availability],
            dim=1
        )

        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        b = self.bottleneck(self.pool(e3))

        # Decoder
        d3 = self.up3(b)
        d3 = self.dec3(
            torch.cat([d3, e3], dim=1)
        )

        d2 = self.up2(d3)
        d2 = self.dec2(
            torch.cat([d2, e2], dim=1)
        )

        d1 = self.up1(d2)
        d1 = self.dec1(
            torch.cat([d1, e1], dim=1)
        )

        return self.head(d1)


@lru_cache(maxsize=None)
def load_model(weights=WEIGHTS, device=None):
    """Load the network once; later calls return the same one."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(weights, map_location=device, weights_only=True)
    model = MultiChannelUNet(base=checkpoint["base"])
    model.load_state_dict(checkpoint["state"])
    return model.to(device).eval()


def normalize(image):
    """Scale to 0-1 between the 1st and 99th percentile, as in training."""
    image = np.asarray(image, dtype=np.float32)
    low, high = np.percentile(image, [1, 99])
    return np.clip((image - low) / max(high - low, 1e-6), 0, 1).astype(np.float32)


@torch.no_grad()
def predict(images, size=512, weights=WEIGHTS, device=None):
    """Predict the carbide probability mask of one region.

    Parameters
    ----------
    images : dict
        Frame name -> 2D array of any numeric type, all of the same shape and aligned.
        "bse_low" is required; "bse_high", "se_low" and "se_high" are optional.
    size : int
        The images are resized so that their shorter side has this many pixels. The model
        was trained at 512, and tested on real 1024 x 1024 images reduced to 512.
    weights, device : optional
        Another checkpoint, or "cpu" / "cuda".

    Returns
    -------
    2D float32 array, same shape as the input: probability of carbide, 0 to 1.
    """
    unknown = set(images) - set(VIEWS)
    if unknown:
        raise ValueError(f"Unknown frames {sorted(unknown)}; expected names from {VIEWS}")
    if "bse_low" not in images:
        raise ValueError("bse_low is required: the model was always given it in training")
    shapes = {np.shape(image) for image in images.values()}
    if len(shapes) != 1 or len(next(iter(shapes))) != 2:
        raise ValueError(f"All frames must be 2D and of the same shape, got {sorted(shapes)}")
    shape = next(iter(shapes))

    model = load_model(weights, device)
    device = next(model.parameters()).device
    x = np.stack([
        normalize(images[v]) if v in images else np.zeros(shape, np.float32) for v in VIEWS
    ])
    x = torch.from_numpy(x)[None].to(device)
    mask = torch.tensor([[float(v in images) for v in VIEWS]], device=device)

    # The network halves the image 3 times, so each side must be a multiple of 8.
    scale = size / min(shape)
    small = tuple(max(8, round(side * scale / 8) * 8) for side in shape)
    x = F.interpolate(x, size=small, mode="bilinear", align_corners=False)
    prob = torch.sigmoid(model(x, mask))
    prob = F.interpolate(prob, size=shape, mode="bilinear", align_corners=False)
    return prob[0, 0].cpu().numpy()


def load_dataset(folder):
    """Find the frames of every region in a folder.

    Files must be named <region>__<frame>.npy, .tif or .tiff, for example
    AsCast_Detail_Nital__bse_low.npy. Returns {region: {frame: path}}; regions
    without bse_low are left out, with a message.
    """
    regions = {}
    for path in sorted(Path(folder).iterdir()):
        region, _, frame = path.stem.rpartition("__")
        if region and frame in VIEWS and path.suffix.lower() in (".npy", ".tif", ".tiff"):
            regions.setdefault(region, {})[frame] = path
    for region in [r for r, frames in regions.items() if "bse_low" not in frames]:
        print(f"Skipped {region}: no bse_low frame")
        del regions[region]
    if not regions:
        raise ValueError(f"No usable <region>__<frame> images in {folder}")
    return regions


def read_image(path):
    """Read a 2D .npy or .tif image."""
    path = Path(path)
    if path.suffix.lower() == ".npy":
        return np.load(path)
    import tifffile

    return tifffile.imread(path)
