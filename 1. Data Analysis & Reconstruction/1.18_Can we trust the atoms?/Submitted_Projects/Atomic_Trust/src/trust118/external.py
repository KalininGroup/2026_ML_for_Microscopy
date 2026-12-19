"""Published ParticleLocSeg localisation U-Net, used as a declared external model.

Source: H. Eliasson and R. Erni, npj Comput. Mater. 10, 168 (2024),
doi:10.1038/s41524-024-01360-0; weights from Zenodo record 10.5281/zenodo.10887716
(`weights_localization_model.pth`, CC BY 4.0); architecture and post-processing follow the
authors' public code (github.com/benke97/ParticleLocSeg): min-max normalisation, sigmoid map,
threshold 0.1, connected components, intensity-weighted centre of mass.

The model was trained by its authors on the ParticleLocSeg generator; it never saw the
challenge ladder, the experimental images or Wei. It is reported in the learned-detector track.
"""

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import config


class LocalizationUNet(nn.Module):
    """Architecture of `localization_UNet` (same layer names, so the state dict loads as is)."""

    def __init__(self):
        super().__init__()

        def conv_block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1), nn.ReLU(inplace=True))

        def up(i, o):
            return nn.ConvTranspose2d(i, o, kernel_size=2, stride=2)

        self.conv1, self.pool1 = conv_block(1, 64), nn.MaxPool2d(2, 2)
        self.conv2, self.pool2 = conv_block(64, 128), nn.MaxPool2d(2, 2)
        self.conv3, self.pool3 = conv_block(128, 256), nn.MaxPool2d(2, 2)
        self.conv4, self.conv5 = conv_block(256, 512), conv_block(512, 512)
        self.upconv6, self.conv6 = up(512, 256), conv_block(512, 256)
        self.upconv7, self.conv7 = up(256, 128), conv_block(256, 128)
        self.upconv8, self.conv8 = up(128, 64), conv_block(128, 64)
        self.output = nn.Sequential(nn.Conv2d(64, 1, kernel_size=1), nn.Sigmoid())

    def forward(self, x):
        x1 = self.conv1(x)
        x3 = self.conv2(self.pool1(x1))
        x5 = self.conv3(self.pool2(x3))
        x8 = self.conv5(self.conv4(self.pool3(x5)))
        x11 = self.conv6(torch.cat([self.upconv6(x8), x5], 1))
        x14 = self.conv7(torch.cat([self.upconv7(x11), x3], 1))
        x17 = self.conv8(torch.cat([self.upconv8(x14), x1], 1))
        return self.output(x17)


def _md5(path):
    h = hashlib.md5()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(weights=None, device="cpu"):
    weights = Path(weights or config.PLSEG["weights"])
    if _md5(weights) != config.PLSEG["md5"]:
        raise ValueError(f"Checksum mismatch for {weights}; re-download it from Zenodo")
    net = LocalizationUNet()
    # the file is a plain dict of tensors from the authors' Zenodo record (checksum verified above)
    state = torch.load(weights, map_location="cpu", weights_only=False)
    net.load_state_dict(state["model_state_dict"])
    net.eval()
    return net.to(device)


def _minmax(img):
    x = np.asarray(img, np.float32)
    return np.maximum((x - x.min()) / max(float(x.max() - x.min()), 1e-12), 0)


def probability_maps(net, imgs):
    """Min-max normalised inputs (as in the authors' code), batched, padded to a multiple of 8."""
    from .nets import apply_batch
    return apply_batch(net, [_minmax(i) for i in imgs], multiple=8)


def detect_batch(net, imgs):
    return [components(pm) for pm in probability_maps(net, imgs)]


def detect(net, img):
    return detect_batch(net, [img])[0]


def components(pm):
    """Connected components of the map >= 0.1, intensity-weighted centre of mass.

    `score` is the peak probability of each component, kept for confidence features."""
    from scipy.ndimage import center_of_mass, label, maximum
    lab, n = label(pm >= config.PLSEG["threshold"])
    if n == 0:
        return dict(xy=np.empty((0, 2)), score=np.empty(0))
    idx = np.arange(1, n + 1)
    com = np.array(center_of_mass(pm, lab, idx)).reshape(-1, 2)  # (row, col)
    peak = np.asarray(maximum(pm, lab, idx), float)
    return dict(xy=com[:, ::-1].copy(), score=peak)
