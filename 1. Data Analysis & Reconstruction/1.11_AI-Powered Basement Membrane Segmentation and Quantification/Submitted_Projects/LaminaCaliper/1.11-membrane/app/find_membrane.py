"""Automatic PROPOSAL of the membrane centreline. It measures nothing and core.py is not used here.

The model is detector P3d, variant V1 (thin centreline target), checkpoint 3000, seed 1: the one
checked in results/nm_check/. Five leave-one-image-out models exist; fold N never saw TEM N.
The network, the tiled inference and the steps from probability to line are copied from
detector_v5_unet.py, detector_v3.to_det, metric_v2.skel and nm_check_v1.py. Nothing is trained.
"""
import sklearn.ensemble  # noqa: F401  (must precede torch: libomp clash)

import time
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from skimage.transform import rescale

import core
import separation as sep
from profile_check import OUT, trace_segments

P3D = Path(__file__).resolve().parent.parent   # repo root; checkpoints in models/
CHECKPOINT = 3000
DET_PX = 5.51                # detection grid, nm per pixel
MIN_COMP_NM = 500            # shorter pieces are dropped (metric_v2)
MIN_PIECE_PX = 40            # native pixels, as for the expert line
HAND_NM = 200.0              # one editable point every 200 nm, the line that was checked
PATCH = 512
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class Block(nn.Sequential):
    def __init__(self, a, b):
        super().__init__(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                         nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, ch=(16, 32, 64, 128)):
        super().__init__()
        self.e = nn.ModuleList([Block(1 if i == 0 else ch[i - 1], c) for i, c in enumerate(ch)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i], ch[i - 1], 2, stride=2)
                                 for i in range(len(ch) - 1, 0, -1)])
        self.d = nn.ModuleList([Block(2 * ch[i - 1], ch[i - 1]) for i in range(len(ch) - 1, 0, -1)])
        self.out = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, b in enumerate(self.e):
            x = b(x)
            if i < len(self.e) - 1:
                skips.append(x)
                x = Fn.max_pool2d(x, 2)
        for up, b in zip(self.up, self.d):
            x = b(torch.cat([up(x), skips.pop()], 1))
        return self.out(x)


@lru_cache(maxsize=None)
def load_model(fold):
    """(network, probability threshold) of the model that did not see TEM <fold>."""
    net = UNet().to(DEVICE)
    path = P3D / "models" / f"V1_w1_f{fold}_s1_it{CHECKPOINT}.pt"
    net.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    net.eval()
    d = pd.read_csv(OUT / "p3d_target" / "p3d.csv")
    d = d[(d.variant == "V1") & (d.fold == f"TEM {fold}") & (d.image == f"TEM {fold}")
          & (d.checkpoint == CHECKPOINT) & (d.seed == 1) & (d.role == "heldout")]
    assert len(d) == 1, f"no single threshold for fold {fold}"
    return net, float(d.fitted_threshold.iloc[0])


@torch.no_grad()
def infer(net, z):
    """Tiled inference with Gaussian weights, as in detector_v5_unet.infer."""
    H, W = z.shape
    zz = np.pad(z, ((0, max(0, PATCH - H)), (0, max(0, PATCH - W))), mode="reflect")
    Hp, Wp = zz.shape
    st = PATCH // 2
    rs, cs = list(range(0, Hp - PATCH + 1, st)), list(range(0, Wp - PATCH + 1, st))
    if rs[-1] != Hp - PATCH:
        rs.append(Hp - PATCH)
    if cs[-1] != Wp - PATCH:
        cs.append(Wp - PATCH)
    g1 = np.exp(-((np.arange(PATCH) - (PATCH - 1) / 2) ** 2) / (2 * (PATCH / 4) ** 2))
    g = np.outer(g1, g1).astype(np.float32)
    acc, wsum = np.zeros((Hp, Wp), np.float32), np.zeros((Hp, Wp), np.float32)
    for r in rs:
        for c in cs:
            x = torch.from_numpy(zz[None, None, r:r + PATCH, c:c + PATCH].copy()).to(DEVICE)
            p = torch.sigmoid(net(x))[0, 0].float().cpu().numpy()
            acc[r:r + PATCH, c:c + PATCH] += p * g
            wsum[r:r + PATCH, c:c + PATCH] += g
    return (acc / np.maximum(wsum, 1e-6))[:H, :W]


def probability_map(img, px_nm, fold):
    """(map on the 5.51 nm grid, its pixel size, threshold)."""
    f = px_nm / DET_PX
    # Within 10% of the training pixel size the picture is used as it is. Resampling by a few per
    # cent smoothed it enough to lose most of the membrane (TEM 38 .TIF with a clicked scale bar).
    if abs(f - 1) < 0.10:
        small, p5 = img.astype(np.float32), px_nm
    else:
        small = rescale(img.astype(float), f, order=1, anti_aliasing=True,
                        preserve_range=True).astype(np.float32)
        p5 = px_nm * img.shape[0] / small.shape[0]
    noise = sep.noise_px(small)
    if not noise > 0:
        raise ValueError("the image has no measurable noise level (blank or synthetic?)")
    z = ((small - np.median(small)) / noise).astype(np.float32)
    net, threshold = load_model(fold)
    return infer(net, z), p5, threshold


def lines_from_map(prob, p5, threshold, shape):
    """Skeleton pieces in native pixels (x, y), one point every 200 nm, longest first."""
    pred = prob >= threshold
    if not pred.any():
        return [], p5
    sk = skeletonize(pred)
    lab, n = ndi.label(pred, structure=np.ones((3, 3)))
    length = ndi.sum(sk, lab, np.arange(1, n + 1)) * p5
    sk = sk & np.r_[False, length >= MIN_COMP_NM][lab]
    segments, _ = trace_segments(sk)
    scale = np.array([shape[0] / prob.shape[0], shape[1] / prob.shape[1]])
    return [((np.asarray(s, float) + 0.5) * scale - 0.5)[:, ::-1] for s in segments], p5


def propose(img, px_nm, fold):
    """Returns (polylines in native pixels, seconds spent including loading the model)."""
    start = time.time()
    prob, p5, threshold = probability_map(np.asarray(img, float), px_nm, fold)
    pieces, _ = lines_from_map(prob, p5, threshold, np.asarray(img).shape)
    out = []
    for p in pieces:
        if len(p) < 2:
            continue
        s = core.arc_length(p)
        if s[-1] < MIN_PIECE_PX:
            continue
        t = np.r_[np.arange(0, s[-1], HAND_NM / px_nm), s[-1]]
        out.append(np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])])
    return out, time.time() - start
