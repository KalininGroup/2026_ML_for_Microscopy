"""Cross-check 2: the neural network of the hackathon code, run with NumPy only.

Copied from src/kikuchi/ml/preprocess.py and predict.py of "Kikuchi Line Identification for On-Axis
Alignment Code.zip", with unchanged numbers; the weights in models/ are the trained files of that
zip. Nothing is trained here. Three networks vote; their spread and their own error estimates give
one sigma per axis, multiplied by a factor that was fixed on simulated patterns. Pixels are turned
into stage tilts with the calibration of solver.py.
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
from scipy import ndimage as ndi

from . import ROOT, solver

N = 80  # network input is N x N
PITCH = 4.0  # camera pixels per input cell, so the input covers +-160 px
MASK_R = 38.0  # px; the direct beam and its rim are hidden from the network
MAX_SIGMA = 0.5  # deg; above this the answer counts as unreliable

_c = (np.arange(N) - (N - 1) / 2) * PITCH
GX, GY = np.meshgrid(_c, _c)
GR = np.hypot(GX, GY)
_BIN = np.minimum((GR / PITCH).astype(int), N)
_CNT = np.bincount(_BIN.ravel())
_CHANNELS = [1, 16, 32, 48, 64]


def flatten(image: np.ndarray) -> np.ndarray:
    """image: N x N brightness above background (beam disc near 5000 counts)."""
    image = np.clip(image, 0, None)
    log_image = np.where(GR < MASK_R, 0, np.log(image + 6))
    w = (GR >= MASK_R).astype(float)
    prof = np.bincount(_BIN.ravel(), (log_image * w).ravel()) / np.maximum(np.bincount(_BIN.ravel(), w.ravel()), 1)
    d = (log_image - prof[_BIN]) * w

    def blur(v, s):
        return ndi.gaussian_filter(v, s) / (ndi.gaussian_filter(w, s) + 1e-3)
    d = (d - blur(d, 3.0)) * w
    d /= np.sqrt(blur(d * d, 5.0)) + .03
    lin = np.bincount(_BIN.ravel(), image.ravel()) / _CNT
    return (np.clip(d, -3, 3) * w * (lin / (lin + 8))[_BIN]).astype(np.float32)


def network_input(counts: np.ndarray, beam) -> np.ndarray:
    """Full camera image to network input, centred on the beam."""
    im = np.asarray(counts, float) * 5000 / max(np.percentile(counts, 99.9), 1)
    y, x = np.mgrid[:im.shape[0], :im.shape[1]]
    bg = np.median(im[np.hypot(x - beam[0], y - beam[1]) > .46 * min(im.shape)])
    s = ndi.gaussian_filter(im - bg, 1.6)
    return flatten(ndi.map_coordinates(s, [GY + beam[1], GX + beam[0]], order=1, cval=0))


def _layers(p: np.ndarray) -> list:
    out, o = [], 0
    for a, b in zip(_CHANNELS[:-1], _CHANNELS[1:]):
        w = p[o:o + 9 * a * b].reshape(b, a, 3, 3)
        o += 9 * a * b
        out.append((w, p[o:o + b]))
        o += b
    for a, b in ((1600, 128), (128, 4)):
        w = p[o:o + a * b].reshape(b, a)
        o += a * b
        out.append((w, p[o:o + b]))
        o += b
    if o != len(p):
        raise ValueError("the network file does not have the expected size")
    return out


def _forward(layers: list, x: np.ndarray) -> np.ndarray:
    """x: N x N input. Returns pole x, y and log-sigma x, y in units of 100 px."""
    a = np.asarray(x, np.float32)[None]
    for w, b in layers[:4]:
        s = a.shape[-1]
        q = np.pad(a, ((0, 0), (1, 1), (1, 1)))
        y = np.zeros((len(b), s, s), np.float32) + b[:, None, None]
        for i in range(3):
            for j in range(3):
                y += np.tensordot(w[:, :, i, j], q[:, i:i + s, j:j + s], 1)
        a = np.maximum(y.reshape(len(b), s // 2, 2, s // 2, 2).max((2, 4)), 0)
    h = np.maximum(layers[4][0] @ a.ravel() + layers[4][1], 0)
    return layers[5][0] @ h + layers[5][1]


@lru_cache(maxsize=1)
def networks() -> tuple[list, float]:
    folder = ROOT / "models"
    files = sorted(folder.glob("net*.npz"))
    if not files:
        raise FileNotFoundError(f"no trained networks in {folder}")
    return [_layers(np.load(f)["params"]) for f in files], json.loads((folder / "uncertainty.json").read_text())["factor"]


def solve(counts: np.ndarray) -> dict:
    """Stage move (degrees) that brings the zone axis onto the beam, with one-sigma errors."""
    nets, factor = networks()
    beam, _ = solver.find_disc(counts)
    x = network_input(counts, beam)
    votes = []
    for net in nets:  # each pattern is also read upside down
        a, b = _forward(net, x), _forward(net, x[::-1, ::-1])
        votes += [a, np.r_[-b[:2], b[2:]]]
    votes = np.array(votes)
    variance = np.exp(2 * np.clip(votes[:, 2:], -5, 2)).mean(0) + votes[:, :2].var(0)
    pole, sigma_px = votes[:, :2].mean(0) * 100, np.sqrt(variance) * 100 * factor
    inverse = np.linalg.inv(solver.load_calibration()["M"])
    d, sigma = -inverse @ pole, np.sqrt(inverse ** 2 @ sigma_px ** 2)
    return dict(d_alpha=float(d[0]), d_beta=float(d[1]), sd_alpha=float(sigma[0]), sd_beta=float(sigma[1]),
                pole=[float(v) for v in pole + beam], beam=[float(v) for v in beam], reliable=bool(max(sigma) < MAX_SIGMA))
