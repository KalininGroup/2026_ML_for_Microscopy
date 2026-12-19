"""Learned evidence channel: features trained so that our FFT correlation peaks at the right place.

Self-taught: the training pairs come from our own confidently registered tomograms. For each
one, the high-mag projection is resampled into the low-mag frame (so pixel p of both images
shows the same place). Training samples a small patch of the high-mag image (the template) and
a larger window of the low-mag image around it (the search region), and trains two small
fully-convolutional encoders - one per magnification - so that the correlation of the template
features over the search features peaks at the true offset (cross-entropy over all offsets,
as in SiamFC tracking). At inference the encoders turn the full low-mag projection and the
full high-mag template into feature maps, which the usual FFT search correlates.

Needs torch (CPU works; a GPU is much faster for training).
"""

from __future__ import annotations

import typing

import numpy as np

from hackathon_alignment.align import bandpass, rot2d, standardize

if typing.TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


def prep(img2d: NDArray, highpass_sigma: float = 10.0) -> NDArray[np.float32]:
    """Input normalisation shared by both magnifications (NaN-safe)."""
    img = np.asarray(img2d, np.float32)
    bad = ~np.isfinite(img)
    if bad.any():
        img = np.where(bad, np.nanmean(img), img)
    out = standardize(bandpass(img, 0.5, highpass_sigma))
    out[bad] = np.nan
    return out


# ----------------------------------------------------------------------------- model


def make_encoder(channels: int = 8, width: int = 32):
    import torch.nn as nn

    def block(cin, cout, dil=1):
        return [nn.Conv2d(cin, cout, 3, padding=dil, dilation=dil), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]

    return nn.Sequential(*block(1, width), *block(width, width, 2), *block(width, width, 4),
                         *block(width, width, 2), nn.Conv2d(width, channels, 1))


class PairModel:
    """Two encoders (low-mag, high-mag) + a learnable temperature."""

    def __init__(self, channels: int = 8, width: int = 32, device: str = "cpu"):
        import torch

        self.device = device
        self.f_low = make_encoder(channels, width).to(device)
        self.f_high = make_encoder(channels, width).to(device)
        self.log_t = torch.zeros((), device=device, requires_grad=True)

    def parameters(self):
        return [*self.f_low.parameters(), *self.f_high.parameters(), self.log_t]

    def train(self, mode: bool = True):
        self.f_low.train(mode)
        self.f_high.train(mode)

    def state_dict(self):
        return {"f_low": self.f_low.state_dict(), "f_high": self.f_high.state_dict(), "log_t": self.log_t.detach()}

    def load_state_dict(self, d):
        self.f_low.load_state_dict(d["f_low"])
        self.f_high.load_state_dict(d["f_high"])
        self.log_t.data = d["log_t"].to(self.device)


def load_model(path, device: str = "cpu", channels: int = 8, width: int = 32) -> PairModel:
    """A PairModel saved with torch.save(model.state_dict()), ready for inference."""
    import torch

    model = PairModel(channels, width, device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.train(False)
    return model


def _corr_logits(model: PairModel, tmpl, search):
    """tmpl (B,1,t,t), search (B,1,s,s) -> logits (B, (s-t+1)^2) of template-feature correlation."""
    import torch
    import torch.nn.functional as F

    ft = model.f_high(tmpl)
    fs = model.f_low(search)
    ft = ft - ft.mean(dim=(2, 3), keepdim=True)
    ft = ft / (ft.flatten(1).norm(dim=1)[:, None, None, None] + 1e-6)
    B, C, t, _ = ft.shape
    out = F.conv2d(fs.reshape(1, B * C, *fs.shape[2:]), ft, groups=B)  # per-sample correlation
    out = out.reshape(B, -1)
    out = (out - out.mean(1, keepdim=True)) / (out.std(1, keepdim=True) + 1e-6)
    return out * torch.exp(model.log_t) * 4.0


# --------------------------------------------------------------------- training data


class PairSampler:
    """Random (template, search, offset) samples from co-registered image pairs.

    pairs: list of (low2d, high2d_in_low_frame) with NaN where the high-mag image has no data.
    """

    def __init__(self, pairs: Sequence[tuple[NDArray, NDArray]], tmpl: int = 48, shift: int = 32, seed: int = 0):
        self.pairs, self.t, self.s = pairs, tmpl, shift
        self.rng = np.random.default_rng(seed)
        self.valid = []
        for low, high in pairs:  # template positions fully inside valid data, search inside the low image
            ok = np.isfinite(high)
            from scipy.ndimage import binary_erosion

            ok = binary_erosion(ok, np.ones((tmpl + 1, tmpl + 1), bool))
            m = tmpl // 2 + 2 * shift + 1  # search windows (offset up to +-shift) stay inside the image
            ok[:m] = False
            ok[-m:] = False
            ok[:, :m] = False
            ok[:, -m:] = False
            self.valid.append(np.argwhere(ok))

    def batch(self, n: int):
        t, s, h = self.t, self.s, self.t // 2
        T, S, Y = np.empty((n, 1, t, t), np.float32), np.empty((n, 1, t + 2 * s, t + 2 * s), np.float32), np.empty(n, int)
        for i in range(n):
            k = self.rng.integers(len(self.pairs))
            low, high = self.pairs[k]
            cy, cx = self.valid[k][self.rng.integers(len(self.valid[k]))]
            dy, dx = self.rng.integers(-s, s + 1, 2)  # where the template sits inside the search window
            tmpl = high[cy - h:cy - h + t, cx - h:cx - h + t]
            sy, sx = cy - h - s - dy, cx - h - s - dx
            search = low[sy:sy + t + 2 * s, sx:sx + t + 2 * s]
            rot, flip = self.rng.integers(4), self.rng.integers(2)  # same geometry for both
            tmpl, search = np.rot90(tmpl, rot), np.rot90(search, rot)
            oy, ox = s + dy, s + dx
            for _ in range(rot):  # rotate the offset with the image (np.rot90 is counter-clockwise)
                oy, ox = 2 * s - ox, oy
            if flip:
                tmpl, search, ox = tmpl[:, ::-1], search[:, ::-1], 2 * s - ox
            T[i, 0] = tmpl * self.rng.uniform(0.8, 1.2) + self.rng.normal(0, 0.1, tmpl.shape)
            S[i, 0] = search * self.rng.uniform(0.8, 1.2) + self.rng.normal(0, 0.1, search.shape)
            Y[i] = oy * (2 * s + 1) + ox
        return T, S, Y


def train(pairs, steps: int = 2000, batch: int = 32, lr: float = 2e-3, channels: int = 8, width: int = 32,
          device: str = "cpu", seed: int = 0, log_every: int = 200, verbose: bool = True) -> PairModel:
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    model = PairModel(channels, width, device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    sampler = PairSampler(pairs, seed=seed)
    model.train(True)
    acc_hist = []
    for step in range(1, steps + 1):
        T, S, Y = sampler.batch(batch)
        logits = _corr_logits(model, torch.from_numpy(T).to(device), torch.from_numpy(S).to(device))
        y = torch.from_numpy(Y).to(device)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        acc_hist.append((logits.argmax(1) == y).float().mean().item())
        if verbose and step % log_every == 0:
            print(f"  step {step}: loss {loss.item():.3f}, exact-offset acc (last {log_every}) "
                  f"{np.mean(acc_hist[-log_every:]):.2f}", flush=True)
    model.train(False)
    return model


# ------------------------------------------------------------------------- inference


def features(encoder, img2d: NDArray, device: str = "cpu") -> NDArray[np.float32]:
    """(C, H, W) feature maps of a normalised image (NaN -> 0)."""
    import torch

    x = torch.from_numpy(np.nan_to_num(img2d, nan=0.0).astype(np.float32))[None, None].to(device)
    with torch.no_grad():
        return encoder(x)[0].cpu().numpy()


def learned_score_map(model: PairModel, low2d: NDArray, tmpl2d: NDArray, angles: Sequence[float],
                      device: str = "cpu") -> tuple[NDArray[np.float64], int]:
    """Correlation of learned template features over learned low-mag features, best over angles.

    low2d, tmpl2d: prep()-normalised images (template in its own frame, as for coarse_search_2d).
    Returns (map, radius): map index + radius = template centre (y, x) in the low image.
    """
    from scipy.ndimage import affine_transform
    from scipy.signal import fftconvolve

    fl = features(model.f_low, low2d, device)
    ft = features(model.f_high, tmpl2d, device)
    radius = int((min(tmpl2d.shape) - 1) // 2)
    D = 2 * radius + 1
    yy, xx = np.mgrid[:D, :D]
    disc = (yy - radius) ** 2 + (xx - radius) ** 2 <= radius**2
    c = (np.asarray(tmpl2d.shape, float) - 1) / 2
    best = None
    for a in angles:
        Rinv = np.linalg.inv(rot2d(a))
        total = 0.0
        for ch in range(ft.shape[0]):
            t = affine_transform(ft[ch], Rinv, offset=c - Rinv @ np.array([radius, radius], float),
                                 output_shape=(D, D), order=1)
            t = np.where(disc, t - t[disc].mean(), 0.0)
            total = total + fftconvolve(fl[ch], t[::-1, ::-1], mode="valid")
        best = total if best is None else np.maximum(best, total)
    return best, radius


AGREE_TOL_VOX = 4.0  # learned check: best learned peak within this many low-mag voxels of the placed box


def learned_check(model: PairModel, low2d: NDArray, high: NDArray, scale_zyx, prior: dict, flip,
                  matrix: NDArray, angle_halfwidth: float = 3.0, angle_step: float = 0.5,
                  highpass_sigma: float = 10.0, tol: float = AGREE_TOL_VOX, device: str = "cpu") -> dict:
    """Does the learned model, on its own, put this tomogram where the fit did?

    low2d: low-mag projection (channels.project of the fit's slab). The learned map is built with
    the fit's angles (prior angle +- angle_halfwidth), flip and prior scale; its best peak is
    compared with the placed box centre (matrix applied to the high-mag centre), in low-mag (y, x).
    Returns peak, placed centre, distance (voxels), agree (distance <= tol) and the learned margin
    (z-score gap from the best peak to the best one outside its footprint).
    """
    from hackathon_alignment.align import downsample
    from hackathon_alignment.channels import project, zscore_map

    angles = prior["angle"] + np.arange(-angle_halfwidth, angle_halfwidth + 1e-9, angle_step)
    t2d = project(downsample(high, np.broadcast_to(np.asarray(scale_zyx, float), (3,)) * prior["rel_scale"]))
    t2l = t2d[::int(flip[1]), ::int(flip[2])]  # diag(flip) about the template centre
    lmap, r = learned_score_map(model, prep(low2d, highpass_sigma), prep(t2l, highpass_sigma), angles, device)
    z = np.where(np.isfinite(lmap), zscore_map(lmap), -np.inf)
    peaks = []
    for _ in range(2):
        iy, ix = np.unravel_index(int(np.argmax(z)), z.shape)
        peaks.append((np.array([iy + r, ix + r], float), float(z[iy, ix])))
        z[max(0, iy - r):iy + r + 1, max(0, ix - r):ix + r + 1] = -np.inf
    c = (np.asarray(high.shape, float) - 1) / 2
    placed = (np.asarray(matrix, float) @ np.r_[c, 1.0])[1:3]
    dist = float(np.hypot(*(peaks[0][0] - placed)))
    return {"learned_peak_yx": peaks[0][0].tolist(), "placed_yx": placed.tolist(), "dist_vox": dist,
            "agree": bool(dist <= tol), "learned_margin_z": peaks[0][1] - peaks[1][1], "tol_vox": tol}


def apply_learned_check(label: str, check: dict | None) -> str:
    """A reliable fit the learned model disagrees with becomes uncertain; nothing else changes."""
    return "uncertain" if label == "reliable" and check is not None and not check["agree"] else label
