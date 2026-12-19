"""Random training patches: sampling, geometry, normalisation and intensity jitter.

Every sample is a pure function of (seed, global sample index): it gets its own
numpy Generator seeded from both. The data stream is therefore the same for any
loader, any number of threads or worker processes, and across a resume.

Order inside one sample (fixed):
 1. region uniform over the training regions, view uniform over the four views
 2. scale s ~ U(0.8, 1.25); crop side round(patch / s); crop position uniform
 3. normalisation window: a 1024 x 1024 window of the same image that contains the
    crop, position uniform among such windows (the whole image if it is <= 1024)
 4. crop -> resize to patch (image bilinear, target nearest-exact, which uses the
    same pixel-centre convention as bilinear) -> flips -> rot90
 5. gamma on [0, 1] intensities (p 0.3), then z-score with the window statistics,
    then contrast x c and brightness + b (always), Gaussian blur (p 0.2), additive
    Gaussian noise (p 0.15). Nothing re-normalises afterwards, so the jitter stays.
The target map carries the ignore band (value 2), computed once at full resolution
before any of this, through exactly the same crop, resize, flips and rotation.
"""

from __future__ import annotations

import random
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .common import VIEWS, zscore_stats


def crop_resize_orient(arr, top, left, side, patch, interp, flip_lr, flip_ud, k):
    """Crop side x side at (top, left), resize to patch x patch, flip, rotate by k*90 deg."""
    a = arr[top : top + side, left : left + side]
    if side != patch:
        a = cv2.resize(np.ascontiguousarray(a), (patch, patch), interpolation=interp)
    if flip_lr:
        a = a[:, ::-1]
    if flip_ud:
        a = a[::-1]
    if k:
        a = np.rot90(a, k)
    return np.ascontiguousarray(a)


class PatchSource:
    """Holds the training arrays in memory and produces augmented patches.

    images:  {(roi, view): uint8 H x W}
    targets: {roi: uint8 H x W with 0 background, 1 carbide, 2 ignore}
    """

    def __init__(self, images, targets, rois, settings, seed, *, augment_intensity=True,
                 image_interp=cv2.INTER_LINEAR, target_interp=cv2.INTER_NEAREST_EXACT):
        self.images, self.targets, self.rois = images, targets, list(rois)
        self.s, self.seed = dict(settings), int(seed)
        self.augment_intensity = augment_intensity
        self.image_interp, self.target_interp = image_interp, target_interp
        for roi in self.rois:
            for view in VIEWS:
                if images[(roi, view)].shape != targets[roi].shape:
                    raise ValueError(f"{roi} {view}: image and label frames differ")
                if images[(roi, view)].dtype != np.uint8:
                    raise ValueError(f"{roi} {view}: expected uint8 image")

    def params(self, idx: int) -> dict:
        s, P = self.s, self.s["patch"]
        rng = np.random.default_rng([self.seed, int(idx)])
        p = {"rng": rng}
        p["roi"] = self.rois[int(rng.integers(len(self.rois)))]
        p["view"] = VIEWS[int(rng.integers(len(VIEWS)))]
        H, W = self.targets[p["roi"]].shape
        p["scale"] = float(rng.uniform(s["scale_min"], s["scale_max"]))
        side = min(int(round(P / p["scale"])), H, W)
        p["side"] = side
        p["top"] = int(rng.integers(0, H - side + 1))
        p["left"] = int(rng.integers(0, W - side + 1))
        wh, ww = min(s["norm_window"], H), min(s["norm_window"], W)
        p["win"] = (
            int(rng.integers(max(0, p["top"] + side - wh), min(p["top"], H - wh) + 1)),
            int(rng.integers(max(0, p["left"] + side - ww), min(p["left"], W - ww) + 1)),
            wh,
            ww,
        )
        p["flip_lr"] = bool(rng.random() < s["flip_lr_p"])
        p["flip_ud"] = bool(rng.random() < s["flip_ud_p"])
        p["k"] = int(rng.integers(4))
        p["gamma_on"] = bool(rng.random() < s["gamma_p"])
        p["gamma"] = float(rng.uniform(s["gamma_min"], s["gamma_max"]))
        p["contrast"] = float(rng.uniform(s["contrast_min"], s["contrast_max"]))
        p["brightness"] = float(rng.uniform(-s["brightness_abs"], s["brightness_abs"]))
        p["blur_on"] = bool(rng.random() < s["blur_p"])
        p["blur_sigma"] = float(rng.uniform(s["blur_sigma_min"], s["blur_sigma_max"]))
        p["noise_on"] = bool(rng.random() < s["noise_p"])
        p["noise_sigma"] = float(rng.uniform(0.0, s["noise_sigma_max"]))
        return p

    def sample(self, idx: int):
        p = self.params(idx)
        P = self.s["patch"]
        img = self.images[(p["roi"], p["view"])]
        tgt = self.targets[p["roi"]]
        geo = (p["top"], p["left"], p["side"], P)
        orient = (p["flip_lr"], p["flip_ud"], p["k"])
        x = crop_resize_orient(img[p["top"] : p["top"] + p["side"], p["left"] : p["left"] + p["side"]]
                               .astype(np.float32) / 255.0, 0, 0, p["side"], P,
                               self.image_interp, *orient)
        y = crop_resize_orient(tgt, *geo, self.target_interp, *orient)
        if self.augment_intensity:
            wt, wl, wh, ww = p["win"]
            mean, std = zscore_stats(img[wt : wt + wh, wl : wl + ww], self.s["std_epsilon"])
            if p["gamma_on"]:
                x = np.clip(x, 0.0, 1.0) ** p["gamma"]
            x = (x - mean) / std
            x = x * p["contrast"] + p["brightness"]
            if p["blur_on"]:
                x = cv2.GaussianBlur(np.ascontiguousarray(x), (0, 0), p["blur_sigma"])
            if p["noise_on"]:
                x = x + p["rng"].standard_normal(x.shape, dtype=np.float32) * np.float32(p["noise_sigma"])
        return np.ascontiguousarray(x, np.float32), y

    def batch(self, step: int, batch: int):
        """Batch `step` holds samples step*batch ... step*batch + batch - 1."""
        xs, ys = zip(*(self.sample(step * batch + j) for j in range(batch)))
        return np.stack(xs)[:, None], np.stack(ys)[:, None]


# ------------------------------------------------------------- batch streams


def stream_sync(source, batch, start, stop):
    for step in range(start, stop):
        yield step, *source.batch(step, batch)


def stream_threads(source, batch, start, stop, threads, depth=None):
    """Batches built ahead by a thread pool (numpy and OpenCV release the GIL), in order."""
    depth = depth or 2 * threads
    with ThreadPoolExecutor(max_workers=threads, thread_name_prefix="patches") as pool:
        pending = deque()
        nxt = start
        while nxt < stop and len(pending) < depth:
            pending.append((nxt, pool.submit(source.batch, nxt, batch)))
            nxt += 1
        while pending:
            step, fut = pending.popleft()
            if nxt < stop:
                pending.append((nxt, pool.submit(source.batch, nxt, batch)))
                nxt += 1
            yield step, *fut.result()


class _BatchDataset:
    """Map-style dataset whose item i is the whole batch for step i (for DataLoader workers)."""

    def __init__(self, source, batch):
        self.source, self.batch = source, batch

    def __getitem__(self, step):
        return (step, *self.source.batch(int(step), self.batch))


def _worker_init(worker_id):
    import torch

    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def stream_workers(source, batch, start, stop, workers, seed):
    import torch

    g = torch.Generator()
    g.manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        _BatchDataset(source, batch), batch_size=None, sampler=range(start, stop),
        num_workers=workers, persistent_workers=False, prefetch_factor=4,
        worker_init_fn=_worker_init, generator=g,
    )
    for step, x, y in loader:
        yield int(step), np.asarray(x), np.asarray(y)


def make_stream(source, batch, start, stop, loader="threads", workers=4, seed=0):
    if loader == "sync" or workers == 0:
        return stream_sync(source, batch, start, stop)
    if loader == "threads":
        return stream_threads(source, batch, start, stop, workers)
    if loader == "workers":
        return stream_workers(source, batch, start, stop, workers, seed)
    raise ValueError(f"unknown loader {loader!r}")
