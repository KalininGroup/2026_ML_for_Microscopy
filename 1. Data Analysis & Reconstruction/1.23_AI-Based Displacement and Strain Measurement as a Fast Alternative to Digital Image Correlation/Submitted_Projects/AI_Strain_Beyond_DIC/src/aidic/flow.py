"""Optical-flow baselines.  All return a dense (2,H,W) float32 displacement u,v on the reference
grid (I_def(x + u) = I_ref(x)) and the wall-clock time in seconds."""
from __future__ import annotations

import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def _u8(a):
    a = np.asarray(a, np.float32)
    if a.max() <= 1.5:
        a = a * 255
    return np.clip(a, 0, 255).astype(np.uint8)


def farneback(ref, deff, pyr_levels=4, winsize=21, iters=5):
    a, b = _u8(ref), _u8(deff)
    t0 = time.perf_counter()
    f = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, pyr_levels, winsize, iters, 7, 1.5,
                                     cv2.OPTFLOW_FARNEBACK_GAUSSIAN)
    return f.transpose(2, 0, 1).astype(np.float32), time.perf_counter() - t0


def dis(ref, deff, preset=cv2.DISOPTICAL_FLOW_PRESET_MEDIUM):
    """OpenCV DIS (Kroeger 2016), MEDIUM preset with denser patches for sub-pixel work."""
    a, b = _u8(ref), _u8(deff)
    t0 = time.perf_counter()
    d = cv2.DISOpticalFlow_create(preset)
    d.setPatchSize(12)
    d.setPatchStride(3)
    d.setVariationalRefinementIterations(10)
    f = d.calc(a, b, None)
    return f.transpose(2, 0, 1).astype(np.float32), time.perf_counter() - t0


class RAFT:
    """torchvision RAFT (Teed & Deng 2020), pretrained on FlyingChairs/Things/Sintel/KITTI/HD1K.
    Applied on overlapping tiles so that full SEM frames fit in 12 GB."""

    def __init__(self, large=True, device="cuda", iters=12):
        from torchvision.models.optical_flow import (Raft_Large_Weights, Raft_Small_Weights,
                                                     raft_large, raft_small)
        if large:
            self.model = raft_large(weights=Raft_Large_Weights.DEFAULT)
        else:
            self.model = raft_small(weights=Raft_Small_Weights.DEFAULT)
        self.model = self.model.eval().to(device)
        self.device, self.iters = device, iters

    @torch.no_grad()
    def _run(self, a, b):
        # inputs (1,1,h,w) in [0,1] -> RGB in [-1,1]
        a = (a * 2 - 1).repeat(1, 3, 1, 1)
        b = (b * 2 - 1).repeat(1, 3, 1, 1)
        h, w = a.shape[-2:]
        ph, pw = (-h) % 8, (-w) % 8
        a = F.pad(a, (0, pw, 0, ph), mode="replicate")
        b = F.pad(b, (0, pw, 0, ph), mode="replicate")
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
            out = self.model(a, b, num_flow_updates=self.iters)[-1]
        return out[..., :h, :w].float()

    @torch.no_grad()
    def __call__(self, ref, deff, tile=768, overlap=96):
        a = torch.as_tensor(np.asarray(ref, np.float32), device=self.device)
        b = torch.as_tensor(np.asarray(deff, np.float32), device=self.device)
        if a.max() > 1.5:
            a, b = a / 255, b / 255
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        H, W = a.shape
        if H <= tile and W <= tile:
            flow = self._run(a[None, None], b[None, None])[0]
        else:  # tiles with context margin, keep the centre only (no seams)
            m = overlap
            flow = torch.zeros(2, H, W, device=self.device)
            core = tile - 2 * m
            for y0 in range(0, H, core):
                for x0 in range(0, W, core):
                    y1, x1 = min(y0 + core, H), min(x0 + core, W)
                    ya, xa = max(0, y0 - m), max(0, x0 - m)
                    yb, xb = min(H, y1 + m), min(W, x1 + m)
                    f = self._run(a[None, None, ya:yb, xa:xb], b[None, None, ya:yb, xa:xb])[0]
                    flow[:, y0:y1, x0:x1] = f[:, y0 - ya:y1 - ya, x0 - xa:x1 - xa]
        if self.device == "cuda":
            torch.cuda.synchronize()
        return flow.cpu().numpy(), time.perf_counter() - t0
