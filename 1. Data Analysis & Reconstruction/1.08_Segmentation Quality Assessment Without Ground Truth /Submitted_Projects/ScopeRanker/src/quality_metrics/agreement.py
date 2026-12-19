"""Prediction-to-prediction agreement. These are NOT accuracy against ground truth."""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
from .structural import boundary_of

NAN = float("nan")


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


def iou(a, b):
    u = (a | b).sum()
    return 1.0 if u == 0 else float((a & b).sum() / u)


def pairwise_matrix(masks: dict, fn=dice):
    names = list(masks)
    M = np.eye(len(names))
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            M[i, j] = M[j, i] = fn(masks[names[i]], masks[names[j]])
    return names, M


def agreement_metrics(masks: dict) -> dict:
    names = list(masks)
    empty = {"consensus_dice": NAN, "mean_pairwise_dice": NAN, "boundary_disagreement": NAN}
    if len(names) < 2:
        return {n: dict(empty) for n in names}
    bnd = {n: boundary_of(masks[n]) for n in names}
    dts = {n: (ndi.distance_transform_edt(~bnd[n]) if bnd[n].any() else None) for n in names}
    res = {}
    for n in names:
        others = [o for o in names if o != n]
        votes = sum(masks[o].astype(np.int16) for o in others)
        consensus = votes * 2 >= len(others)
        d = [dice(masks[n], masks[o]) for o in others]
        sd = []
        for o in others:
            if bnd[n].any() and dts[o] is not None and bnd[o].any() and dts[n] is not None:
                sd.append(0.5 * (dts[o][bnd[n]].mean() + dts[n][bnd[o]].mean()))
        res[n] = {"consensus_dice": dice(masks[n], consensus), "mean_pairwise_dice": float(np.mean(d)),
                  "boundary_disagreement": float(np.mean(sd)) if sd else NAN}
    return res
