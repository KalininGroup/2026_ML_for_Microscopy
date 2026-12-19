"""Shared helpers for the 1.22 workflow (polymer, wire; brass scripts are standalone)."""
import json, glob, os, numpy as np, tifffile as tf
from scipy.ndimage import gaussian_filter

ROOT = "1p22/data/"


def find(pattern):
    r = sorted(set(os.path.normpath(p) for p in glob.glob(ROOT + "**/" + pattern, recursive=True)))
    assert len(r) == 1, (pattern, r)
    return r[0]


def load(pattern):
    p = find(pattern)
    a = tf.imread(p).astype(float)
    j = {}
    jp = p[:-4] + ".json"
    if os.path.exists(jp): j = json.load(open(jp))
    return a, j


def region(j):
    r = j.get("region_info") or {}
    return {k: r.get(k) for k in ("regionWidth", "regionHeight", "regionXOrigin", "regionYOrigin", "rotationAngle")}


def hpn(a, s):
    m = np.isfinite(a); f = np.where(m, a, 0.0)
    return np.where(m, f - gaussian_filter(f, s) / np.maximum(gaussian_filter(m.astype(float), s), 1e-6), np.nan)


def ncc(a, b, m):
    a, b = a[m], b[m]; a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))
