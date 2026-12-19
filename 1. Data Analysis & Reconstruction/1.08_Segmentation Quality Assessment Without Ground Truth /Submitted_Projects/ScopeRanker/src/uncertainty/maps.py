"""Uncertainty and disagreement maps. Uncertainty highlights where to look; it does not prove an error."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from ..quality_metrics.structural import boundary_of


def disagreement_map(masks: dict):
    """4*p*(1-p) where p is the fraction of variants labelling a voxel foreground: 0 = unanimous, 1 = 50/50."""
    p = np.mean([m.astype(np.float32) for m in masks.values()], axis=0)
    return (4 * p * (1 - p)).astype(np.float32)


def local_instability(dmap, size=5):
    return ndi.uniform_filter(dmap, size).astype(np.float32)


def deviation_map(mask, others: list):
    if not others:
        return np.zeros(mask.shape, bool)
    votes = sum(o.astype(np.int16) for o in others)
    return mask != (votes * 2 >= len(others))


def boundary_support_map(mask, grad):
    """Boundary voxels sitting on weak image gradient (below the image median): single-variant fallback."""
    return boundary_of(mask) & (grad < np.median(grad))


def uncertainty_regions(umap, thr=0.3, min_size=10):
    """Connected regions of high local instability, ranked for manual inspection."""
    lab, n = ndi.label(umap > thr)
    if n == 0:
        return pd.DataFrame(columns=["region_id", "size", "mean_uncertainty", "max_uncertainty", "centroid", "inspect_score"])
    idx = np.arange(1, n + 1)
    size = ndi.sum(np.ones_like(umap), lab, idx)
    mean = ndi.mean(umap, lab, idx)
    mx = ndi.maximum(umap, lab, idx)
    cen = ndi.center_of_mass(np.ones_like(umap), lab, idx)
    df = pd.DataFrame({"region_id": idx, "size": size.astype(int), "mean_uncertainty": mean,
                       "max_uncertainty": mx, "centroid": [tuple(round(c, 1) for c in x) for x in cen]})
    df = df[df["size"] >= min_size]
    df["inspect_score"] = df["size"] * df["mean_uncertainty"]
    return df.sort_values("inspect_score", ascending=False).reset_index(drop=True)


def categorise(df: pd.DataFrame) -> pd.Series:
    """Rule-based triage labels from 0-100 group scores (50 = dataset median). Heuristic, documented in methodology."""
    def f(r):
        a, b, s = r.get("g_agreement"), r.get("g_boundary"), r.get("g_structure")
        if pd.isna(a):
            return "no_ensemble_available"
        support = np.nanmean([x for x in (b, s) if not pd.isna(x)]) if not (pd.isna(b) and pd.isna(s)) else np.nan
        if a >= 60 and not pd.isna(support) and support < 40:
            return "high_agreement_suspicious"
        if a >= 60:
            return "high_agreement_supported"
        if a < 40:
            return "low_agreement_high_uncertainty"
        return "intermediate"
    return df.apply(f, axis=1)
