"""Method registry for the segmentation track. Each method maps a context to a label image (0 = unassigned).
Context keys: img (Forward, nm), fused (R2 of the pair), feat / feat_fused (DINOv2 maps), fm (FeatureModel fitted on development data),
sam (Sam instance or None), recon (dict of reconstructions), unet (S7 net), params (frozen or grid values).
Learning category per method (see LABEL_FREE_PROTOCOL / segmentation_track.yaml):
  S0, v1-v3 training-free classical | S1, S2 unsupervised (fitted per image) | S3, S4 self-supervised pretrained features (no labels),
  PCA/k-means fitted on development data | S5, v4, v5 pretrained WITH mask annotations (not label-free) | S6 mixed |
  S7 synthetic-supervised (generated masks only)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import sobel
from skimage.measure import label as cc_label
from skimage.segmentation import watershed

from . import segmenters as S
from ..segmentation.watershed_methods import _remove_small_labels
from ..segmentation.evaluation import candidate_region_statistics

CATEGORY = {
    "S0": "training-free classical (frozen v0)", "S1": "unsupervised (k-means, per image)", "S2": "unsupervised (GMM, per image)",
    "S3": "self-supervised pretrained features (DINOv2) + clustering fitted on development data",
    "S4": "self-supervised pretrained features (DINOv2) + classical watershed", "S5": "pretrained with mask annotations (SAM 2.1), prompted by v0",
    "S6": "hybrid (components as stated)", "S7": "synthetic-supervised U-Net (generated masks only)",
    "v1": "training-free classical (v0 + test-time augmentation)", "v2": "training-free classical on fused Forward/Backward input",
    "v3": "training-free classical + relative size prior", "v4": "v3 + SAM 2.1 (mask-annotation pretrained)", "v5": "v4 + DINOv2 feature gradient",
}


def s4_relief_ws(img, fgrad, w):
    smooth, fg, mk = S.v0_parts(img)
    rel = sobel(smooth)
    rel = rel / (np.percentile(rel, 99) + 1e-12) + w * fgrad
    return S.watershed_from_parts(rel, fg, mk), rel


def s7_labels(prob, t_marker=0.3, min_area=16):
    """Synthetic-supervised boundary probability -> regions: markers = components of prob < t_marker; watershed on prob; full coverage."""
    mk = cc_label(prob < t_marker, connectivity=1)
    mk = _remove_small_labels(mk, 8)
    if mk.max() == 0:
        return np.zeros(prob.shape, np.int32)
    lab = watershed(prob, markers=mk).astype(np.int32)
    return candidate_region_statistics(_remove_small_labels(lab, min_area), very_small_area=16)[1]


def run_method(name, ctx):
    p = ctx.get("params", {})
    img = ctx["img"]
    if name == "S0":
        return S.s0_v0(img)
    if name == "S1":
        return S.s1_kmeans(img, k=p.get("S1_k", 4), extra=ctx.get("extra"))
    if name == "S2":
        return S.s2_gmm(img, k=p.get("S2_k", 4), extra=ctx.get("extra"))
    if name == "S3":
        return S.components(ctx["fm"].clusters(ctx["feat"], p.get("S3_k", 6)))
    if name == "S4":
        return s4_relief_ws(img, ctx["fm"].gradient(ctx["feat"]), p["S4_w"])[0]
    if name == "S5":
        sam = ctx["sam"]; sam.embed(img)
        return sam.segment(S.s0_v0(img), mode=p.get("S5_mode", "point"))[0]
    if name == "S7":
        from .nets import boundary_prob
        return s7_labels(boundary_prob(ctx["unet"], img), p.get("S7_t", 0.3))
    if name == "v1":
        return S.v1_tta(img)
    if name == "v2":
        base = S.v1_tta if p.get("keep_tta", False) else S.s0_v0
        return base(ctx["fused"])
    if name == "v3":
        base = run_method("v2", ctx)
        return S.v3_size_prior(ctx["fused"], p["v3_f"], base=base)
    if name == "v4":
        sam = ctx["sam"]; sam.embed(ctx["fused"])
        lab = sam.segment(run_method("v3", ctx), mode=p.get("S5_mode", "point"))[0]
        smooth, _, _ = S.v0_parts(ctx["fused"])
        return S.merge_small(lab, sobel(smooth), p["v3_f"])
    if name == "v5":
        # v4 with the v3 regions recomputed on the DINOv2-augmented relief (S4 weight) before prompting SAM
        base, rel = s4_relief_ws(ctx["fused"], ctx["fm"].gradient(ctx["feat_fused"]), p["S4_w"])
        v3 = S.merge_small(base, rel, p["v3_f"])
        sam = ctx["sam"]; sam.embed(ctx["fused"])
        lab = sam.segment(v3, mode=p.get("S5_mode", "point"))[0]
        return S.merge_small(lab, rel, p["v3_f"])
    if name.startswith("S6"):
        return run_hybrid(ctx)
    raise KeyError(name)


def run_hybrid(ctx):
    """S6 candidates (one is selected on synthetic development seeds; components and their supervision stated):
      a  k-means (S1, unsupervised) on the selected reconstruction (R2 training-free, or R4/R5 self-supervised)
      b  k-means on hand-crafted pixel features + DINOv2 PCA features (self-supervised backbone, PCA fitted on development data)
      c  k-means region markers + watershed on the v0 relief of the selected reconstruction, full coverage (no Otsu foreground)"""
    p = ctx["params"]
    src = ctx["recon"][p.get("S6_recon", "R0")]
    var = p["S6_variant"]
    if var == "a":
        return S.s1_kmeans(src, k=p.get("S1_k", 4))
    if var == "b":
        from sklearn.cluster import KMeans
        dense = ctx["fm"].dense(ctx["feat_fused"] if p.get("S6_recon", "R0") != "R0" else ctx["feat"])
        F = np.concatenate([S.pixel_features(src), dense * p.get("S6_feat_weight", 0.5)], -1).reshape(-1, 4 + dense.shape[-1])
        X = (F - F.mean(0)) / (F.std(0) + 1e-9)
        X[:, 4:] *= p.get("S6_feat_weight", 0.5)
        km = KMeans(n_clusters=p.get("S1_k", 4), n_init=4, random_state=0).fit(X)
        return S.components(km.labels_.reshape(src.shape))
    if var == "c":
        mk = S.s1_kmeans(src, k=p.get("S1_k", 4))
        smooth, _, _ = S.v0_parts(src)
        lab = watershed(sobel(smooth), markers=mk).astype(np.int32)
        return candidate_region_statistics(_remove_small_labels(lab, 16), very_small_area=16)[1]
    raise KeyError(var)
