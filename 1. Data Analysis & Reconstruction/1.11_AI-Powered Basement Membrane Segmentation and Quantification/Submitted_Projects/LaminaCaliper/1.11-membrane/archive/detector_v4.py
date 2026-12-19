"""Detector v4 = v3 (12 local features) + 10 context features (1-3 um), same models,
same threshold rule A, same pass rule; two gates on the TRAIN leave-one-image-out result:
pooled false share <= 50% AND detected band area <= 5% of the image.

Usage:  python detector_v4.py ctx      # context features (+ best direction) for TRAIN and synthetic v2
        python detector_v4.py phase1   # leave-one-image-out CV on TRAIN, gates, freeze
        python detector_v4.py phase2   # sanity check on synthetic v2 (not evidence)
        python detector_v4.py phase3   # ONCE on TEST, only if both gates passed

Context features are computed on a 4x-binned copy of the 5.51 nm image (22 nm pixels):
half-disks on each side of the line, along the normal of the best two-line direction,
excluding the central 200 nm. sigma = pixel noise of the 5.51 nm image (noise_px).
'Bright side' = the side with the higher mean at 2 um.
  13 ctx_bright_mean_sigma   mean of the brighter side (2 um), in sigma above the image median
  14 ctx_dark_mean_sigma     mean of the darker side (2 um), same units
  15 ctx_contrast_sigma      13 - 14
  16 air_frac_1um/2um/3um    share of the bright side that is > median + 2 sigma AND has a
                             200 nm-window SD < 1 sigma (binned image)
  17 rbc_frac_dark           share of the dark side (2 um) in red-cell-like pixels: < median - 1 sigma
                             AND 200 nm-window SD < 1 sigma, in a connected region > 1 um^2
                             (changed from region-level SD, which was 0 on every TRAIN image)
  18 dist_bright_region_nm   distance to the nearest connected region > median + 2 sigma
                             and > 1 um^2, capped at 3000
  19 tex_ratio_bright_dark   SD of the bright side / SD of the dark side (2 um)
  20 air_growth_3_over_1     (air 3 um + 0.01) / (air 1 um + 0.01)
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from skimage.morphology import disk

import detector_v3 as d3
from detector import score_points
from separation import noise_px
from profile_check import OUT

CTX = ["ctx_bright_mean_sigma", "ctx_dark_mean_sigma", "ctx_contrast_sigma", "air_frac_1um",
       "air_frac_2um", "air_frac_3um", "rbc_frac_dark", "dist_bright_region_nm",
       "tex_ratio_bright_dark", "air_growth_3_over_1"]
FEATURES = d3.FEATURES + CTX
AREA_MAX = 0.05
GATE_FALSE = 0.50
BIN = 4
SYN = "synth_v2_5.51"
d3.FEATURES = FEATURES          # models and prob_map in detector_v3 read this list


def best_direction(img, px, sig):
    H, W = img.shape
    m = int(np.ceil(d3.HALF_NM / px)) + 1
    rr, cc = np.mgrid[m:H - m, m:W - m]
    _, _, bd = score_points(img, px, sig, rr.ravel().astype(float), cc.ravel().astype(float))
    D = np.zeros((H, W), np.int8); D[m:H - m, m:W - m] = bd.reshape(rr.shape)
    return D


def halfdisk(R_px, a, excl_px):
    y, x = np.mgrid[-R_px:R_px + 1, -R_px:R_px + 1]
    proj = y * np.sin(a) + x * np.cos(a)
    return ((np.hypot(y, x) <= R_px) & (proj > excl_px)).astype(np.float32)


def corr(f, K):        # value at p = sum_q K[q] f(p + q)
    return fftconvolve(f, K[::-1, ::-1], mode="same")


def context_maps(img, px, sig):
    H, W = img.shape
    Hb, Wb = H // BIN, W // BIN
    B = img[:Hb * BIN, :Wb * BIN].reshape(Hb, BIN, Wb, BIN).mean((1, 3)).astype(np.float64)
    pb = px * BIN
    med = np.median(img)
    win = int(round(200 / pb)) | 1
    mu = ndi.uniform_filter(B, win); sd = np.sqrt(np.clip(ndi.uniform_filter(B * B, win) - mu * mu, 0, None))
    air = ((B > med + 2 * sig) & (sd < sig)).astype(np.float64)
    um2 = 1e6 / pb ** 2
    # red-cell-like: dark (< median - 1 sigma) AND locally smooth (200 nm SD < 1 sigma), in a
    # connected region > 1 um^2. (Region-level SD as first specified gives 0 everywhere on TRAIN:
    # the dark pixels merge into one region covering ~46% of image 28 with SD 39.)
    dark = (B < med - sig) & (sd < sig)
    lab, n = ndi.label(dark)
    if n:
        area = ndi.sum(dark, lab, np.arange(1, n + 1))
        rbc = np.r_[False, area > um2][lab].astype(np.float64)
    else:
        rbc = np.zeros_like(B)
    bright = B > med + 2 * sig
    labb, nb = ndi.label(bright)
    if nb:
        big = np.r_[False, ndi.sum(bright, labb, np.arange(1, nb + 1)) > um2][labb]
        dist = np.minimum(ndi.distance_transform_edt(~big) * pb, 3000) if big.any() else np.full_like(B, 3000)
    else:
        dist = np.full_like(B, 3000)
    ones = np.ones_like(B)
    ex = 100 / pb
    out = {k: np.zeros((d3.N_DIR, Hb, Wb), np.float32) for k in CTX if k != "dist_bright_region_nm"}
    for k, a in enumerate(np.arange(d3.N_DIR) * np.pi / d3.N_DIR):
        side = {}
        for R in (1000, 2000, 3000):
            K = halfdisk(int(round(R / pb)), a, ex)
            for sgn, KK in (("+", K), ("-", K[::-1, ::-1])):
                cnt = np.maximum(corr(ones, KK), 1)
                side[(R, sgn, "air")] = corr(air, KK) / cnt
                if R == 2000:
                    m1 = corr(B, KK) / cnt; m2 = corr(B * B, KK) / cnt
                    side[(sgn, "mean")] = m1
                    side[(sgn, "sd")] = np.sqrt(np.clip(m2 - m1 * m1, 0, None))
                    side[(sgn, "rbc")] = corr(rbc, KK) / cnt
        plus_bright = side[("+", "mean")] >= side[("-", "mean")]
        pick = lambda key_b, key_d: (np.where(plus_bright, side[key_b("+")], side[key_b("-")]),
                                     np.where(plus_bright, side[key_d("-")], side[key_d("+")]))
        mb, md = pick(lambda s_: (s_, "mean"), lambda s_: (s_, "mean"))
        sb, sdk = pick(lambda s_: (s_, "sd"), lambda s_: (s_, "sd"))
        _, rd = pick(lambda s_: (s_, "rbc"), lambda s_: (s_, "rbc"))
        a1, _ = pick(lambda s_: (1000, s_, "air"), lambda s_: (1000, s_, "air"))
        a2, _ = pick(lambda s_: (2000, s_, "air"), lambda s_: (2000, s_, "air"))
        a3, _ = pick(lambda s_: (3000, s_, "air"), lambda s_: (3000, s_, "air"))
        out["ctx_bright_mean_sigma"][k] = (mb - med) / sig
        out["ctx_dark_mean_sigma"][k] = (md - med) / sig
        out["ctx_contrast_sigma"][k] = (mb - md) / sig
        out["air_frac_1um"][k], out["air_frac_2um"][k], out["air_frac_3um"][k] = a1, a2, a3
        out["rbc_frac_dark"][k] = rd
        out["tex_ratio_bright_dark"][k] = sb / np.maximum(sdk, 1e-3)
        out["air_growth_3_over_1"][k] = (a3 + 0.01) / (a1 + 0.01)
    return out, dist


def ctx_features(name, img, px):
    fn = d3.CACHE / f"{name.replace(' ', '_')}_ctx.npz"
    if fn.exists():
        z = np.load(fn)
        return z["C"].astype(np.float32), float(z["t"])
    t0 = time.time()
    sig = noise_px(img)
    D = best_direction(img, px, sig)
    maps, dist = context_maps(img, px, sig)
    H, W = img.shape
    rb = np.minimum(np.arange(H) // BIN, maps[CTX[0]].shape[1] - 1)
    cb = np.minimum(np.arange(W) // BIN, maps[CTX[0]].shape[2] - 1)
    RB, CB = np.meshgrid(rb, cb, indexing="ij")
    Dc = D.astype(int)
    C = np.empty((len(CTX), H, W), np.float32)
    for i, k in enumerate(CTX):
        C[i] = dist[RB, CB] if k == "dist_bright_region_nm" else maps[k][Dc, RB, CB]
    t = time.time() - t0
    C[CTX.index('tex_ratio_bright_dark')] = np.minimum(C[CTX.index('tex_ratio_bright_dark')], 100)
    C[CTX.index('air_growth_3_over_1')] = np.minimum(C[CTX.index('air_growth_3_over_1')], 100)
    np.savez(fn, C=C.astype(np.float16), t=t)
    return C, t


def all_features(name, img, px):
    F, _, t1 = d3.get_features(name, img, px)
    C, t2 = ctx_features(name, img, px)
    F = np.concatenate([F, C])
    F[:, ~np.all(np.isfinite(F[:12]), 0)] = np.nan
    return F, t1 + t2


def load_syn():
    img = np.load(OUT / "synth_image_v2_5.51.npy").astype(np.float32)
    return img, 5.51


def area_comp(sk, band):
    return float(band.mean()), int(d3.ndi.label(sk, structure=np.ones((3, 3)))[1])


# ---------------------------------------------------------------- commands
def cmd_ctx():
    for name in d3.TRAIN:
        img5, _, px5, _ = d3.load_case(name)
        _, t = ctx_features(name, img5, px5)
        print(f"{name}: context features {t:.0f} s")
    img, px = load_syn()
    _, _, t1 = d3.get_features(SYN, img, px)
    _, t2 = ctx_features(SYN, img, px)
    print(f"synthetic v2 {img.shape}: local {t1:.0f} s, context {t2:.0f} s")


def cmd_phase1():
    t0 = time.time()
    D = pd.read_csv(OUT / "detector_features_train.csv")        # same points as v3
    parts = []
    for name in d3.TRAIN:
        img5, _, px5, _ = d3.load_case(name)
        C, _ = ctx_features(name, img5, px5)
        sub = D[D.image == name]
        X = C[:, sub.row.values, sub.col.values].T
        parts.append(pd.DataFrame(X, columns=CTX, index=sub.index))
    D = pd.concat([D, pd.concat(parts)], axis=1)
    D.to_csv(OUT / "detector_v4_features_train.csv", index=False)
    print(f"training points: {int((D.label == 1).sum())} positive, {int((D.label == 0).sum())} negative")
    trade = []
    for held in d3.TRAIN:
        tr = D[D.image != held]
        X, y = tr[FEATURES].values, tr.label.values
        img5, mask5, px5, _ = d3.load_case(held)
        F, _ = all_features(held, img5, px5)
        ceil = d3.ceiling_for(held, mask5, px5)
        for mname, M in (("logistic", d3.Logistic().fit(X, y)), ("tree", d3.Tree().fit(X, y))):
            p = d3.prob_map(M, F)
            for thr in d3.THRESHOLDS:
                sk, band = d3.postprocess(p, F[1], thr, px5)
                m = d3.metrics_real(sk, band, mask5, px5, ceil)
                a, nc = area_comp(sk, band)
                trade.append(dict(stage="train_cv", model=mname, image=held, threshold=thr,
                                  area_share=a, components=nc, **m))
    T = pd.DataFrame(trade)
    G = T.groupby(["model", "threshold"]).agg(found=("found", "mean"), false_um=("false_um", "sum"),
                                               total_um=("total_um", "sum"), dice=("dice", "mean"),
                                               dice_frac=("dice_frac", "mean"), area_share=("area_share", "mean"),
                                               components=("components", "sum")).reset_index()
    G["false_share"] = G.false_um / G.total_um.replace(0, np.nan)
    G["image"] = "pooled"; G["stage"] = "train_cv"
    pd.concat([T, G], ignore_index=True).to_csv(OUT / "detector_v4_tradeoff.csv", index=False)
    ok = G[(G.false_share <= d3.FALSE_MAX) & G.total_um.gt(0)]
    if len(ok):
        ch = ok.sort_values("dice_frac", ascending=False).iloc[0]; how = "best Dice/ceiling with false <= 30%"
    else:
        ok2 = G[G.found >= d3.FOUND_MIN]
        ch = (ok2 if len(ok2) else G).sort_values("false_share").iloc[0]
        how = "no threshold reached false <= 30%; lowest false share with found >= 50%"
    X, y = D[FEATURES].values, D.label.values
    LR, TR = d3.Logistic().fit(X, y), d3.Tree().fit(X, y)
    gate_false = ch.false_share <= GATE_FALSE
    gate_area = ch.area_share <= AREA_MAX
    frozen = dict(train=d3.TRAIN, test=d3.TEST, features=FEATURES, model=ch.model, threshold=float(ch.threshold),
                  threshold_rule=how, cv=dict(found=float(ch.found), false_share=float(ch.false_share),
                                              dice_frac=float(ch.dice_frac), area_share=float(ch.area_share),
                                              components=int(ch.components)),
                  gates=dict(false_max=GATE_FALSE, area_max=AREA_MAX, false_ok=bool(gate_false),
                             area_ok=bool(gate_area)),
                  pass_rule=dict(dice_frac_min=d3.PASS_DICE_FRAC, false_max=d3.PASS_FALSE),
                  logistic=dict(mu=LR.mu.tolist(), sd=LR.sd.tolist(), b=LR.b.tolist()), tree=TR.to_json(),
                  frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(frozen, open(OUT / "detector_v4_frozen.json", "w"), indent=1)
    (OUT / "detector_v4_models.txt").write_text(
        "LOGISTIC (standardised features), ordered by |coef|\n" + "\n".join(LR.text())
        + "\n\nTREE depth 4\n" + "\n".join(TR.text()) + "\n")
    print(f"chosen: {ch.model}, threshold {ch.threshold} ({how})")
    print(f"CV found {100*ch.found:.1f}%, false {100*ch.false_share:.1f}%, Dice/ceiling {ch.dice_frac:.2f}, "
          f"area {100*ch.area_share:.1f}%, components {int(ch.components)}")
    lo = G.loc[G.false_share.idxmin()]
    print(f"lowest CV false share at any threshold: {100*lo.false_share:.1f}% ({lo.model} {lo.threshold}, "
          f"found {100*lo.found:.1f}%, area {100*lo.area_share:.1f}%)")
    print("top 5 logistic: " + "; ".join(" ".join(s.split()[:2]) for s in LR.text()[:5]))
    print(f"GATES: false <= 50% {'OK' if gate_false else 'FAIL'}; area <= 5% {'OK' if gate_area else 'FAIL'}")
    print(f"phase 1 run time {time.time()-t0:.0f} s")


def cmd_phase2():
    fz = json.load(open(OUT / "detector_v4_frozen.json"))
    if fz["model"] == "logistic":
        M = d3.Logistic(); M.mu, M.sd, M.b = (np.array(fz["logistic"][k]) for k in ("mu", "sd", "b"))
    else:
        M = d3.Tree()
        conv = lambda n: {"p": n["p"]} if "j" not in n else dict(j=n["j"], q=n["q"], l=conv(n["l"]), r=conv(n["r"]))
        M.root = conv(fz["tree"])
    tr = np.load(OUT / "synth_image_v2_truth.npz")
    Cc, s, S, gaps = tr["centre_xy_nm"], tr["s_nm"], tr["separation_nm"], tr["gaps_s_nm"]
    FIELD = float(tr["field_nm"])
    img, px = load_syn()
    t0 = time.time()
    F, tf = all_features(SYN, img, px)
    p = d3.prob_map(M, F)
    sk, band = d3.postprocess(p, F[1], fz["threshold"], px)
    rr, cc = np.nonzero(sk)
    Dp = np.c_[(cc + 0.5) * px, (rr + 0.5) * px]
    inside = np.all((Cc > 150) & (Cc < FIELD - 150), 1)
    in_gap = np.zeros(len(s), bool)
    for a, b in gaps:
        in_gap |= (s >= a) & (s <= b)
    dist_true = cKDTree(Dp).query(Cc)[0] if len(Dp) else np.full(len(Cc), np.inf)
    found = np.mean(dist_true[inside & ~in_gap] <= d3.FOUND_NM)
    dd = cKDTree(Cc).query(Dp)[0] if len(Dp) else np.zeros(0)
    false = dd > d3.FALSE_NM
    tot = len(Dp) * px
    # attribute false length to distractor type
    from synth_image_v2 import ellipse_r
    near_cell = np.zeros(len(Dp), bool)
    for cx, cy, a, b, th in tr["rbc_big"]:
        r = ellipse_r(Dp, cx, cy, a, b, th)
        near_cell |= np.abs(r - 1) * min(a, b) < 300
    near_pair = np.zeros(len(Dp), bool)
    for cx, cy, th, sp in tr["line_pairs"]:
        dx, dy = Dp[:, 0] - cx, Dp[:, 1] - cy
        al = dx * np.cos(th) + dy * np.sin(th); ac = -dx * np.sin(th) + dy * np.cos(th)
        near_pair |= (np.abs(al) < 1000) & (np.abs(ac) < 300)
    cap_rbc = np.zeros(len(Dp), bool)
    for cx, cy, a, b, th in tr["rbc_cap"]:
        cap_rbc |= np.abs(ellipse_r(Dp, cx, cy, a, b, th) - 1) * min(a, b) < 300
    f_cell = (false & near_cell).sum() * px; f_pair = (false & near_pair & ~near_cell).sum() * px
    f_cap = (false & cap_rbc & ~near_cell & ~near_pair).sum() * px
    f_rest = false.sum() * px - f_cell - f_pair - f_cap
    a_sh, ncomp = area_comp(sk, band)
    cov = [f"{100*np.mean(dist_true[(s >= a) & (s <= b) & inside] <= d3.FOUND_NM):.0f}" for a, b in gaps]
    row = dict(stage="synthetic_v2 (sanity check)", model=fz["model"], image="synth v2 5.51",
               threshold=fz["threshold"], found=found, false_share=false.sum() * px / tot if tot else np.nan,
               false_um=false.sum() * px / 1000, total_um=tot / 1000, area_share=a_sh, components=ncomp,
               false_cell_edge_um=f_cell / 1000, false_line_pairs_um=f_pair / 1000,
               false_capillary_rbc_um=f_cap / 1000, false_other_texture_um=f_rest / 1000,
               gap_cover="/".join(cov), time_s=time.time() - t0 + tf)
    T = pd.read_csv(OUT / "detector_v4_tradeoff.csv")
    T = pd.concat([T[~T.stage.astype(str).str.startswith("synthetic")], pd.DataFrame([row])], ignore_index=True)
    T.to_csv(OUT / "detector_v4_tradeoff.csv", index=False)
    np.savez_compressed(d3.CACHE / "synth_v2_det.npz", sk=sk, band=band, p=p.astype(np.float16))
    print(f"SANITY CHECK (synthetic v2, not evidence): found {100*found:.1f}%, false {100*row['false_share']:.1f}% "
          f"({row['false_um']:.1f} of {row['total_um']:.1f} um), area {100*a_sh:.1f}%, components {ncomp}")
    print(f"  false length by source: big dark cells {f_cell/1000:.1f} um, line pairs {f_pair/1000:.1f} um, "
          f"capillary red cells {f_cap/1000:.1f} um, other texture {f_rest/1000:.1f} um; gaps {row['gap_cover']}")


if __name__ == "__main__":
    d3.init_sep()
    dict(ctx=cmd_ctx, phase1=cmd_phase1, phase2=cmd_phase2)[sys.argv[1]]()
