"""Analyse ONE Nanosurf WaveMode NMA scan (.nhf) and write numbers + figures for an interpreting agent.

    python analysis/analyze_scan.py <scan.nhf> [--out <folder>] [--k K] [--no-backward]

Unlike pipeline.py (built for the 512 x 512 x 612 PS-LDPE scans), everything here is read from the file:
pixel count, samples per force curve, tapping frequency, baseline window, spring constant, sensitivity, resonance.

Steps (same ideas as the PS-LDPE analysis, sizes and windows scaled to the file):
  1. force curves: deflection - free wave, baseline-zeroed, x spring constant; ringing averaged out over one resonance period
  2. per-pixel features: peak force, adhesion, snap time, loading slope k_eff, dissipation E_diss, ringing
  3. cleaning: row leveling (inter-quartile mean), class-aware 2nd-order surface removal
  4. GMM for k = 2..5: silhouette and BIC -> number of mechanically distinct phases; 5 x 5 majority filter
  5. the same on the backward scan: forward/backward agreement (adjusted Rand index)

Writes to the output folder: summary.json (all numbers, with a description of every figure) and PNG figures.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from nhf_reader import open_nhf  # noqa: E402  (pyfive; works where h5py is blocked)

CLUST = ["F_adh", "t_snap", "k_eff", "E_diss", "ring"]
FEATURE_INFO = {
    "F_peak": ("nN", "maximum repulsive force in the tap"),
    "F_adh": ("nN", "adhesion: depth of the attractive force minimum after the peak"),
    "t_snap": ("us", "time from force peak to pull-off (force minimum)"),
    "k_eff": ("N/m, uncalibrated", "loading slope of force against free-wave position just before the peak (relative stiffness)"),
    "E_diss": ("aJ, uncalibrated", "energy dissipated per tap (loop area of force against free-wave position)"),
    "ring": ("nN", "cantilever ringing after pull-off (sudden release -> larger)"),
    "topo": ("nm", "topography, row-flattened"),
}


# ------------------------------------------------------------------------------------------------ reading
def _dec(v):
    return v.decode() if isinstance(v, bytes) else v


def _channel(group, name):
    for k in group.keys():
        d = group[k]
        if _dec(d.attrs.get("signal_name")) == name:
            return d
    raise KeyError(name)


def _calibrate(d, raw):
    a = d.attrs
    raw = np.asarray(raw, dtype=np.float64)
    if "signal_calibration_min" not in a:
        return raw
    i0, i1 = a["signal_minmax"]
    return (raw - i0) / (i1 - i0) * (a["signal_calibration_max"] - a["signal_calibration_min"]) + a["signal_calibration_min"]


def _segments(g):
    out = {}
    for k in g.keys():
        s = g[k]
        name = _dec(s.attrs.get("segment_name")) if hasattr(s, "keys") else None
        if name in ("Forward", "Backward"):
            out[name.lower()] = s
    return out


def read_meta(path):
    f = open_nhf(path)
    g = f["group_0000"]
    a = g.attrs
    seg = _segments(g)
    ny, nx = (int(v) for v in seg["forward"].attrs["rect_axis_size"])
    free_d = _channel(g, "WaveMode Free Wave")
    ns = int(free_d.shape[0])
    rng = [float(v) for v in a["rect_axis_range"]]
    m = dict(file=os.path.basename(path), nx=nx, ny=ny, samples_per_curve=ns,
             scan_um=[rng[0] * 1e6, rng[1] * 1e6], tapping_hz=float(a["wavemode_frequency"]),
             spring_constant_N_per_m=float(a["spm_probe_calibration_spring_constant"]),
             deflection_sensitivity_m_per_V=float(a["spm_probe_calibration_deflection_sensitivity"]),
             resonance_hz=float(a["spm_probe_calibration_resonance_frequency"]),
             baseline_window=[float(a["wavemode_baseline_window_begin"]), float(a["wavemode_baseline_window_end"])],
             directions=sorted(seg))
    m["pixel_nm"] = 1000 * float(np.sqrt(m["scan_um"][0] / nx * m["scan_um"][1] / ny))
    m["dt_us"] = 1e6 / (m["tapping_hz"] * ns)
    return f, g, seg, free_d, m


def baseline_mask(ns, lo, hi):
    ph = np.arange(ns) / ns
    return (ph >= lo) | (ph < hi) if lo > hi else (ph >= lo) & (ph < hi)


# ------------------------------------------------------------------------------------------------ features
def features(path, direction="forward", block_rows=16, extra=False):
    """Per-pixel features of one scan direction. extra=True also returns what the other methods in methods.py need:
    unloading slope / k (slope k-means), release time and suddenness (physical-feature GMM), and the force curves
    on every 2nd pixel, binned to <= 128 time points (curve PCA)."""
    f, g, seg, free_d, m = read_meta(path)
    s = seg[direction]
    ny, nx, ns = m["ny"], m["nx"], m["samples_per_curve"]
    k, sens = m["spring_constant_N_per_m"], m["deflection_sensitivity_m_per_V"]
    bm = baseline_mask(ns, *m["baseline_window"])
    free = _calibrate(free_d, free_d[:])                       # metres
    if "volt" in str(_dec(free_d.attrs.get("signal_calibration_unit", ""))).lower():
        free = free * sens                                     # newer files store the free wave in volts
    free = free - free[bm].mean()
    dz = np.roll(free, -1) - free
    per = max(1, int(round(m["tapping_hz"] * ns / m["resonance_hz"])))     # samples per resonance period
    ker = np.ones(per) / per
    wave = _channel(s, "Fast In Deflection (16bit)")
    if wave.shape[0] != nx * ny * ns:
        raise ValueError(f"waveform length {wave.shape[0]} != {nx} x {ny} x {ns}")

    def force(r0, r1):
        raw = wave[r0 * nx * ns: r1 * nx * ns]
        z = _calibrate(wave, raw).reshape(-1, ns) * sens
        Fr = k * ((z - z[:, bm].mean(1, keepdims=True)) - free[None])        # N, raw
        Fp = np.concatenate([Fr[:, -per:], Fr, Fr[:, :per]], 1)               # periodic padding
        Fl = np.apply_along_axis(lambda r: np.convolve(r, ker, "same"), 1, Fp)[:, per:-per]
        return Fr * 1e9, Fl * 1e9                                             # nN

    # contact window: centred on the closest approach (minimum of the free wave), as the PS-LDPE pipeline does
    # (samples 200-320 around 306 of 612). The repulsive peak can be a small bump on an offset, so a global maximum is not used.
    half = max(3, int(0.15 * ns))
    i_close = int(np.argmin(free))
    _, Fl = force(ny // 2, min(ny, ny // 2 + 4))
    med = np.median(Fl, 0)
    lo0, hi0 = max(0, i_close - half), min(ns, i_close + half)
    ipk_med = int(np.argmax(med[lo0:hi0]) + lo0)
    offset_nN = float(np.median(med[~bm]) - np.median(med[bm]))       # leftover offset of deflection - free wave outside the baseline
    after = max(5, int(0.35 * ns))
    wload = max(3, int(round(0.04 * ns)))
    wring = max(5, int(0.15 * ns))

    out = {n: np.zeros((ny, nx), np.float32) for n in ["F_peak", "F_adh", "t_snap", "k_eff", "E_diss", "ring"]}
    med_curves = []
    if extra:
        for name in ["slope_unload", "release_time", "suddenness"]:
            out[name] = np.zeros((ny, nx), np.float32)
        tbin = int(np.ceil(ns / 128)); nb = ns // tbin; curves = []
        isamp = np.arange(ns)
    for r0 in range(0, ny, block_rows):
        r1 = min(ny, r0 + block_rows)
        Fr, F = force(r0, r1)
        n = len(F); rows = np.arange(n)
        lo, hi = lo0, hi0
        ipk = F[:, lo:hi].argmax(1) + lo
        idx = np.clip(ipk[:, None] + np.arange(after), 0, ns - 1)
        post = np.take_along_axis(F, idx, 1)
        imin_rel = post.argmin(1); imin = np.clip(ipk + imin_rel, 0, ns - 1)
        ia = np.clip(ipk[:, None] + np.arange(-wload, 1), 0, ns - 1)
        y = np.take_along_axis(F, ia, 1) * 1e-9; x = free[ia]
        xm, ym = x.mean(1, keepdims=True), y.mean(1, keepdims=True)
        keff = -((x - xm) * (y - ym)).sum(1) / (((x - xm) ** 2).sum(1) + 1e-30)
        ir = np.clip(imin[:, None] + np.arange(wring), 0, ns - 1)
        ring = np.take_along_axis(Fr - F, ir, 1).std(1)
        vals = [F[rows, ipk], -F[rows, imin], imin_rel * m["dt_us"], keff, -(F * 1e-9 * dz[None]).sum(1) * 1e18, ring]
        for name, v in zip(["F_peak", "F_adh", "t_snap", "k_eff", "E_diss", "ring"], vals):
            out[name][r0:r1] = v.reshape(r1 - r0, nx)
        med_curves.append(F[:: max(1, n // 64)])
        if extra:
            fmin = F[rows, imin]
            idx2 = np.clip(imin[:, None] + np.arange(after), 0, ns - 1)
            back = (np.take_along_axis(F, idx2, 1) > fmin[:, None] / 2) & (np.arange(after)[None] > 0)
            irel = np.where(back.any(1), imin + back.argmax(1), imin)
            # unloading slope (slope k-means package): least-squares slope of force against free-wave position between the force peak
            # and pull-off. The package keeps forces between -0.4 x adhesion and 0.8 x peak, which assumes zero force before contact;
            # here the same part of the curve is taken as fractions of the peak-to-minimum drop, so a force offset does not empty it.
            fpk = F[rows, ipk]; span = (fpk - fmin)[:, None]
            mk = (isamp[None] >= ipk[:, None]) & (isamp[None] < imin[:, None]) & (F < fpk[:, None] - 0.1 * span) & (F > fmin[:, None] + 0.3 * span)
            nm_ = np.maximum(mk.sum(1), 1)
            zc = free[None] - ((mk * free[None]).sum(1) / nm_)[:, None]; fc = (F - ((mk * F).sum(1) / nm_)[:, None]) * 1e-9
            slope = -(mk * zc * fc).sum(1) / np.maximum((mk * zc ** 2).sum(1), 1e-30) / k
            for name, v in [("slope_unload", np.where(mk.sum(1) >= 3, slope, np.nan)), ("release_time", irel * m["dt_us"]),
                            ("suddenness", ring / np.maximum(-fmin, 0.5))]:
                out[name][r0:r1] = v.reshape(r1 - r0, nx)
            curves.append(F.reshape(r1 - r0, nx, ns)[::2, ::2, :nb * tbin].reshape(-1, nb, tbin).mean(2).astype(np.float32))
    topo = _calibrate(_channel(s, "Topography"), _channel(s, "Topography")[:]).reshape(ny, nx) * 1e9
    out["topo"] = (topo - np.median(topo, 1, keepdims=True)).astype(np.float32)
    out["_curves_sample"] = np.concatenate(med_curves)                  # a subsample of low-passed curves, nN
    if extra:
        sl = out["slope_unload"]; out["slope_unload"] = np.where(np.isfinite(sl), sl, np.nanmedian(sl)).astype(np.float32)
        out["_curves_half"] = np.concatenate(curves)                    # (ceil(ny/2) * ceil(nx/2), <= 128) curves on every 2nd pixel, nN
    out["_meta"] = dict(m, closest_approach_sample=i_close, contact_peak_sample=ipk_med, ringing_filter_samples=per,
                        force_offset_outside_baseline_nN=round(offset_nN, 3))
    return out


# ------------------------------------------------------------------------------------------------ cleaning + clustering
def level_rows(img):
    d = np.diff(img, axis=0).astype(np.float64)
    lo, hi = np.percentile(d, [25, 75], axis=1, keepdims=True)
    dd = np.nanmean(np.where((d >= lo) & (d <= hi), d, np.nan), axis=1)
    off = np.concatenate([[0.0], np.cumsum(np.nan_to_num(dd))]); off -= np.median(off)
    return (img - off[:, None]).astype(np.float32), off


def poly_basis(ny, nx):
    yy, xx = np.mgrid[0:ny, 0:nx]
    xx = xx / max(nx - 1, 1) - .5; yy = yy / max(ny - 1, 1) - .5
    return np.stack([xx, yy, xx * yy, xx ** 2, yy ** 2], -1).reshape(-1, 5)


def detrend_by_class(ft, labels, P):
    out = dict(ft); lab = labels.ravel()
    D = np.stack([(lab == c).astype(np.float64) for c in np.unique(lab)], 1)
    A = np.hstack([D, P])
    for key in CLUST:
        coef, *_ = np.linalg.lstsq(A, ft[key].ravel().astype(np.float64), rcond=None)
        out[key] = (ft[key].ravel() - P @ coef[D.shape[1]:]).reshape(ft[key].shape).astype(np.float32)
    return out


def standardize(ft):
    from scipy import ndimage as ndi
    X = np.stack([ndi.median_filter(ft[key], 3).ravel() for key in CLUST], 1).astype(np.float64)
    lo, hi = np.percentile(X, [0.5, 99.5], axis=0)
    X = np.clip(X, lo, hi)
    return (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)


def gmm_labels(Xs, k, shape, seed=0, nsub=30000):
    from scipy import ndimage as ndi
    from sklearn.mixture import GaussianMixture
    sub = np.random.default_rng(seed).choice(len(Xs), min(nsub, len(Xs)), replace=False)
    gm = GaussianMixture(k, covariance_type="full", n_init=2, random_state=seed).fit(Xs[sub])
    post = gm.predict_proba(Xs); lab = post.argmax(1).reshape(shape)
    lab = np.stack([ndi.uniform_filter((lab == c).astype(np.float32), 5) for c in range(k)]).argmax(0)
    return lab, post, gm.bic(Xs[sub])


def segment(ft, k, n_iter=2):
    shape = ft["F_adh"].shape; P = poly_basis(*shape)
    base = dict(ft); row_off = {}
    for key in CLUST:
        base[key], row_off[key] = level_rows(ft[key])
    cur = base
    for it in range(n_iter + 1):
        Xs = standardize(cur)
        lab, post, bic = gmm_labels(Xs, k, shape)
        if it < n_iter:
            cur = detrend_by_class(base, lab, P)
    order = np.argsort([np.median(cur["F_adh"][lab == c]) if (lab == c).any() else np.inf for c in range(k)])
    remap = np.argsort(order)
    return dict(labels=remap[lab], post=post[:, order], ft=cur, Xs=Xs, bic=bic, row_offsets=row_off)


def choose_k(ft, ks=range(2, 6)):
    from sklearn.metrics import silhouette_score
    from sklearn.mixture import GaussianMixture
    shape = ft["F_adh"].shape
    base = dict(ft)
    for key in CLUST:
        base[key], _ = level_rows(ft[key])
    Xs = standardize(base)
    rng = np.random.default_rng(0); sub = rng.choice(len(Xs), min(30000, len(Xs)), replace=False); s8 = sub[:8000]
    res = {}
    for k in ks:
        gm = GaussianMixture(k, covariance_type="full", n_init=2, random_state=0).fit(Xs[sub])
        lk = gm.predict(Xs[s8])
        res[k] = dict(silhouette=float(silhouette_score(Xs[s8], lk)) if len(set(lk)) > 1 else -1.0, bic=float(gm.bic(Xs[sub])))
    return res


# ------------------------------------------------------------------------------------------------ figures
def figures(out_dir, ft, seg, seg_b, meta, k, curves, labels_curve_sample):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    ext = [0, meta["scan_um"][0], 0, meta["scan_um"][1]]
    cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    cmap = ListedColormap(cols[:k])
    figs = {}

    # 1. feature maps
    fig, ax = plt.subplots(2, 3, figsize=(15, 9.5))
    for a, key in zip(ax.ravel(), ["topo", "F_adh", "k_eff", "E_diss", "t_snap", "ring"]):
        v = seg["ft"][key] if key in CLUST else ft[key]
        lo, hi = np.percentile(v, [1, 99])
        im = a.imshow(v, origin="lower", extent=ext, cmap="afmhot" if key == "topo" else "viridis", vmin=lo, vmax=hi)
        a.set_title(f"{key} ({FEATURE_INFO[key][0]})"); a.set_xlabel("x (µm)"); a.set_ylabel("y (µm)")
        plt.colorbar(im, ax=a, fraction=.046)
    fig.suptitle(f"{meta['file']}: feature maps (forward scan, cleaned)"); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "maps.png"), dpi=90); plt.close(fig)
    figs["maps.png"] = "Six maps of the forward scan: topography, adhesion, loading slope (stiffness), dissipation, snap time, ringing. Colour bars in the units of summary.json."

    # 2. segmentation
    fig, ax = plt.subplots(1, 3 if seg_b is not None else 2, figsize=(16 if seg_b is not None else 11, 5.2))
    t = ft["topo"]; lo, hi = np.percentile(t, [1, 99])
    ax[0].imshow(t, origin="lower", extent=ext, cmap="gray", vmin=lo, vmax=hi)
    ax[0].contour(np.linspace(0, ext[1], t.shape[1]), np.linspace(0, ext[3], t.shape[0]), seg["labels"], levels=np.arange(k) + .5, colors="r", linewidths=.6)
    ax[0].set_title("topography with phase boundaries (red)")
    ax[1].imshow(seg["labels"], origin="lower", extent=ext, cmap=cmap, vmin=-.5, vmax=k - .5, interpolation="nearest")
    ax[1].set_title(f"phase map, forward (k = {k}; class 0 = lowest adhesion)")
    if seg_b is not None:
        ax[2].imshow(seg_b["labels"], origin="lower", extent=ext, cmap=cmap, vmin=-.5, vmax=k - .5, interpolation="nearest")
        ax[2].set_title("phase map, backward scan (independent repeat)")
    for a in ax: a.set_xlabel("x (µm)"); a.set_ylabel("y (µm)")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=cols[c], label=f"class {c}") for c in range(k)], loc="lower center", ncol=k)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(out_dir, "segmentation.png"), dpi=90); plt.close(fig)
    figs["segmentation.png"] = "Left: topography with phase boundaries in red. Middle: phase map (forward scan), one colour per class. Right (if present): the same for the backward scan, which should look the same if the segmentation is real."

    # 3. mean force curves per class
    tt = np.arange(curves.shape[1]) * meta["dt_us"]
    fig, a = plt.subplots(figsize=(8, 4.6))
    for c in range(k):
        sel = labels_curve_sample == c
        if sel.sum() > 3:
            mu = np.median(curves[sel], 0); a.plot(tt, mu, color=cols[c], label=f"class {c} (n = {sel.sum()})")
    a.axhline(0, color="0.6", lw=.8); a.set_xlabel("time in tapping cycle (µs)"); a.set_ylabel("force (nN)"); a.legend()
    a.set_title("median force curve per class"); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "force_curves.png"), dpi=90); plt.close(fig)
    figs["force_curves.png"] = "Median force against time for each class: peak height = repulsive force, dip after the peak = adhesion, steepness before the peak = stiffness."

    # 4. feature space
    fig, a = plt.subplots(figsize=(6.5, 5.5))
    x, y = seg["ft"]["k_eff"].ravel(), seg["ft"]["F_adh"].ravel()
    xl, yl = np.percentile(x, [1, 99]), np.percentile(y, [1, 99])
    a.hexbin(x, y, gridsize=70, extent=(*xl, *yl), bins="log", cmap="Greys")
    for c in range(k):
        sel = seg["labels"].ravel() == c
        a.plot(np.median(x[sel]), np.median(y[sel]), "o", ms=11, mec="k", color=cols[c], label=f"class {c} median")
    a.set_xlabel("k_eff (N/m, uncalibrated)"); a.set_ylabel("adhesion (nN)"); a.legend(); a.set_title("pixels in stiffness-adhesion space")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "feature_space.png"), dpi=90); plt.close(fig)
    figs["feature_space.png"] = "Density of all pixels in stiffness (x) against adhesion (y), with class medians. Separate clouds = distinct materials; one smeared cloud = weak contrast."
    return figs


# ------------------------------------------------------------------------------------------------ main
def regions(lab, c, px_nm):
    from scipy import ndimage as ndi
    L, n = ndi.label(lab == c)
    if n == 0:
        return 0, 0.0
    sizes = np.bincount(L.ravel())[1:]
    return int(n), float(np.median(sizes) * (px_nm / 1000) ** 2)


def analyse(path, out_dir, k=None, backward=True):
    from sklearn.metrics import adjusted_rand_score
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    ft = features(path, "forward")
    meta = ft.pop("_meta"); curves = ft.pop("_curves_sample")
    ks = choose_k(ft)
    k_sil = max(ks, key=lambda q: ks[q]["silhouette"])
    sil_sorted = sorted((v["silhouette"] for v in ks.values()), reverse=True)
    k_use = k or k_sil
    seg = segment(ft, k_use)
    seg2 = seg if k_use == 2 else segment(ft, 2)
    seg_b = seg2_b = None
    if backward and "backward" in meta["directions"]:
        fb = features(path, "backward"); fb.pop("_meta"); fb.pop("_curves_sample")
        seg_b = segment(fb, k_use); seg2_b = seg_b if k_use == 2 else segment(fb, 2)

    lab = seg["labels"]; px = meta["pixel_nm"]
    # class of each sampled curve: curves were taken every few pixels row-block by row-block; recompute their positions
    ny, nx = lab.shape; step_rows = []
    for r0 in range(0, ny, 16):
        n = (min(ny, r0 + 16) - r0) * nx; step_rows.append(np.arange(r0 * nx, r0 * nx + n)[:: max(1, n // 64)])
    lab_curves = lab.ravel()[np.concatenate(step_rows)][: len(curves)]

    classes = []
    main = int(np.argmax([(lab == c).mean() for c in range(k_use)]))
    for c in range(k_use):
        sel = lab == c
        row = dict(cls=c, area_pct=round(100 * float(sel.mean()), 2))
        for key in ["F_peak", "F_adh", "t_snap", "k_eff", "E_diss", "ring", "topo"]:
            v = (seg["ft"][key] if key in CLUST else ft[key])[sel]
            row[f"median_{key}"] = float(np.median(v)) if sel.any() else None
        for key in ["F_adh", "k_eff", "E_diss", "t_snap"]:
            a_, b_ = row[f"median_{key}"], float(np.median((seg["ft"][key])[lab == main]))
            row[f"{key}_ratio_to_largest_class"] = round(a_ / b_, 3) if (a_ is not None and b_ not in (0,)) else None
        row["n_regions"], row["median_region_area_um2"] = regions(lab, c, px)
        classes.append(row)

    conf = seg["post"].max(1)
    q = {}
    if seg_b is not None:
        q["fwd_bwd_ARI_chosen_k"] = round(float(adjusted_rand_score(lab.ravel()[::3], seg_b["labels"].ravel()[::3])), 3)
        q["fwd_bwd_ARI_k2"] = round(float(adjusted_rand_score(seg2["labels"].ravel()[::3], seg2_b["labels"].ravel()[::3])), 3)
    q["uncertain_pixels_pct"] = round(100 * float((conf < 0.9).mean()), 2)
    q["silhouette_margin_best_vs_second"] = round(sil_sorted[0] - sil_sorted[1], 3)
    q["no_adhesion_pixels_pct"] = round(100 * float((ft["F_adh"] <= 0).mean()), 2)
    q["row_stripe_strength"] = {key: round(float(np.std(seg["row_offsets"][key]) / (np.std(ft[key]) + 1e-12)), 3) for key in CLUST}
    q["peak_force_nN_median"] = round(float(np.median(ft["F_peak"])), 3)

    figs = figures(out_dir, ft, seg, seg_b, meta, k_use, curves, lab_curves)
    np.save(os.path.join(out_dir, "labels_forward.npy"), lab.astype(np.uint8))
    summary = dict(
        tool="analyze_scan.py", version=1, seconds=round(time.time() - t0, 1),
        scan=meta, features={key: dict(unit=u, meaning=d) for key, (u, d) in FEATURE_INFO.items()},
        number_of_phases=dict(silhouette_by_k={str(kk): round(v["silhouette"], 3) for kk, v in ks.items()},
                              bic_by_k={str(kk): round(v["bic"]) for kk, v in ks.items()},
                              best_k_by_silhouette=int(k_sil), k_used=int(k_use),
                              note="silhouette: higher = better separated (pick the maximum). BIC keeps falling with k on large data; use as a guide only."),
        classes=classes, largest_class=main, quality=q, figures=figs,
        files=dict(labels_forward="labels_forward.npy"))
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scan"); ap.add_argument("--out", default=None); ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--no-backward", action="store_true")
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(HERE), "agent_runs", os.path.splitext(os.path.basename(a.scan))[0])
    s = analyse(a.scan, out, k=a.k, backward=not a.no_backward)
    print(os.path.join(out, "summary.json"))
