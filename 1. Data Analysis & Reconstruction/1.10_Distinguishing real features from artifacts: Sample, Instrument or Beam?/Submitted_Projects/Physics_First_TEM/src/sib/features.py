"""Per-series physics features: the microscopist's moves, written as statistics.

All features are computed from one series and its own metadata (no statistics across series).

Groups (prefix):
- reg_*  registration to the stage log: unlogged drift (measured - logged shift, in units of the readout error),
         and whether a far-away shift explains the data better than the logged one.
- chi_*  Poisson chi2/px of registered frames (consecutive pairs and pairs with frame 0): "does the specimen
         look the same once the stage move is undone?"
- spec_* shift-invariant power-spectrum changes between frames (Thon rings, anisotropy, high-k power, Bragg peaks).
- det_*  frame-of-reference test: outliers and column gains that stay in detector coordinates.
- tmp_*  temporal shape: step (instrument) vs progressive (beam), and the onset frame.
- pri_*  declared physics priors (physics_priors.py).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

from .physics_priors import prior_features
from .registration import STAGE_SIGMA_NM, fshift, masked_chi2, register_pair, stage_px

N = 112


# ----------------------------------------------------------------------------------------------- registration
def register_series(f: np.ndarray, p_log: np.ndarray, pixel_A: float, search_px: int = 10):
    """Pairs (0,k) and (k-1,k). Returns dict of PairReg keyed by (i, j)."""
    out = {}
    for k in range(1, len(f)):
        out[(0, k)] = register_pair(f[0], f[k], p_log[k] - p_log[0], pixel_A, search_px=search_px)
        if k > 1:
            out[(k - 1, k)] = register_pair(f[k - 1], f[k], p_log[k] - p_log[k - 1], pixel_A, search_px=search_px)
    out[(0, 1)] = out[(0, 1)]
    return out


def valid_mask(d: np.ndarray, n: int = N) -> np.ndarray:
    """Pixels of an image shifted by d (dy, dx) that hold genuine (not wrapped) content."""
    m = np.zeros((n, n), bool)
    dy, dx = int(np.ceil(abs(d[0]))) + 1, int(np.ceil(abs(d[1]))) + 1
    ys = slice(dy, n) if d[0] >= 0 else slice(0, n - dy)
    xs = slice(dx, n) if d[1] >= 0 else slice(0, n - dx)
    m[ys, xs] = True
    return m


# ----------------------------------------------------------------------------------------------- spectra
def _hann2(n=N):
    w = np.hanning(n)
    return np.outer(w, w)


_KY = np.fft.fftfreq(N)[:, None]
_KX = np.fft.fftfreq(N)[None, :]
_KR = np.hypot(_KY, _KX)
_TH = np.arctan2(_KY, _KX)
_RBINS = np.linspace(0.02, 0.5, 17)


def psd(a: np.ndarray) -> np.ndarray:
    """Windowed periodogram normalised so Poisson noise is ~1."""
    w = _hann2()
    m = a.mean()
    F = np.fft.fft2((a - m) * w)
    return np.abs(F) ** 2 / (m * (w**2).sum())


def ring_stats(P: np.ndarray):
    """Radial profile (log) and 2nd angular harmonic (astigmatism) per ring."""
    prof, aniso, npx = [], [], []
    for lo, hi in zip(_RBINS[:-1], _RBINS[1:]):
        m = (_KR >= lo) & (_KR < hi)
        v = P[m]
        prof.append(v.mean())
        aniso.append(np.abs((v * np.exp(2j * _TH[m])).mean()) / max(v.mean(), 1e-9))
        npx.append(m.sum())
    return np.array(prof), np.array(aniso), np.array(npx)


def _seg_drop(x: np.ndarray, segs) -> float:
    """Total decrease of a per-frame quantity, summed within segments (nuisance steps are not counted)."""
    return float(sum(x[a] - x[b - 1] for a, b in segs if b - a >= 2))


def _seg_slope(x: np.ndarray, segs) -> float:
    """Common slope per frame with a free intercept per segment."""
    rows, y = [], []
    for j, (a, b) in enumerate(segs):
        for i in range(a, b):
            r = np.zeros(len(segs) + 1)
            r[j], r[-1] = 1, i
            rows.append(r)
            y.append(x[i])
    A = np.array(rows)
    if np.linalg.matrix_rank(A) <= len(segs):
        return 0.0
    return float(np.linalg.lstsq(A, np.array(y), rcond=None)[0][-1])


def spectral_features(f: np.ndarray, step_mask=None, segs=None) -> dict:
    Ps = [psd(a) for a in f]
    st = [ring_stats(P) for P in Ps]
    prof = np.array([s[0] for s in st])          # (5, nb)
    ani = np.array([s[1] for s in st])
    npx = st[0][2]
    # periodogram bins are ~exponential: relative error of a ring mean ~ 1/sqrt(npx/2) (half-plane symmetry)
    rel = 1 / np.sqrt(npx / 2)
    lp = np.log(prof)
    dprof = np.diff(lp, axis=0) / (np.sqrt(2) * rel)          # (4, nb) z of change per ring between neighbours
    chg = (dprof**2).mean(1)                                    # (4,) chi2-like per step
    # anisotropy: noise level of the 2nd harmonic for exponential bins ~ 1/sqrt(npx/2)
    dani = np.diff(ani, axis=0) / (np.sqrt(2) * rel)
    achg = (dani**2).mean(1)
    # signal-above-noise power in high-k vs low-k rings (beam damage fades high k first)
    sig = np.clip(prof - 1, 1e-3, None)
    hi = np.log(sig[:, 9:].sum(1))
    lo_ = np.log(sig[:, 1:5].sum(1))
    hk = hi - lo_
    # Bragg-like peaks: the strongest 0.2% of PSD pixels (k > 0.05), their summed power per frame
    peaks = []
    mask = _KR > 0.05
    for P in Ps:
        v = np.sort(P[mask])[-int(0.002 * mask.sum()) - 1:]
        peaks.append(np.log(v.sum()))
    peaks = np.array(peaks)
    n = len(f)
    step_mask = np.ones(n - 1, bool) if step_mask is None else step_mask
    segs = [(0, n)] if segs is None else segs
    c, a = chg[step_mask], achg[step_mask]
    out = {
        "spec_chg_max": float(c.max()), "spec_chg_med": float(np.median(c)),
        "spec_chg_ratio": float(c.max() / max(np.median(c), 1e-3)),
        "spec_aniso_chg_max": float(a.max()), "spec_aniso_chg_med": float(np.median(a)),
        "spec_hk_slope": _seg_slope(hk, segs),
        "spec_hk_drop": _seg_drop(hk, segs),
        "spec_peak_slope": _seg_slope(peaks, segs),
        "spec_peak_drop": _seg_drop(peaks, segs),
        "spec_lowk_drop": _seg_drop(lo_, segs),
    }
    return out, chg, achg


def overlap_spectral(f: np.ndarray, regs: dict, step_mask) -> dict:
    """Spectral change between consecutive frames computed on their common, integer-registered overlap only.

    For a sample-only series the two crops show the same specimen area, so their power spectra differ only by noise
    (and a small aliasing term); content entering or leaving the field does not count. Returns radial and
    anisotropy change statistics (chi2-like, ~1 under the null)."""
    n = len(f)
    rad, ani = [], []
    for k in range(1, n):
        r = regs[(k - 1, k)] if (k - 1, k) in regs else regs[(0, 1)]
        d = np.round(r.shift).astype(int)
        a, b = f[k - 1], f[k]
        # a[i] ~ b[i - d]
        ys_a = slice(max(d[0], 0), N + min(d[0], 0)); ys_b = slice(max(-d[0], 0), N + min(-d[0], 0))
        xs_a = slice(max(d[1], 0), N + min(d[1], 0)); xs_b = slice(max(-d[1], 0), N + min(-d[1], 0))
        A, B = a[ys_a, xs_a], b[ys_b, xs_b]
        m = min(A.shape)
        A, B = A[:m, :m], B[:m, :m]
        if m < 48:
            rad.append(1.0); ani.append(1.0); continue
        w = np.outer(np.hanning(m), np.hanning(m))
        ky = np.fft.fftfreq(m)[:, None]; kx = np.fft.fftfreq(m)[None, :]
        kr, th = np.hypot(ky, kx), np.arctan2(ky, kx)
        PA = np.abs(np.fft.fft2((A - A.mean()) * w)) ** 2 / (A.mean() * (w**2).sum())
        PB = np.abs(np.fft.fft2((B - B.mean()) * w)) ** 2 / (B.mean() * (w**2).sum())
        zr, za = [], []
        for lo, hi in zip(_RBINS[:-1], _RBINS[1:]):
            mk = (kr >= lo) & (kr < hi)
            npx = mk.sum()
            if npx < 8:
                continue
            rel = 1 / np.sqrt(npx / 2)
            zr.append((np.log(PA[mk].mean()) - np.log(PB[mk].mean())) / (np.sqrt(2) * rel))
            ea = (PA[mk] * np.exp(2j * th[mk])).mean() / PA[mk].mean()
            eb = (PB[mk] * np.exp(2j * th[mk])).mean() / PB[mk].mean()
            za.append(np.abs(ea - eb) / (np.sqrt(2) * rel))
        rad.append(float(np.mean(np.square(zr))))
        ani.append(float(np.mean(np.square(za))))
    rad, ani = np.array(rad), np.array(ani)
    sm = np.asarray(step_mask, bool)
    return {"ovl_rad_max": float(rad[sm].max()), "ovl_rad_med": float(np.median(rad[sm])),
            "ovl_ani_max": float(ani[sm].max()), "ovl_ani_med": float(np.median(ani[sm]))}, rad, ani


# ----------------------------------------------------------------------------------------------- detector
def detector_features(f: np.ndarray, shifts: np.ndarray, cpp: float) -> dict:
    """Frame-of-reference test. shifts[k] = shift that moves frame k onto frame 0.

    For each frame k, predict it from the other frames moved into k's detector coordinates, then look at the ratio
    frame/prediction. Things that follow the specimen cancel; detector defects do not."""
    n = len(f)
    ratios, masks = [], []
    for k in range(n):
        acc, cnt = np.zeros((N, N)), np.zeros((N, N))
        stack = []
        for j in range(n):
            if j == k:
                continue
            d = shifts[j] - shifts[k]
            sj = fshift(f[j], *d)
            m = valid_mask(d)
            stack.append(np.where(m, sj, np.nan))
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pred = np.nanmedian(np.array(stack), 0)
        m = np.isfinite(pred)
        r = np.where(m, f[k] / np.maximum(pred, 1.0), np.nan)
        ratios.append(r)
        masks.append(m)
    R = np.array(ratios)
    # hot pixels: far above prediction (> 2x and > 12 sigma of Poisson + 15% model error)
    hot_frames = []
    z_all = []
    for k in range(n):
        with np.errstate(all="ignore"):
            pred = f[k] / np.where(np.isfinite(R[k]) & (R[k] > 0), R[k], np.nan)
        sig = np.sqrt(np.maximum(pred, 1) + (0.15 * pred) ** 2)
        z = (f[k] - pred) / sig
        z_all.append(z)
        spike = f[k] > 2.5 * np.maximum(median_filter(f[k], 3), 1.0)  # one-pixel sharp in the raw frame
        hot_frames.append(np.nan_to_num((R[k] > 2.0) & (z > 12), nan=0).astype(bool) & spike)
    H = np.array(hot_frames)
    # raw-frame saturation / extreme values in detector coordinates (independent of registration)
    sat = (f >= 65535).sum((1, 2))
    med = np.array([median_filter(a, 3) for a in f])
    extreme = (f > 4 * np.maximum(med, 1)) & (f > 4 * cpp)
    ext_persist = (extreme.sum(0) >= 2).sum()
    # column gain: median over rows of the ratio, per column, per frame
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        colg = np.array([np.nanmedian(R[k], axis=0) for k in range(n)])  # (5,112)
    cols = []
    for k in range(n):
        g = colg[k]
        ok = np.isfinite(g)
        if ok.sum() < 20:
            cols.append(np.zeros(N))
            continue
        gg = np.where(ok, g, np.nanmedian(g))
        base = median_filter(gg, 7, mode="nearest")
        dev = gg - base
        mad = 1.4826 * np.median(np.abs(dev[ok] - np.median(dev[ok]))) + 1e-4
        cols.append(np.where(ok, dev / mad, 0))
    C = np.abs(np.array(cols))
    # raw column profile of the frames in detector coordinates (as the baseline, but robust z)
    rawc = []
    for k in range(n):
        cm = f[k].mean(0)
        dv = cm / median_filter(cm, 5, mode="nearest") - 1
        mad = 1.4826 * np.median(np.abs(dv - np.median(dv))) + 1e-5
        rawc.append(np.abs(dv) / mad)
    rawc = np.array(rawc)
    # persistence in detector coordinates: the same column flagged in >= 2 frames
    col_persist = float(np.sort(C, axis=0)[-2].max())
    raw_persist = float(np.sort(rawc, axis=0)[-2].max())
    return {
        "det_hot_max": float(H.sum((1, 2)).max()),
        "det_hot_persist": float((H.sum(0) >= 2).sum()),
        "det_sat": float(sat.max()),
        "det_extreme_persist": float(ext_persist),
        "det_col_z": float(C.max()),
        "det_col_persist": col_persist,
        "det_rawcol_z": float(rawc.max()),
        "det_rawcol_persist": raw_persist,
        "det_mean_excess_z": float(np.max(np.abs(f.mean((1, 2)) - cpp) / np.sqrt(cpp / f[0].size))),
    }, H, C


# ----------------------------------------------------------------------------------------------- temporal
def step_vs_trend(c: np.ndarray) -> dict:
    """Model selection on per-step change statistics c_k (k=1..4, in noise units, ~1 when nothing changes).

    Models on x_k = log(c_k): flat (1 param), one step at k (2 params, piecewise constant on the *cumulative*
    sequence is what a step looks like in pairs vs frame 0; on consecutive pairs it is a single spike), trend
    (linear, 2 params). We use the consecutive-pair spike and report the BIC-preferred model and onset frame."""
    x = np.log(np.maximum(c, 1e-3))
    n = len(x)
    rss_flat = ((x - x.mean()) ** 2).sum()
    best_spike = (np.inf, None)
    for k in range(n):
        rest = np.delete(x, k)
        rss = ((rest - rest.mean()) ** 2).sum()
        if rss < best_spike[0]:
            best_spike = (rss, k)
    A = np.vstack([np.ones(n), np.arange(n)]).T
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    rss_trend = ((x - A @ coef) ** 2).sum()
    s2 = 0.05
    bic = {"flat": rss_flat / s2 + 1 * np.log(n), "spike": best_spike[0] / s2 + 2 * np.log(n),
           "trend": rss_trend / s2 + 2 * np.log(n)}
    return {"best": min(bic, key=bic.get), "onset": int(best_spike[1]) + 1, "trend_slope": float(coef[1]),
            "spike_gap": float(x[best_spike[1]] - np.median(np.delete(x, best_spike[1])))}


# ----------------------------------------------------------------------------------------------- all
def nuisance_steps(meta: dict, n: int) -> set:
    """Steps (k means frame k-1 -> k) excluded from step statistics. See extract()."""
    return {2} if meta.get("specimen") == "bio" and n >= 3 else set()


def extract(frames: np.ndarray, stage_nm: np.ndarray, meta: dict, n_frames: int | None = None,
            return_aux: bool = False) -> dict:
    f = np.asarray(frames, np.float64)
    stage_nm = np.asarray(stage_nm, np.float64)
    if n_frames is not None:
        f, stage_nm = f[:n_frames], stage_nm[:n_frames]
    n = len(f)
    pix = meta["pixel_A"]
    cpp = meta["counts_per_px"]
    p_log = stage_px(stage_nm, pix)
    regs = register_series(f, p_log, pix)
    sig_px = STAGE_SIGMA_NM * 10 / pix * np.sqrt(2)
    res0 = np.array([np.hypot(*regs[(0, k)].residual) for k in range(1, n)])
    resc = np.array([np.hypot(*regs[(k - 1, k)].residual) if k > 1 else res0[0] for k in range(1, n)])
    far_gain0 = np.array([1 - regs[(0, k)].chi2_int_far / max(regs[(0, k)].chi2_int_near, 1e-9) for k in range(1, n)])
    far_gainc = np.array([1 - regs[(k - 1, k)].chi2_int_far / max(regs[(k - 1, k)].chi2_int_near, 1e-9)
                          if k > 1 else far_gain0[0] for k in range(1, n)])
    far_dist = np.array([np.hypot(*(regs[(0, k)].far_shift - regs[(0, k)].logged)) for k in range(1, n)])
    c_cons = np.array([regs[(k - 1, k)].chi2_best if k > 1 else regs[(0, 1)].chi2_best for k in range(1, n)])
    c_zero = np.array([regs[(0, k)].chi2_best for k in range(1, n)])
    c_log = np.array([regs[(k - 1, k)].chi2_logged if k > 1 else regs[(0, 1)].chi2_logged for k in range(1, n)])
    shifts = np.vstack([[0, 0]] + [regs[(0, k)].shift for k in range(1, n)])

    # Nuisance steps (declared): every challenge bio series, in all classes, changes at step 1->2 (dev: chi2 7-15,
    # high-k power x2-10, then flat). We do not count that step in bio step statistics; a real change at that step
    # in bio is therefore invisible to us (a stated limitation).
    nuis = nuisance_steps(meta, n)
    step_mask = np.array([k not in nuis for k in range(1, n)])
    if not step_mask.any():
        step_mask[:] = True
    cuts = [0] + sorted(nuis) + [n]
    segs = [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
    # pairs (segment start, k) replace (0, k) when a nuisance step splits the series
    zero_pairs = [(a, k) for a, b in segs for k in range(a + 1, b)]
    for pr in zero_pairs:
        if pr not in regs:
            regs[pr] = register_pair(f[pr[0]], f[pr[1]], p_log[pr[1]] - p_log[pr[0]], pix, search_px=10)
    c_zero = np.array([regs[pr].chi2_best for pr in zero_pairs]) if zero_pairs else c_cons
    zx = np.array([pr[1] - pr[0] for pr in zero_pairs]) if zero_pairs else np.arange(1, n)
    c_cons_all = c_cons.copy()
    c_cons = c_cons[step_mask]
    c_log = c_log[step_mask]

    feats = {}
    feats.update({
        "reg_res_max_z": float(max(res0.max(), resc.max()) / sig_px),
        "reg_res_med_z": float(np.median(resc) / sig_px),
        "reg_res_last_z": float(res0[-1] / sig_px),
        "reg_far_gain_max": float(max(far_gain0.max(), far_gainc.max())),
        "reg_far_dist_at_gain": float(far_dist[np.argmax(far_gain0)]),
        "reg_chi_log_over_best": float(np.log(np.max(c_log / np.maximum(c_cons, 1e-6)))),
    })
    lc = np.log(np.maximum(c_cons, 1e-3))
    lz = np.log(np.maximum(c_zero, 1e-3))
    feats.update({
        "chi_cons_max": float(lc.max()), "chi_cons_min": float(lc.min()), "chi_cons_med": float(np.median(lc)),
        "chi_cons_range": float(lc.max() - lc.min()),
        "chi_zero_slope": float(np.polyfit(zx, lz, 1)[0]) if len(set(zx.tolist())) > 1 else 0.0,
        "chi_zero_max": float(lz.max()),
        "chi_zero_minus_cons": float(lz[-1] - np.median(lc)),
    })
    # robust (trimmed) chi2 of consecutive pairs: insensitive to a handful of defect pixels
    trimmed = []
    for k in range(1, n):
        i = k - 1
        r = regs[(i, k)] if (i, k) in regs else regs[(0, 1)]
        crop = int(np.ceil(np.abs(r.shift).max())) + 3
        trimmed.append(masked_chi2(f[i], fshift(f[k], *r.shift), crop, trim=0.01)[0])
    lt = np.log(np.maximum(np.array(trimmed)[step_mask], 1e-3))
    feats.update({"chi_trim_max": float(lt.max()), "chi_trim_med": float(np.median(lt)),
                  "chi_trim_range": float(lt.max() - lt.min())})
    sf, schg, sachg = spectral_features(f, step_mask, segs)
    feats.update(sf)
    of, orad, oani = overlap_spectral(f, regs, step_mask)
    feats.update(of)
    df, H, C = detector_features(f, shifts, cpp)
    feats.update(df)
    if n >= 3:
        tm = step_vs_trend(c_cons) if len(c_cons) >= 2 else {"best": "flat", "onset": 1, "spike_gap": 0.0, "trend_slope": 0.0}
        feats.update({"tmp_is_spike": float(tm["best"] == "spike"), "tmp_is_trend": float(tm["best"] == "trend"),
                      "tmp_spike_gap": tm["spike_gap"], "tmp_trend_slope": tm["trend_slope"]})
        onset = tm["onset"]
    else:
        feats.update({"tmp_is_spike": 0.0, "tmp_is_trend": 0.0, "tmp_spike_gap": 0.0, "tmp_trend_slope": 0.0})
        onset = 1
    feats.update({f"pri_{k}": v for k, v in prior_features(meta).items()})
    if return_aux:
        aux = dict(chi_cons=c_cons_all.tolist(), step_mask=step_mask.tolist(), chi_zero=c_zero.tolist(), chi_trim=list(map(float, trimmed)),
                   res0_px=res0.tolist(), shifts=shifts.tolist(), spec_chg=schg.tolist(), spec_aniso_chg=sachg.tolist(), ovl_rad=orad.tolist(), ovl_ani=oani.tolist(),
                   onset_guess=onset)
        return feats, aux
    return feats
