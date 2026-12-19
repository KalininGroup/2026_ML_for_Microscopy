"""Module 3: one feature row per series, in separate families so each source's contribution can be measured.

  S_   spatial, per frame, no registration (image-only baseline)
  F_   Fourier, shift-invariant spectra (no registration, no stage log needed)
  Ti_  temporal after IMAGE-ONLY registration (Unblur without the log);  Li_ its locality
  T_   temporal after STAGE-PRIOR registration;                          L_  its locality
  P_   stage log vs image: drift tests, image-only shift vs log
  D_   detector defects (needs the stage to predict where the specimen went)
  M_   metadata / physics prior (specimen, kV, dose) - kept out of image models unless asked
  R_   [A1, new] frame-k / frame-0 power-spectrum ratio: oscillation (focus) vs smooth fall (damage, drift)
  Q_   [A5] shape of the per-pair Poisson-normalised change after stage-prior registration (Qi_: image-only)
  B_   [A6] progression of the Fourier ring correlation: vs frame 0 and between adjacent frames
  O_   [step 9, after AtomDiffuser + teammate notes] onset curves: contrast ratio lambda, per-pair change, its step
       R_, Q_, B_ and O_ are NOT in the ablation sets 1-3, so the submitted model is unchanged by them.

Ablation sets (validate.py): S | S+F+Ti+Li | +T+L+P+D | +M.
Noise reference: Poisson in Anscombe units (noise variance 1), verified in step 1.
"""
import numpy as np
from scipy.ndimage import laplace, sobel, uniform_filter, gaussian_filter
from skimage.feature import graycomatrix, graycoprops
from skimage.metrics import structural_similarity

from . import align, onset, spectra
from .detector import camera_fixed, defects, predicted
from .noise import anscombe, cosine_mask, declip, power2d, SATURATED
from .timecourse import onset_jump, shape

NOISE = 1.0
CRYSTALS = ("au", "si", "sto", "mof")
KNOCK_ON_KV = {"gr": 86.0}  # carbon in graphene, approximate threshold (README physics; not fitted)


# ------------------------------------------------------------------ preprocessing (Module 2)

def prepare(case):
    """Cleaned Anscombe frames and both alignments. Originals in case.frames are untouched."""
    clean = [declip(f) for f in case.frames]
    A = np.stack([anscombe(f) for f, _ in clean])
    s0, amb, _ = align.pairwise_shifts(A, NOISE)
    s_img, prec, _ = align.unblur(A, s0, NOISE)
    sig = align.stage_prior_sigma(case.readout_px, case.n)
    s_post, _, _ = align.unblur(A, case.stage_px, NOISE, prior_mu=case.stage_px, prior_sigma=sig)
    return dict(A=A, s_img=s_img, s_post=s_post, prec=prec, amb=amb, prior_sigma=sig,
                masked=sum(int(m.sum()) for _, m in clean))


def _ts(prefix, y, out, sigma=None):
    """Add time-course shape features of trajectory y (frames 0..4)."""
    r = shape(y, sigma)
    for k in ("onset", "step", "step_frac", "scatter", "step_contrast", "slope", "trend_r2", "persist"):
        out[f"{prefix}_{k}"] = r[k]
    out[f"{prefix}_model"] = r["model"]


# ------------------------------------------------------------------ S: spatial, per frame

def spatial(A):
    out, per = {}, {}
    for k, a in enumerate(A):
        sv = a.var() - NOISE
        lap = laplace(a)
        lv = lap.var() - 20 * NOISE  # 4-neighbour Laplacian of unit white noise has variance 20
        sm = gaussian_filter(a, 1.0)
        sob = np.hypot(sobel(sm, 0), sobel(sm, 1))
        edge = float((sob > 2 * np.median(sob)).mean())
        q = np.clip(((a - a.min()) / (np.ptp(a) + 1e-9) * 31).astype(np.uint8), 0, 31)
        glcm = graycomatrix(q, [1], [0, np.pi / 2], levels=32, symmetric=True, normed=True)
        lm = uniform_filter(a, 8)
        lvar = uniform_filter(a ** 2, 8) - lm ** 2
        hist, edges = np.histogram(lvar, 64)
        mode = edges[np.argmax(hist)]
        above = hist >= hist.max() / 2
        fwhm = edges[np.nonzero(above)[0][-1] + 1] - edges[np.nonzero(above)[0][0]]
        per.setdefault("sigvar", []).append(sv)
        per.setdefault("sharp", []).append(lv)
        per.setdefault("edge", []).append(edge)
        per.setdefault("glcm_contrast", []).append(float(graycoprops(glcm, "contrast").mean()))
        per.setdefault("glcm_homog", []).append(float(graycoprops(glcm, "homogeneity").mean()))
        per.setdefault("lvar_outlier", []).append(float((lvar > mode + 2 * fwhm).mean()))  # [cisTEM] Mo + 2 FWHM
    for name, v in per.items():
        v = np.array(v)
        scale = abs(v[0]) + 1e-9
        out[f"S_{name}_0"] = float(v[0])
        out[f"S_{name}_chg"] = float((v[-1] - v[0]) / scale)
        out[f"S_{name}_maxchg"] = float(np.abs(v - v[0]).max() / scale)
        out[f"S_{name}_slope"] = float(np.polyfit(np.arange(len(v)), v / scale, 1)[0])
    return out, per


# ------------------------------------------------------------------ T / L: temporal after registration

def _ceil_corr(a, b, na=NOISE, nb=NOISE):
    sa, sb = max(a.var() - na, 1e-9), max(b.var() - nb, 1e-9)
    c = np.sqrt(sa / (sa + na) * sb / (sb + nb))
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1] / c)


def temporal(A, s, prefix):
    B, t = align.aligned_crops(A, s)
    n = len(B)
    w = cosine_mask(B.shape[1:], 6)
    out, traj = {}, {}
    q0 = [1.0] + [_ceil_corr(B[0], B[k]) for k in range(1, n)]
    qp = [1.0] + [_ceil_corr(B[k - 1], B[k]) for k in range(1, n)]
    de = [0.0] + [float(power2d(B[k] - B[k - 1], w).mean() / (2 * NOISE) - 1) for k in range(1, n)]
    d0 = [0.0] + [float(power2d(B[k] - B[0], w).mean() / (2 * NOISE) - 1) for k in range(1, n)]
    rng = float(np.ptp(np.concatenate([B.ravel()]))) + 1e-9
    ssim = [1.0] + [float(structural_similarity(B[k - 1], B[k], data_range=rng)) for k in range(1, n)]
    traj.update(q0=q0, qpair=qp, diff_pair=de, diff0=d0, ssim=ssim)
    loss = 1 - np.array(q0)
    out[f"{prefix}_loss_max"] = float(np.maximum.accumulate(loss).max())
    out[f"{prefix}_loss_last"] = float(loss[-1])
    out[f"{prefix}_qpair_min"] = float(min(qp[1:]))
    out[f"{prefix}_ssim_min"] = float(min(ssim[1:]))
    # change relative to the series' own frame-to-frame scatter (crystals never reach Poisson; step 1)
    dp = np.array(de[1:])
    out[f"{prefix}_diffpair_max_over_med"] = float(dp.max() / (np.median(dp) + 1.0))
    out[f"{prefix}_diffpair_max_over_min"] = float(dp.max() / (dp.min() + 1.0))
    out[f"{prefix}_diff0_last"] = float(d0[-1])
    out[f"{prefix}_diff0_growth"] = float(d0[-1] / (d0[1] + 1.0))
    _ts(f"{prefix}_loss", loss, out)
    _ts(f"{prefix}_diff0", d0, out)
    # FRC bands, adjacent pairs
    lo, mi, hi, neg = [], [], [], 0
    for k in range(1, n):
        obs, exp, nr = spectra.frc(B[k - 1], B[k], NOISE)
        z = (obs - exp) * np.sqrt(np.maximum(nr / 2, 1))
        band = np.arange(len(obs)) >= 2
        th = np.array_split(np.nonzero(band)[0], 3)
        lo.append(z[th[0]].mean()); mi.append(z[th[1]].mean()); hi.append(z[th[2]].mean())
        neg += int(((obs * np.sqrt(np.maximum(nr / 2, 1))) < -3)[band].sum())
    out[f"{prefix}_frc_low_min"] = float(min(lo))
    out[f"{prefix}_frc_mid_min"] = float(min(mi))
    out[f"{prefix}_frc_high_min"] = float(min(hi))
    out[f"{prefix}_frc_neg"] = neg
    traj["frc_high"] = [0.0] + hi
    # L: locality of the change from frame 0 to the last frame (and at the largest adjacent change)
    lp = "L" if prefix == "T" else "Li"
    kk = int(np.argmax(de[1:])) + 1
    for tag, (a, b) in (("first_last", (B[0], B[-1])), ("max_pair", (B[kk - 1], B[kk]))):
        dmap = gaussian_filter((b - a) ** 2 / (2 * NOISE) - 1, 2)
        m = dmap.shape[0] // 4
        tiles = np.array([dmap[i * m:(i + 1) * m, j * m:(j + 1) * m].mean() for i in range(4) for j in range(4)])
        tiles = np.clip(tiles, 0, None)
        med = np.median(tiles)
        mad = 1.4826 * np.median(np.abs(tiles - med)) + 1e-9
        srt = np.sort(tiles)
        gini = float((2 * np.arange(1, 17) - 17) @ srt / (16 * srt.sum() + 1e-9))
        out[f"{lp}_{tag}_frac_tiles"] = float(((tiles - med) / mad > 3).mean())
        out[f"{lp}_{tag}_gini"] = gini
        out[f"{lp}_{tag}_max_over_med"] = float(tiles.max() / (med + 0.05))
    traj = {f"{prefix}_{k}": v for k, v in traj.items()}
    return out, traj, B, t


# ------------------------------------------------------------------ F: shift-invariant spectra

def anisotropy(a, k_lo, k_hi):
    """[adapted: CTFFIND4 astigmatism] mean over annuli of |sum P e^{2i theta}| / sum P in the ring band,
    minus its noise expectation; Fourier axes excluded (a gain column puts power on an axis)."""
    w = cosine_mask(a.shape, 12)
    p = power2d(a, w)
    ky = np.fft.fftfreq(a.shape[0])[:, None] * np.ones((1, a.shape[1]))
    kx = np.fft.fftfreq(a.shape[1])[None, :] * np.ones((a.shape[0], 1))
    r = np.hypot(kx, ky)
    th = np.arctan2(ky, kx)
    off_axis = (np.abs(kx) * a.shape[1] > 1.5) & (np.abs(ky) * a.shape[0] > 1.5)
    ri = np.rint(r * a.shape[0]).astype(int)
    vals = []
    for rr in range(int(k_lo * a.shape[0]), int(k_hi * a.shape[0]) + 1):
        msk = (ri == rr) & off_axis
        if msk.sum() < 12:
            continue
        c = np.abs((p[msk] * np.exp(2j * th[msk])).sum()) / p[msk].sum()
        vals.append(c - 1 / np.sqrt(msk.sum()))
    return float(np.mean(vals)) if vals else np.nan


def fourier(case, A):
    out, traj = {}, {}
    w = cosine_mask(A.shape[1:], 12)
    prof = [spectra.radial(power2d(a, w))[0] for a in A]
    nb = len(prof[0])
    bands = {"low": slice(2, nb // 4), "mid": slice(nb // 4, nb // 2), "high": slice(nb // 2, nb)}
    for b, sl in bands.items():
        v = np.array([np.log(max(p[sl].mean() / NOISE - 1, 1e-3)) for p in prof])  # log SSNR in band
        traj[f"ssnr_{b}"] = list(v - v[0])
        out[f"F_ssnr_{b}_chg"] = float(v[-1] - v[0])
        out[f"F_ssnr_{b}_maxabs"] = float(np.abs(v - v[0]).max())
        _ts(f"F_ssnr_{b}", v, out)
    # astigmatism / anisotropy in the ring band (0.05-0.25 cycles/px; for bio that is the Thon-ring band)
    an = [anisotropy(a, 0.05, 0.25) for a in A]
    traj["aniso"] = an
    out["F_aniso_0"] = an[0]
    out["F_aniso_maxchg"] = float(np.nanmax(np.abs(np.array(an) - an[0])))
    _ts("F_aniso", an, out)
    # defocus per frame (apoferritin only: step 1 showed rings are measurable only there)
    if case.specimen == "bio":
        lam = spectra.wavelength_A(case.kV)
        df, dc = [], []
        for k in range(len(A)):
            y, se, _ = spectra.ssnr_profile(A[k:k + 1])
            kA = np.arange(len(y)) / (A.shape[1] * case.pixel_A)
            f = spectra.ring_fit(y, se, kA, lam)
            df.append(f["df_nm"]); dc.append(f["dchi2"])
        traj["defocus"] = df
        out["F_df_0"] = df[0]
        out["F_df_ringstrength"] = float(np.median(dc))
        _ts("F_df", df, out, sigma=4.3)  # 4.3 nm: median error measured on the twin (step 1)
    # Bragg spots (crystals, MOF)
    if case.specimen in CRYSTALS:
        _, s = spectra.bragg_spots(A, NOISE)
        if s.shape[1]:
            ls = np.log(s / s[:1])
            traj["spots"] = list(ls.mean(1))
            out["F_spot_mean_chg"] = float(ls[-1].mean())
            out["F_spot_pair_scatter"] = float(np.median(np.abs(np.diff(ls, axis=0))))
            out["F_spot_dispersion_last"] = float(ls[-1].std())
            _ts("F_spot", ls.mean(1), out)
    return out, traj


# ------------------------------------------------------------------ P: stage log vs image

def stage(case, prep):
    A, s_img, s_post, prec = prep["A"], prep["s_img"], prep["s_post"], prep["prec"]
    out, traj = {}, {}
    gains, offs = [0.0], [0.0]
    for k in range(1, case.n):
        d, q0, q1 = align.pair_drift_scan(A, case.stage_px, NOISE, k)
        gains.append(q1 - q0)
        offs.append(float(np.hypot(*d)) * case.pixel_A / 10)
    traj["drift_gain"] = gains
    traj["drift_off_nm"] = offs
    g = np.array(gains[1:])
    out["P_drift_gain_max"] = float(g.max())
    out["P_drift_onset"] = int(np.argmax(g > 0.7) + 1) if (g > 0.7).any() else -1
    out["P_drift_npairs"] = int((g > 0.7).sum())
    out["P_drift_off_nm_at_max"] = offs[int(np.argmax(g)) + 1]
    out["P_ambiguity"] = float(max(prep["amb"].values()))
    sig = prep["prior_sigma"]
    resid = s_img - case.stage_px
    z = [float(np.hypot(*resid[k]) / np.sqrt(sig[k] ** 2 + np.nanmax(prec[k]) ** 2)) for k in range(1, case.n)]
    traj["imgshift_minus_log_px"] = [0.0] + [float(np.hypot(*resid[k])) for k in range(1, case.n)]
    out["P_imgonly_z_max"] = float(max(z))
    out["P_imgonly_resid_nm_max"] = float(np.abs(resid).max() * case.pixel_A / 10)
    out["P_post_off_px_max"] = float(np.abs(s_post - case.stage_px).max())
    return out, traj


# ------------------------------------------------------------------ D: detector defects

def detector(case, prep):
    s = prep["s_post"]
    t = align.margin(s)
    raw = case.frames
    hot, col, maps = [], [], []
    for k in range(case.n):
        ref = 1 if k == 0 else 0
        h, c, m = defects(raw[k], predicted(raw, s, k, ref), t)
        hot.append(h); col.append(c); maps.append(m)
    hj, ho = onset_jump(hot)
    cj, co = onset_jump(col)
    out = dict(D_hot_jump=hj, D_hot_onset=ho if hj > 0 else -1, D_hot_max=max(hot), D_col_jump=cj,
               D_col_onset=co if cj > 0 else -1, D_col_max=max(col), D_camera_fixed=camera_fixed(maps),
               D_saturated=int((raw >= SATURATED).sum()), D_masked=prep["masked"])
    return out, dict(hot=hot, col=col)


# ------------------------------------------------------------------ R: spectrum ratio (A1)
# [new, after Meyer, Kirkland & Saxton 2002 and CTFFIND4's background-subtracted spectrum] The specimen's own
# spectrum cancels in log(S_k / S_0); a focus change moves the Thon-ring zeros so the ratio OSCILLATES with
# frequency, while damage or misregistration make it fall SMOOTHLY. Ring MEDIANS (not means) keep Bragg spots and
# axis-aligned column power out. Fixed constants (3 SE validity, 6 rings, quadratic smooth model) are chosen a
# priori, not fitted.
R_MIN_BINS = 6


def _ring_spectra(A):
    w = cosine_mask(A.shape[1:], 12)
    ri = spectra.ring_index(A.shape[1:])
    nmax = A.shape[1] // 2
    n = np.bincount(ri.ravel(), minlength=nmax + 1)[:nmax + 1]
    idx = [np.nonzero(ri.ravel() == r)[0] for r in range(nmax + 1)]
    S, SE = [], []
    for a in A:
        p = power2d(a, w).ravel()
        tot = np.array([np.median(p[i]) if len(i) else np.nan for i in idx]) / np.log(2)  # exponential: median = mean·ln2
        S.append(tot - NOISE)
        SE.append(tot / np.sqrt(np.maximum(n / 2, 1)))       # SE of a ring median of |F|² (exponential statistics)
    keep = np.arange(nmax + 1)
    keep = (keep >= 3) & (keep <= nmax - 2)
    return np.array(S)[:, keep], np.array(SE)[:, keep], np.nonzero(keep)[0] / nmax


def _ratio_osc(S, SE, x, i, j):
    """Reduced chi² of log(S_j/S_i) about a smooth quadratic in frequency (1 = noise only), its smooth slope, and
    the fraction of rings where both spectra are measurable."""
    ok = (S[i] > 3 * SE[i]) & (S[j] > 3 * SE[j])
    if ok.sum() < R_MIN_BINS:
        return np.nan, np.nan, float(ok.mean())
    r = np.log(S[j][ok] / S[i][ok])
    var = (SE[i][ok] / S[i][ok]) ** 2 + (SE[j][ok] / S[j][ok]) ** 2
    sw = 1 / np.sqrt(var)
    c2 = np.polyfit(x[ok], r, 2, w=sw)
    chi2 = float(((r - np.polyval(c2, x[ok])) ** 2 / var).sum() / (ok.sum() - 3))
    slope = float(np.polyfit(x[ok], r, 1, w=sw)[0])
    return chi2, slope, float(ok.mean())


def ratio_spectrum(A):
    S, SE, x = _ring_spectra(A)
    n = len(A)
    to0 = [_ratio_osc(S, SE, x, 0, k) for k in range(1, n)]
    pair = [_ratio_osc(S, SE, x, k - 1, k) for k in range(1, n)]
    osc0 = np.array([t[0] for t in to0]); slope0 = np.array([t[1] for t in to0])
    oscp = np.array([t[0] for t in pair])
    out = {"R_validfrac": float(np.mean([t[2] for t in to0]))}
    traj = {"R_osc0": [1.0] + list(osc0), "R_oscpair": [1.0] + list(oscp), "R_slope0": [0.0] + list(slope0)}
    if np.all(np.isnan(osc0)):
        for k in ("osc0_max", "osc0_last", "oscpair_max", "oscpair_over_med", "slope0_last", "slope0_maxabs"):
            out[f"R_{k}"] = np.nan
        return out, traj
    out["R_osc0_max"] = float(np.nanmax(osc0))
    out["R_osc0_last"] = float(osc0[-1]) if np.isfinite(osc0[-1]) else np.nan
    out["R_oscpair_max"] = float(np.nanmax(oscp))
    out["R_oscpair_over_med"] = float(np.nanmax(oscp) / (np.nanmedian(oscp) + 1.0))
    out["R_slope0_last"] = float(slope0[-1]) if np.isfinite(slope0[-1]) else np.nan
    out["R_slope0_maxabs"] = float(np.nanmax(np.abs(slope0)))
    y = np.where(np.isfinite(traj["R_osc0"]), traj["R_osc0"], 1.0)
    _ts("R_osc0", y, out)
    return out, traj


# ------------------------------------------------------------------ Q: shape of the per-pair change (A5)
# [adapted from the team PDF §4; CUSUM idea of Cao, Zhu & Xie 2017] The per-pair excess change (0 for Poisson
# noise, already computed in temporal() on stage-cropped frames) read as a shape: about 0 everywhere (sample), one
# spike (an instrument event), or sustained (damage keeps going). The CUMULATIVE change then becomes a step for a
# spike and a trend for sustained change, so the same flat/step/trend BIC test applies. Constants 0.05 and 0.1
# (excess units) are a priori, not fitted.

def pair_shape(diff_pair, prefix):
    dp = np.asarray(diff_pair[1:], float)
    srt = np.sort(dp)[::-1]
    out = {f"{prefix}_max": float(srt[0]), f"{prefix}_min": float(srt[-1]), f"{prefix}_median": float(np.median(dp)),
           f"{prefix}_spike": float((srt[0] - srt[1]) / (abs(srt[0]) + 0.05)),
           f"{prefix}_sustain": float(srt[-1] / (abs(srt[0]) + 0.05)),
           f"{prefix}_nactive": int((dp > 0.1).sum())}
    cum = np.concatenate([[0.0], np.cumsum(np.clip(dp, 0, None))])
    _ts(f"{prefix}_cum", cum, out)
    return out


# ------------------------------------------------------------------ B: FRC progression (A6)
# [adapted from Karuppasamy et al. 2011 and Heymann 2022, after cisTEM's FSC] Radiolysis removes fine detail a
# little more with every frame, so the FRC between frame 0 and frame k should keep FALLING (a trend), and the FRC
# between adjacent frames should fall too as less detail is left. A focus step instead drops FRC(0,k) ONCE (a step)
# and leaves adjacent pairs after the step in agreement. Values are z-scores against the FRC noise expectation.

def _frc_bands(a, b):
    obs, exp, nr = spectra.frc(a, b, NOISE)
    z = (obs - exp) * np.sqrt(np.maximum(nr / 2, 1))
    th = np.array_split(np.nonzero(np.arange(len(obs)) >= 2)[0], 3)
    return [float(z[t].mean()) for t in th]


def frc_progression(A, s):
    Bc, _ = align.aligned_crops(A, s)
    n = len(Bc)
    z0 = np.array([_frc_bands(Bc[0], Bc[k]) for k in range(1, n)])          # (n-1, 3): low, mid, high
    zp = np.array([_frc_bands(Bc[k - 1], Bc[k]) for k in range(1, n)])
    out, kk = {}, np.arange(1, n)
    for j, band in enumerate(("low", "mid", "high")):
        y0, yp = z0[:, j], zp[:, j]
        scale0 = abs(y0[0]) + 1.0
        out[f"B_frc0_{band}_slope"] = float(np.polyfit(kk, y0 / scale0, 1)[0])
        out[f"B_frc0_{band}_drop"] = float((y0[0] - y0[-1]) / scale0)
        out[f"B_pair_{band}_slope"] = float(np.polyfit(kk, yp / (abs(yp[0]) + 1.0), 1)[0])
        out[f"B_pair_{band}_monofrac"] = float((np.diff(yp) < 0).mean())
        if band != "low":
            _ts(f"B_frc0_{band}", y0, out)
    traj = {"B_frc0_mid": list(z0[:, 1]), "B_frc0_high": list(z0[:, 2]), "B_pair_high": list(zp[:, 2])}
    return out, traj


# ------------------------------------------------------------------ M: metadata prior inputs

def metadata(case):
    return dict(M_specimen=case.specimen, M_kV=case.kV, M_dose_rate=case.dose_rate,
                M_dose_total=float(case.dose_at_frame[-1]), M_counts=case.counts_per_px,
                M_above_knockon=float(case.kV > KNOCK_ON_KV.get(case.specimen, np.inf)))


def extract(case):
    """All families for one series. Returns (row, trajectories) - trajectories feed the panels."""
    prep = prepare(case)
    row = dict(case=case.case, split=case.split, specimen=case.specimen, origin=case.origin or "",
               artifact=case.truth.get("artifact", ""), onset_true=case.truth.get("onset_frame", ""))
    traj = {}
    for fn in (lambda: spatial(prep["A"]), lambda: fourier(case, prep["A"]),
               lambda: temporal(prep["A"], prep["s_img"], "Ti")[:2],
               lambda: temporal(prep["A"], prep["s_post"], "T")[:2],
               lambda: stage(case, prep), lambda: detector(case, prep)):
        o, tr = fn()
        row.update(o)
        traj.update(tr)
    o, tr = ratio_spectrum(prep["A"])                                  # A1
    row.update(o); traj.update(tr)
    row.update(pair_shape(traj["T_diff_pair"], "Q"))                    # A5, stage-prior registration
    row.update(pair_shape(traj["Ti_diff_pair"], "Qi"))                  # A5, image-only registration
    o, tr = frc_progression(prep["A"], prep["s_post"])                 # A6
    row.update(o); traj.update(tr)
    o, tr = onset.onset_family(prep)                                   # step 9: onset curves (bonus)
    row.update(o); traj.update(tr)
    row.update(metadata(case))
    traj["s_img"], traj["s_post"], traj["s_log"] = prep["s_img"], prep["s_post"], case.stage_px
    return row, traj
