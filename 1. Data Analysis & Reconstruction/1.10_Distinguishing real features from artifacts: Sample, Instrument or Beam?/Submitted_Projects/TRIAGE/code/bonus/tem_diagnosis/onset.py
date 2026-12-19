"""Onset frame and contrast direction (the challenge's bonus output).

Origins
  [adapted: AtomDiffuser, Wang et al. ICCVW 2025] Their degradation model writes frame t as
      x_t = Phi(lambda_t * x_0 ; T_t)
  i.e. a per-pixel attenuation map lambda_t applied first, then a global geometric transform T_t (drift).
  They LEARN lambda_t and T_t with a U-Net; we have 5 frames and 30 labels, so we MEASURE both instead:
      T_t      -> the image shift minus the logged stage shift (drift; align.pair_drift_scan, existing)
      lambda_t -> Poisson-corrected block contrast of frame t over frame 0, on stage-registered crops
  and their scalar damage intensity  Delta_t = mean(1 - lambda_t)  (their Eq. 10).
  Their training interpolates damage LINEARLY in time (lambda_t = lambda_T * t/T); we use that as the
  "progressive" (beam) time model and compare it against a one-step (instrument knob) model.
  [adapted: teammate PDF sections 4 and 7; Maidstone, Fearnhead & Letchford 2017] step-vs-rate model choice by
  BIC on a per-frame curve with a MEASURED error bar (block bootstrap), the step position is the onset frame.
  [new] the onset is read from whichever measured curve shows the strongest step evidence; detector counts and
  drift gain keep their existing (A8) onset rules.
Nothing here uses labels; the combination rule is chosen on the simulated twin (tools/step9_onset.py).
"""
import numpy as np

from . import align


BLOCK = 8
NOISE = 1.0  # Anscombe frames: unit noise variance


# ------------------------------------------------------------------ measured per-frame curves

def _blocks(a, b=BLOCK):
    m0, m1 = (a.shape[0] // b) * b, (a.shape[1] // b) * b
    return a[:m0, :m1].reshape(m0 // b, b, m1 // b, b).swapaxes(1, 2).reshape(-1, b * b)


def contrast_curves(B, n_boot=200):
    """B: stage-registered Anscombe crops (n, h, w). Returns per-frame arrays (frame 0 first):
       lam        global contrast ratio  sqrt(sum_b sig_k(b) / sum_b sig_0(b)),  sig = block variance - noise
       lam_se     its block-bootstrap standard error
       dmg        AtomDiffuser damage intensity  mean_b(1 - clip(lam_k(b), 0, 1)) over blocks with clear contrast
       lam_disp   IQR of log lam_k(b) over those blocks (uniform change ~ small; local change ~ large)
       pair, pair_se  per adjacent pair, mean over blocks of (diff^2 / 2noise - 1)  (teammate section 4),
                      with its block standard error; pair[0] = 0
    """
    n = len(B)
    V = np.stack([_blocks(f).var(1, ddof=1) - NOISE for f in B])         # (n, nb) signal variance per block
    nb = V.shape[1]
    se_var = np.sqrt(2.0 / (BLOCK * BLOCK - 1)) * (V + NOISE)              # SE of a block variance
    clear = V[0] > 3 * se_var[0]
    idx = np.random.default_rng(0).integers(0, nb, (n_boot, nb))  # fixed seed: same SE in any run order
    lam, lam_se, dmg, disp = [1.0], [0.0], [0.0], [0.0]
    for k in range(1, n):
        num, den = np.clip(V[k], 0, None), np.clip(V[0], 0, None)
        lam.append(float(np.sqrt(num.sum() / (den.sum() + 1e-9))))
        boot = np.sqrt(num[idx].sum(1) / (den[idx].sum(1) + 1e-9))
        lam_se.append(float(boot.std()))
        if clear.sum() >= 4:
            lk = np.sqrt(np.clip(V[k][clear], 1e-6, None) / V[0][clear])
            dmg.append(float(np.mean(1 - np.clip(lk, 0, 1))))
            q75, q25 = np.percentile(np.log(lk), [75, 25])
            disp.append(float(q75 - q25))
        else:
            dmg.append(np.nan); disp.append(np.nan)
    pair, pair_se = [0.0], [0.0]
    for k in range(1, n):
        d = _blocks(B[k] - B[k - 1])
        e = (d ** 2).mean(1) / (2 * NOISE) - 1
        pair.append(float(e.mean()))
        pair_se.append(float(e.std(ddof=1) / np.sqrt(len(e))))
    return dict(lam=np.array(lam), lam_se=np.array(lam_se), dmg=np.array(dmg), lam_disp=np.array(disp),
                pair=np.array(pair), pair_se=np.array(pair_se))


# ------------------------------------------------------------------ time models with measured error bars

def step_vs_rate(y, se, floor=0.02):
    """Per-frame curve y (frame 0 = reference) with standard errors se (se[0] = 0 -> take the median of the
    others). Models, all anchored by least squares (weights 1/se^2):
       flat  : y = a                                    (nothing happens)           1 parameter
       step  : y = a (k < o),  a + d (k >= o)           (one knob turned at frame o) 3 parameters (a, d, o)
       rate  : y = a + r k                              (AtomDiffuser linear-in-time damage) 2 parameters
    BIC = chi^2 + p ln n.  An extra relative floor (2 % of the curve's range) on se keeps a perfect fit from
    giving infinite evidence. Returns model, onset (step position, -1 if step loses), signed step, and the
    evidence  dBIC = min(BIC_flat, BIC_rate) - BIC_step  (> 0 favours a step)."""
    y = np.asarray(y, float)
    n = len(y)
    se = np.asarray(se, float).copy()
    if not np.isfinite(y).all():
        return dict(model="na", onset=-1, step=np.nan, dbic=-np.inf)
    se[0] = np.median(se[1:]) if n > 1 else 1.0
    se = np.sqrt(se ** 2 + (floor * (np.ptp(y) + 1e-9)) ** 2) + 1e-12
    w = 1 / se ** 2
    k = np.arange(n)

    def wmean(v, ww):
        return (v * ww).sum() / ww.sum()

    chi_flat = (w * (y - wmean(y, w)) ** 2).sum()
    A = np.stack([np.ones(n), k], 1) * np.sqrt(w)[:, None]
    coef, *_ = np.linalg.lstsq(A, y * np.sqrt(w), rcond=None)
    chi_rate = (w * (y - coef[0] - coef[1] * k) ** 2).sum()
    best = None
    for o in range(1, n):
        a, b = y[:o], y[o:]
        ma, mb = wmean(a, w[:o]), wmean(b, w[o:])
        chi = (w[:o] * (a - ma) ** 2).sum() + (w[o:] * (b - mb) ** 2).sum()
        if best is None or chi < best[0]:
            best = (chi, o, mb - ma)
    chi_step, o, d = best
    ln = np.log(n)
    bic = dict(flat=chi_flat + ln, rate=chi_rate + 2 * ln, step=chi_step + 3 * ln)
    model = min(bic, key=bic.get)
    return dict(model=model, onset=int(o) if model == "step" else -1, onset_best=int(o), step=float(d),
                slope=float(coef[1]), dbic=float(min(bic["flat"], bic["rate"]) - bic["step"]),
                bic_flat=float(bic["flat"]), bic_rate=float(bic["rate"]), bic_step=float(bic["step"]))


def spike(pair, pair_se):
    """Teammate section 4: one big pair = instrument step at that frame. Returns (frame, z) where z is how far
    the largest pair stands above the median of the others, in combined standard errors."""
    p, s = np.asarray(pair[1:], float), np.asarray(pair_se[1:], float)
    j = int(np.argmax(p))
    rest = np.delete(p, j)
    rs = np.delete(s, j)
    z = (p[j] - np.median(rest)) / np.sqrt(s[j] ** 2 + np.median(rs) ** 2 + 1e-12)
    return j + 1, float(z)


# ------------------------------------------------------------------ one series -> onset-relevant summary

def summarize(cv, drift_gain=None, hot=None, col=None):
    """cv: contrast_curves output. Returns the row of O_ features (all label-free)."""
    out = {}
    lam = step_vs_rate(cv["lam"], cv["lam_se"])
    out.update({f"O_lam_{k}": lam[k] for k in ("model", "onset", "onset_best", "step", "slope", "dbic")})
    # cumulative pair change (a step in the scene shows as a jump in the running total of change)
    cum = np.cumsum(cv["pair"])
    cse = np.sqrt(np.cumsum(cv["pair_se"] ** 2))
    pc = step_vs_rate(cv["pair"], cv["pair_se"])
    out.update({f"O_pair_{k}": pc[k] for k in ("model", "onset_best", "dbic")})
    sp, z = spike(cv["pair"], cv["pair_se"])
    out["O_spike_frame"], out["O_spike_z"] = sp, z
    cu = step_vs_rate(cum, cse)
    out.update({f"O_cum_{k}": cu[k] for k in ("model", "onset_best", "dbic")})
    d = cv["dmg"]
    out["O_dmg_last"] = float(d[-1]) if np.isfinite(d[-1]) else np.nan
    out["O_lam_disp_max"] = float(np.nanmax(cv["lam_disp"][1:])) if np.isfinite(cv["lam_disp"][1:]).any() else np.nan
    # contrast direction across the detected step (change 6 of the teammate notes): read at the spike frame
    o = sp
    before = cv["lam"][:o].mean()
    after = cv["lam"][o:].mean()
    out["O_lam_jump"] = float(after - before)
    se = np.sqrt(np.mean(cv["lam_se"][max(o, 1):] ** 2) + 1e-12)
    out["O_lam_jump_z"] = float((after - before) / se)
    return out


def contrast_label(z, thr=3.0):
    """Plain-language contrast direction across the detected step (teammate change 6), as a HINT only, never used
    to decide the class. The teammate notes read 'drops -> focus step or astigmatism, rises -> focus change'; on
    the twin (step 9) the direction did NOT identify the knob (the only rises were astigmatism), so the label
    states the measurement and nothing more."""
    if not np.isfinite(z):
        return "not measurable"
    if z <= -thr:
        return "contrast drops at onset"
    if z >= thr:
        return "contrast rises at onset"
    return "contrast unchanged at onset"


def onset_frame(row, kind):
    """Chosen on the twin (step 9): detector -> first frame where defect counts jump and stay;
    drift -> first pair where the image leaves the stage log (P_drift_onset);
    optics (and fall-back) -> step position of the cumulative Poisson-normalised change curve (O_cum_onset_best).
    Returns -1 if nothing is measurable."""
    def pos(v):
        return int(v) if v is not None and np.isfinite(v) and v > 0 else -1
    det = [pos(v) for v, j in ((row["D_hot_onset"], row["D_hot_jump"]), (row["D_col_onset"], row["D_col_jump"])) if j > 0]
    det = min([v for v in det if v > 0], default=-1)
    cum = pos(row["O_cum_onset_best"])
    if kind == "detector":
        return det if det > 0 else cum
    if kind == "drift":
        d = pos(row["P_drift_onset"])
        return d if d > 0 else cum
    return cum


def series_curves(prep, case=None):
    """Registered crops on the stage-prior alignment, then the measured curves."""
    B, _ = align.aligned_crops(prep["A"], prep["s_post"])
    return contrast_curves(B)


def onset_family(prep):
    """O_ feature family for features.extract (not part of any model feature set)."""
    cv = series_curves(prep)
    return summarize(cv), {f"O_{k}": list(map(float, v)) for k, v in cv.items()}
