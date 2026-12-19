"""A3 physical feature extraction Phi(Y) for one conductance map (single map, no pooling, no adaptation).

Pipeline (all thresholds fixed in CFG, chosen on theory and the training fitting partition only):

1. Support: |bias| <= 60 mV and |gate| <= 28 V. The gate bound is the largest window guaranteed to lie inside every
   map's clipped gate range under the hard-level calibration bounds (|V_cnp| <= 1.3 V, lever-arm error <= 7.8 %,
   |c_nl| <= 0.13 V per filling^2, nu_max >= 3.7), so data endpoints never enter the support.
2. Preprocessing: clip negative conductance, Gaussian smoothing of 1.5 meV along bias, divide each gate column by
   its mean over the support (removes setpoint gain, column jitter and tip-glitch scale).
3. Dominant ridge E*(g): energy of the column maximum with parabolic sub-bin refinement (meV).
4. Sides: g > 0 is scanned outward with energies as measured; g < 0 is scanned outward with energies flipped
   (e -> -e) so both sides show the same pattern (A(E, -nu) = A(-E, nu) in the simulator). The outward gate
   coordinate is t = |g| in V.
5. Resets: an outward upward jump of E* from a deep negative branch (<= -8 meV) to near E_F (|e| <= 10 meV) by at
   least 10 meV across one or two column gaps, confirmed by a majority of near-E_F columns in the next 2 V and a
   majority of negative-branch columns (<= -4 meV) in the previous 2 V. t < 6 V is excluded (the symmetric peak
   pair at nu = 0 flips the argmax without a cascade reset). R1 is the first reset with t in [9, 17.5) V and R2
   the first later reset with t in [17.5, gmax] V and 6 V <= R2 - R1 <= 15 V. Missing resets are reported as
   missing, never imputed, and cycles are never joined across a missed event.
6. Plateaus: local Fermi reference e_ref1 = median E* within 2 V after R1. Plateau 1 is the run starting at the
   first post-R1 column with |E* - e_ref1| <= 4 meV; its end Q1 is the midpoint to the first column outside.
   Plateau 0 is the last run (span >= 1 V) with the same rule in 0.5 V <= t < R1; its ends A0, Q0 are midpoints.
7. Reset jump J_k = E*(first post-reset column) - E*(last pre-reset column) (adjacent columns: the bias offset
   cancels exactly and tip gating to gamma * 0.1 filling). Same-column gap S_k (diagnostic): in the last column
   before reset k, the highest secondary local maximum with flipped energy in [-5, 15] meV and height >= 10 % of
   the column maximum, minus the dominant (deep) branch energy.

Clean references use REF_CFG: the same rules on an extended |g| <= 34 V landmark support, because a template has no
clipped endpoint there and its R2 can sit at 27.5-28.5 V. Whole-support fallback summaries always use |g| <= 28 V.
A query R2 beyond 28 V is unavailable for that query (censored), never imputed.

Per-side features are averaged over the sides where available (templates are mirror symmetric by construction).
Every returned value is a finite float or NaN (unavailable). Nothing here depends on array length, endpoints,
identifiers or order of other maps.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

CFG = dict(
    emax=60.0,            # meV, bias support
    gmax=28.0,            # V, gate support for landmark detection (queries)
    gsum=28.0,            # V, gate support for whole-support fallback summaries (queries and references)
    smooth=1.5,           # meV, Gaussian sigma along bias
    tmin=6.0,             # V, no reset search closer to the gate origin
    e_deep=8.0,           # meV, old branch must be at or below -e_deep
    j_min=10.0,           # meV, minimum upward jump
    e_land=10.0,          # meV, new branch lands within +-e_land of E_F
    confirm=2.0,          # V, confirmation windows before and after a reset
    r1_win=(9.0, 17.5),   # V, outward window for R1 (nominal nu 0.95-1.84)
    r2_win=(17.5, 28.0),  # V, outward window for R2 (nominal nu 1.84-2.95)
    min_d=6.0,            # V, minimum R2 - R1
    max_d=15.0,           # V, maximum R2 - R1 (guards against a missed R2 followed by R3)
    ref_span=2.0,         # V, local Fermi reference window after R1
    pin_tol=4.0,          # meV, pinned if |E* - e_ref1| <= pin_tol
    plateau0_from=0.5,    # V, plateau-0 search starts here
    plateau0_min=1.0,     # V, minimum plateau-0 span (first to last pinned column)
    x_samples=(0.55, 0.70, 0.85),  # fractions of cycle 1 for branch energies
    l_in=5.0,             # meV, central window for weight fraction L
    a_lo=5.0, a_hi=40.0,  # meV, asymmetry windows (a_lo, a_hi] on each side of E_F
    up_win=(-5.0, 15.0),  # meV, window for the upcoming branch in the pre-reset column (flipped energy)
    up_rel=0.10,          # secondary peak height relative to column maximum
    pin_abs=4.0,          # meV, fixed-reference pinned threshold for the fallback summary
)

SIDE_FEATURES = ("R1", "R2", "D1", "W1", "B0", "W0", "P1", "b0", "w0", "rr", "epin", "e55", "e70", "e85",
                 "de55", "de70", "de85", "dep1", "dep2", "J1", "J2", "S1", "S2", "La", "Lb", "Aa", "Ab")
FALLBACK_FEATURES = ("pinfrac", "medabsE", "Lall", "Aall")
ALL_FEATURES = SIDE_FEATURES + FALLBACK_FEATURES
NAN = float("nan")
REF_CFG = dict(CFG, gmax=34.0, r2_win=(17.5, 34.0))


def prepare(bias, gate, didv, cfg=CFG):
    """Support restriction, clipping, bias smoothing and column normalization. Returns E, G (ascending), M."""
    bias = np.asarray(bias, dtype=float)
    gate = np.asarray(gate, dtype=float)
    D = np.asarray(didv, dtype=float)
    if D.ndim != 2 or D.shape != (bias.size, gate.size):
        raise ValueError("didv must have shape (bias, gate)")
    ob = np.argsort(bias, kind="stable")
    og = np.argsort(gate, kind="stable")
    bias, gate, D = bias[ob], gate[og], D[np.ix_(ob, og)]
    sb = np.abs(bias) <= cfg["emax"]
    sg = (np.abs(gate) <= cfg["gmax"]) & np.isfinite(gate)
    E, G = bias[sb], gate[sg]
    M = np.clip(np.nan_to_num(D[np.ix_(sb, sg)], nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    if E.size < 5 or G.size == 0:
        return E, G[:0], M[:, :0]
    db = float(np.median(np.diff(E)))
    if not db > 0:
        return E, G[:0], M[:, :0]
    M = gaussian_filter1d(M, cfg["smooth"] / db, axis=0, mode="nearest")
    m = M.mean(axis=0)
    ok = np.isfinite(m) & (m > 1e-12 * max(float(np.max(m, initial=0.0)), 1e-300))
    return E, G[ok], M[:, ok] / m[ok]


def _refine(E, y, k):
    """Parabolic sub-bin position of a local maximum at index k of y on grid E."""
    if 0 < k < len(y) - 1:
        den = y[k - 1] - 2 * y[k] + y[k + 1]
        if den < 0:
            d = float(np.clip(0.5 * (y[k - 1] - y[k + 1]) / den, -0.5, 0.5))
            step = E[k + 1] - E[k] if d > 0 else E[k] - E[k - 1]
            return float(E[k] + d * step)
    return float(E[k])


def ridge(E, M):
    """Dominant peak energy per column (meV)."""
    k = np.argmax(M, axis=0)
    return np.array([_refine(E, M[:, j], int(k[j])) for j in range(M.shape[1])])


def _frac(mask):
    return float(np.mean(mask)) if len(mask) else 0.0


def _is_reset(t, e, i, j, cfg):
    """Upward jump from a deep negative branch at column i to near E_F at column j, confirmed on both sides."""
    if t[i] < cfg["tmin"] or e[i] > -cfg["e_deep"]:
        return False
    if e[j] - e[i] < cfg["j_min"] or abs(e[j]) > cfg["e_land"]:
        return False
    after = (t > t[j]) & (t <= t[j] + cfg["confirm"])
    before = (t < t[i]) & (t >= t[i] - cfg["confirm"])
    if not after.any() or not before.any():
        return False
    return (_frac(np.abs(e[after]) <= cfg["e_land"]) >= 0.5
            and _frac(e[before] <= -0.5 * cfg["e_deep"]) >= 0.5)


def find_resets(t, e, cfg=CFG):
    """Outward reset list [(R, i_pre, j_post)] for one side with outward coordinate t and flipped energies e.

    A one-column bracket (i, i+1) is preferred; a two-column bracket (i, i+2) is accepted only when neither
    (i, i+1) nor (i+1, i+2) is a reset (transition column resolved on neither branch)."""
    out = []
    i, n = 0, len(t)
    while i < n - 1:
        if _is_reset(t, e, i, i + 1, cfg):
            out.append((0.5 * (t[i] + t[i + 1]), i, i + 1))
            i += 1
        elif i + 2 < n and not _is_reset(t, e, i + 1, i + 2, cfg) and _is_reset(t, e, i, i + 2, cfg):
            out.append((0.5 * (t[i] + t[i + 2]), i, i + 2))
            i += 2
        else:
            i += 1
    return out


def _runs(mask):
    """Maximal runs of True as (first, last) index pairs."""
    runs, start = [], None
    for idx, m in enumerate(mask):
        if m and start is None:
            start = idx
        if not m and start is not None:
            runs.append((start, idx - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def _secondary(E, y, sign, cfg):
    """Highest local maximum with flipped energy in up_win and height >= up_rel * max(y); flipped energy or NaN."""
    k = np.where((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]))[0] + 1
    if not k.size:
        return NAN
    ef = sign * E[k]
    ok = (ef >= cfg["up_win"][0]) & (ef <= cfg["up_win"][1]) & (y[k] >= cfg["up_rel"] * y.max())
    if not ok.any():
        return NAN
    kk = k[ok][np.argmax(y[k[ok]])]
    return sign * _refine(E, y, int(kk))


def side_features(E, G, M, estar, sign, cfg=CFG):
    """Feature dict for one side (sign=+1 for g > 0, -1 for g < 0); NaN where unresolved."""
    f = dict.fromkeys(SIDE_FEATURES, NAN)
    idx = np.where(G > 0)[0] if sign > 0 else np.where(G < 0)[0][::-1]
    if idx.size < 4:
        return f, []
    t, e = sign * G[idx], sign * estar[idx]
    resets = find_resets(t, e, cfg)
    r1 = next((r for r in resets if cfg["r1_win"][0] <= r[0] < cfg["r1_win"][1]), None)
    r2 = None
    if r1 is not None:
        r2 = next((r for r in resets if r[0] > r1[0] and cfg["r2_win"][0] <= r[0] <= cfg["r2_win"][1]
                   and cfg["min_d"] <= r[0] - r1[0] <= cfg["max_d"]), None)
        # Never join cycles across a missed event: any reset between R1 and R2 invalidates R2.
        if r2 is not None and any(r1[0] < r[0] < r2[0] for r in resets):
            r2 = None
    for r, key in ((r1, "1"), (r2, "2")):
        if r is not None:
            f["R" + key] = r[0]
            f["dep" + key] = float(e[r[1]])
            f["J" + key] = float(e[r[2]] - e[r[1]])
            up = _secondary(E, M[:, idx[r[1]]], sign, cfg)
            f["S" + key] = up - float(e[r[1]]) if np.isfinite(up) else NAN
    if r1 is None:
        return f, resets
    R1 = r1[0]
    nxt = [r[0] for r in resets if r[0] > R1]
    stop = min(nxt) if nxt else np.inf
    post = (t > R1) & (t <= R1 + cfg["ref_span"]) & (t < stop)
    if not post.any():
        return f, resets
    eref = float(np.median(e[post]))
    f["epin"] = eref
    _plateau0(f, t, e, r1, eref, cfg)
    if r2 is None:
        return f, resets
    R2 = r2[0]
    D1 = R2 - R1
    f["D1"], f["rr"] = D1, R1 / R2
    for absolute, rel in (("B0", "b0"), ("W0", "w0")):
        if np.isfinite(f[absolute]):
            f[rel] = f[absolute] / D1
    cyc = np.arange(r1[2], r2[1] + 1)          # columns strictly inside (R1, R2)
    if cyc.size < 3:
        return f, resets
    tc, ec = t[cyc], e[cyc]
    pinned = np.abs(ec - eref) <= cfg["pin_tol"]
    if not pinned[0]:
        f["W1"] = 0.0
    else:
        last = _runs(pinned)[0][1]
        f["W1"] = 0.5 * (tc[last] + tc[last + 1]) - R1 if last < cyc.size - 1 else NAN
    for x, a, d in zip(cfg["x_samples"], ("e55", "e70", "e85"), ("de55", "de70", "de85")):
        ts = R1 + x * D1
        if tc[0] <= ts <= tc[-1]:
            f[a] = float(np.interp(ts, tc, ec))
            f[d] = f[a] - eref
    xc = (tc - R1) / D1
    cols = idx[cyc]
    tot = M[:, cols].sum(axis=0)
    L = M[np.abs(E) <= cfg["l_in"]][:, cols].sum(axis=0) / tot
    ep = sign * E
    ip = M[(ep > cfg["a_lo"]) & (ep <= cfg["a_hi"])][:, cols].sum(axis=0)
    im = M[(ep < -cfg["a_lo"]) & (ep >= -cfg["a_hi"])][:, cols].sum(axis=0)
    A = (ip - im) / np.where(ip + im > 0, ip + im, np.nan)
    for half, (lk, ak) in ((xc < 0.5, ("La", "Aa")), (xc >= 0.5, ("Lb", "Ab"))):
        if half.any():
            f[lk] = float(np.mean(L[half]))
            f[ak] = float(np.nanmean(A[half])) if np.isfinite(A[half]).any() else NAN
    if np.isfinite(f["W1"]):
        f["P1"] = f["W1"] / D1
    return f, resets


def _plateau0(f, t, e, r1, eref, cfg):
    """Plateau 0 before R1 with the local reference: sets B0 = R1 - Q0 and W0 = Q0 - A0 (V) when resolved."""
    pre = (t >= cfg["plateau0_from"]) & (np.arange(t.size) <= r1[1])
    pidx = np.where(pre)[0]
    if pidx.size < 2:
        return
    mask = np.abs(e[pidx] - eref) <= cfg["pin_tol"]
    runs = [(a, b) for a, b in _runs(mask) if t[pidx[b]] - t[pidx[a]] >= cfg["plateau0_min"]]
    if not runs:
        return
    a, b = runs[-1]
    ia, ib = pidx[a], pidx[b]
    if ib < r1[1]:
        q0 = 0.5 * (t[ib] + t[ib + 1])
        f["B0"] = r1[0] - q0
        if ia > 0 and pre[ia - 1]:
            f["W0"] = q0 - 0.5 * (t[ia - 1] + t[ia])


def fallback_features(E, G, M, estar, cfg=CFG):
    """Frozen whole-support summaries defined for every map and template."""
    keep = np.abs(G) <= cfg["gsum"]
    G, M, estar = G[keep], M[:, keep], estar[keep]
    if G.size == 0:
        return dict.fromkeys(FALLBACK_FEATURES, NAN)
    tot = M.sum(axis=0)
    L = M[np.abs(E) <= cfg["l_in"]].sum(axis=0) / tot
    sgn = np.sign(G)
    out = {"pinfrac": float(np.mean(np.abs(estar) <= cfg["pin_abs"])),
           "medabsE": float(np.median(np.abs(estar))),
           "Lall": float(np.mean(L))}
    a = []
    for j in np.where(sgn != 0)[0]:
        ep = sgn[j] * E
        ip = M[(ep > cfg["a_lo"]) & (ep <= cfg["a_hi"]), j].sum()
        im = M[(ep < -cfg["a_lo"]) & (ep >= -cfg["a_hi"]), j].sum()
        if ip + im > 0:
            a.append((ip - im) / (ip + im))
    out["Aall"] = float(np.mean(a)) if a else NAN
    return out


def extract(bias, gate, didv, cfg=CFG, details=False):
    """Feature dict for one map. With details=True also returns per-side values and reset lists."""
    E, G, M = prepare(bias, gate, didv, cfg)
    if G.size == 0:
        f = dict.fromkeys(ALL_FEATURES, NAN)
        return (f, {}) if details else f
    estar = ridge(E, M)
    sides, info = {}, {}
    for sign in (1, -1):
        sides[sign], info[sign] = side_features(E, G, M, estar, sign, cfg)
    f = {}
    for k in SIDE_FEATURES:
        vals = [sides[s][k] for s in (1, -1) if np.isfinite(sides[s][k])]
        f[k] = float(np.mean(vals)) if vals else NAN
    f.update(fallback_features(E, G, M, estar, cfg))
    if details:
        return f, dict(sides=sides, resets=info, E=E, G=G, estar=estar)
    return f


def mirror_ratio(Rp1, Rm1, Rp2, Rm2):
    """Diagnostic only: (R1+ - R1-)/(R2+ - R2-) = nu1/nu2 for g = g0 + s nu + c nu^2 with mirrored landmarks.

    Arguments are signed gate coordinates (V). Kept out of the primary inference (symmetry dependent)."""
    den = Rp2 - Rm2
    return (Rp1 - Rm1) / den if den != 0 else NAN
