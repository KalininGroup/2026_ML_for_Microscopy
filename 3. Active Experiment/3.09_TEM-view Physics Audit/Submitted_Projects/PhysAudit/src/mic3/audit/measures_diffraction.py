"""Diffraction-domain measures (SAED spot geometry, spot-family intensities, Friedel symmetry) and theory helpers.

Black-box only: every number comes from ``acq.arrays['pattern']`` and the reported calibration
``k_per_px_invA`` (k = 1/d, 1/Å). Extractors here are numpy/scipy-only and self-contained so the ``repro``
strings can embed them verbatim (see ``_helper_source``).

Conventions: g = 1/d (not 2 pi/d); kinematical intensity I_g ~ |F_g|^2 exp(-B g^2 / 2) since the
Debye-Waller amplitude factor is exp(-B s^2) with s = sin(theta)/lambda = g/2.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from mic3 import physics
from mic3.audit.expr import FUNCTIONS
from mic3.audit.measures import MeasureResult, measure


# ---------------------------------------------------------------------------------------------------------
# Pure extractors (self-contained; copied into standalone repro scripts)
# ---------------------------------------------------------------------------------------------------------
def dp_center(pattern, box=7):
    """Direct-beam centre (y, x) px: background-subtracted centroid around the brightest pixel near the middle."""
    a = np.asarray(pattern, dtype=float)
    ny, nx = a.shape
    sub = a[ny // 4: 3 * ny // 4, nx // 4: 3 * nx // 4]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    iy, ix = iy + ny // 4, ix + nx // 4
    h = box // 2
    y0, x0 = max(0, iy - h), max(0, ix - h)
    w = a[y0: iy + h + 1, x0: ix + h + 1]
    w = np.clip(w - w.min(), 0, None)
    yy, xx = np.indices(w.shape)
    s = w.sum()
    return (float((yy * w).sum() / s + y0), float((xx * w).sum() / s + x0))


def refine_peak(a, y, x, box=2):
    """Sub-pixel peak position: centroid of (window - window minimum) in a (2 box + 1)^2 window."""
    ny, nx = a.shape
    y0, y1, x0, x1 = max(0, y - box), min(ny, y + box + 1), max(0, x - box), min(nx, x + box + 1)
    w = a[y0:y1, x0:x1].astype(float)
    w = np.clip(w - w.min(), 0, None)
    s = w.sum()
    if s <= 0:
        return float(y), float(x)
    yy, xx = np.indices(w.shape)
    return float((yy * w).sum() / s + y0), float((xx * w).sum() / s + x0)


def spot_intensity(a, y, x, disk_px=2):
    """Integrated spot intensity: disk sum minus median of the surrounding annulus x disk area."""
    yy, xx = np.indices(a.shape)
    d2 = (yy - y) ** 2 + (xx - x) ** 2
    disk = d2 <= disk_px ** 2
    ann = (d2 > (disk_px + 1) ** 2) & (d2 <= (disk_px + 3) ** 2)
    return float(a[disk].sum() - np.median(a[ann]) * disk.sum())


def family_spots(pattern, k_per_px, g, rel_win=0.05, min_sep_px=3, rel_threshold=1e-6, disk_px=3,
                 center=None):
    """Bragg spots whose |k| lies within rel_win * g of g (1/Å).

    Local maxima (maximum filter of size 2*min_sep_px+1, above rel_threshold x pattern max) in the annulus are
    refined to sub-pixel centroids. Returns a list of dicts with kx, ky, k (1/Å), intensity (disk minus
    annulus background) and px (y, x), sorted by decreasing intensity, plus the centre used.
    """
    a = np.asarray(pattern, dtype=float)
    cy, cx = dp_center(a) if center is None else center
    mx = ndimage.maximum_filter(a, size=2 * min_sep_px + 1)
    mn = ndimage.minimum_filter(a, size=2 * min_sep_px + 1)
    yy, xx = np.indices(a.shape)
    kr = np.hypot(yy - cy, xx - cx) * k_per_px
    cand = np.argwhere((a == mx) & (a > mn) & (np.abs(kr - g) < rel_win * g) & (a > rel_threshold * a.max()))
    ny, nx = a.shape
    out = []
    for y, x in cand:
        if y < 3 or x < 3 or y > ny - 4 or x > nx - 4:
            continue
        inten = spot_intensity(a, int(y), int(x), disk_px)
        if not inten > 0:
            continue
        ry, rx = refine_peak(a, int(y), int(x))
        kx, ky = (rx - cx) * k_per_px, (ry - cy) * k_per_px
        out.append({"kx": kx, "ky": ky, "k": math.hypot(kx, ky), "intensity": inten, "px": (int(y), int(x))})
    out.sort(key=lambda p: -p["intensity"])
    return out, (cy, cx)


def family_g(spots, n_top=None, min_frac=0.1):
    """Mean |g| (1/Å) of a spot family using the strongest spots (>= min_frac x strongest) and its std error.

    The centre bias cancels between Friedel mates, so the mean radius over a symmetric family is robust.
    """
    if not spots:
        return float("nan"), float("nan"), 0
    imax = spots[0]["intensity"]
    sel = [s for s in spots if s["intensity"] >= min_frac * imax]
    if n_top:
        sel = sel[:n_top]
    k = np.array([s["k"] for s in sel])
    err = float(k.std(ddof=1) / math.sqrt(len(k))) if len(k) > 1 else float("nan")
    return float(k.mean()), err, len(k)


def family_intensity(spots, n_top):
    """Mean integrated intensity of the n_top strongest spots of a family (a.u.)."""
    if not spots:
        return float("nan")
    return float(np.mean([s["intensity"] for s in spots[:n_top]]))


def friedel_asymmetry_family(spots, k_tol):
    """Pair each spot g with -g (centroid distance < k_tol, 1/Å); return list of (I+ - I-)/(I+ + I-)."""
    out, used = [], set()
    for i, p in enumerate(spots):
        if i in used:
            continue
        best, bd = None, k_tol
        for j, q in enumerate(spots):
            if j == i or j in used:
                continue
            dd = math.hypot(p["kx"] + q["kx"], p["ky"] + q["ky"])
            if dd < bd:
                best, bd = j, dd
        if best is not None:
            used |= {i, best}
            q = spots[best]
            s = p["intensity"] + q["intensity"]
            out.append((p["intensity"] - q["intensity"]) / s if s else 0.0)
    return out


def all_spots(pattern, k_per_px, k_min, k_max, n_max=40, min_sep_px=4, disk_px=3, center=None):
    """Strongest Bragg spots with k_min < |k| < k_max (1/Å), sub-pixel refined, sorted by intensity."""
    a = np.asarray(pattern, dtype=float)
    cy, cx = dp_center(a) if center is None else center
    mx = ndimage.maximum_filter(a, size=2 * min_sep_px + 1)
    mn = ndimage.minimum_filter(a, size=2 * min_sep_px + 1)
    yy, xx = np.indices(a.shape)
    kr = np.hypot(yy - cy, xx - cx) * k_per_px
    cand = np.argwhere((a == mx) & (a > mn) & (kr > k_min) & (kr < k_max))
    ny, nx = a.shape
    out = []
    for y, x in cand:
        if y < 4 or x < 4 or y > ny - 5 or x > nx - 5:
            continue
        inten = spot_intensity(a, int(y), int(x), disk_px)
        if not inten > 0:
            continue
        ry, rx = refine_peak(a, int(y), int(x))
        kx, ky = (rx - cx) * k_per_px, (ry - cy) * k_per_px
        out.append({"kx": kx, "ky": ky, "k": math.hypot(kx, ky), "intensity": inten, "px": (int(y), int(x))})
    out.sort(key=lambda p: -p["intensity"])
    return out[:n_max], (cy, cx)


def allowed_g_values(a_A, lattice, g_max):
    """Sorted distinct |g| (1/Å) of reflections allowed kinematically up to g_max.

    lattice: 'fcc' (h,k,l unmixed), 'diamond' (fcc and not h+k+l = 4n+2 for all-even), 'sc' (all),
    'hex2d' (graphene in-plane (h k): 2/(sqrt3 a) sqrt(h^2+hk+k^2)).
    """
    vals = set()
    n = int(g_max * a_A * 2) + 2
    rng = range(-n, n + 1)
    if lattice == "hex2d":
        for h in rng:
            for k in rng:
                if h or k:
                    g = 2.0 / (math.sqrt(3.0) * a_A) * math.sqrt(h * h + h * k + k * k)
                    if g <= g_max:
                        vals.add(round(g, 9))
        return sorted(vals)
    for h in rng:
        for k in rng:
            for l in rng:
                if not (h or k or l):
                    continue
                par = {h % 2, k % 2, l % 2}
                if lattice in ("fcc", "diamond") and len(par) != 1:
                    continue
                if lattice == "diamond" and par == {0} and (h + k + l) % 4 == 2:
                    continue
                g = math.sqrt(h * h + k * k + l * l) / a_A
                if g <= g_max:
                    vals.add(round(g, 9))
    return sorted(vals)


def lattice_scale_ratio(spots, allowed):
    """Median over spots of |g_measured| / nearest allowed |g| and the per-spot list (ratio, g_allowed)."""
    al = np.asarray(allowed)
    per = []
    for s in spots:
        ga = float(al[np.argmin(np.abs(al - s["k"]))])
        per.append((s["k"] / ga, ga))
    r = np.array([p[0] for p in per])
    if r.size == 0:
        return float("nan"), float("nan"), per
    mad = float(np.median(np.abs(r - np.median(r)))) * 1.4826
    return float(np.median(r)), mad / math.sqrt(r.size), per


def inner_family_g(spots, rel_tol=0.03, min_frac=0.2):
    """Mean |g| (1/Å) of the innermost family among strong spots (intensity >= min_frac x strongest)."""
    if not spots:
        return float("nan"), 0
    imax = max(s["intensity"] for s in spots)
    ks = sorted(s["k"] for s in spots if s["intensity"] >= min_frac * imax)
    fam = [k for k in ks if k <= ks[0] * (1 + rel_tol)]
    return float(np.mean(fam)), len(fam)


# ---------------------------------------------------------------------------------------------------------
# Theory helpers for prediction expressions
# ---------------------------------------------------------------------------------------------------------
def cubic_g(a_A, h, k, l):
    """|g| = sqrt(h^2 + k^2 + l^2) / a (1/Å) for a cubic lattice."""
    return math.sqrt(h * h + k * k + l * l) / a_A


def hex_g(a_A, h, k):
    """|g| for an in-plane hexagonal reflection (h k .): (2 / (sqrt(3) a)) sqrt(h^2 + h k + k^2) (1/Å)."""
    return 2.0 / (math.sqrt(3.0) * a_A) * math.sqrt(h * h + h * k + k * k)


def _debye_B(T_K, theta_D_K, mass_amu):
    """Debye-model B = 8 pi^2 <u_x^2> (Å^2) incl. zero-point motion (self-contained copy of physics.debye_waller_B)."""
    from scipy import integrate as _int
    h, kb, amu = 6.62607015e-34, 1.380649e-23, 1.66053906660e-27
    x = theta_D_K / T_K
    phi = _int.quad(lambda t: t / math.expm1(t) if t > 0 else 1.0, 0, x)[0] / x
    return 6 * h ** 2 / (mass_amu * amu * kb * theta_D_K) * (phi / x + 0.25) * 1e20


def dw_delta_B(T1, T0, theta_D, mass_amu):
    """B(T1) - B(T0) (Å^2) in the Debye model (zero-point motion included)."""
    return physics.debye_waller_B(T1, theta_D, mass_amu) - physics.debye_waller_B(T0, theta_D, mass_amu)


FUNCTIONS.update({"cubic_g": cubic_g, "hex_g": hex_g, "dw_delta_B": dw_delta_B})


# ---------------------------------------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------------------------------------
def _kpp(acq):
    k = acq.calibration.get("k_per_px_invA")
    if k is None:
        raise ValueError("diffraction acquisition has no k_per_px_invA calibration")
    return float(k)


def _edge_k(acq):
    """|k| (1/Å) a few pixels inside the detector edge: spots beyond it are excluded (runner 'nyquist' key)."""
    n = min(acq.image.shape)
    return _kpp(acq) * (n // 2 - 4)


def _helper_source() -> str:
    """Source of the pure extractors, brace-escaped for str.format, prepended to every repro block."""
    import inspect
    src = "\n\n".join(inspect.getsource(f) for f in (dp_center, refine_peak, spot_intensity, family_spots, family_g,
                                                      family_intensity, friedel_asymmetry_family, all_spots,
                                                      allowed_g_values, lattice_scale_ratio, inner_family_g,
                                                      _debye_B))
    return src.replace("{", "{{").replace("}", "}}") + "\n\n"


_H = _helper_source()


@measure("spot_family_g", "1/Å",
         "mean |g| (1/Å, g = 1/d) of the Bragg-spot family near g_expected, sub-pixel centroids, reported calibration",
         modes=("diff",), required_args=("g_expected",),
         repro=_H + "pat = acq.arrays['pattern']; kpp = cal['k_per_px_invA']\n"
               "spots, c = family_spots(pat, kpp, {g_expected})\n"
               "value = family_g(spots)[0]")
def _spot_family_g(acq, ref, a):
    kpp = _kpp(acq)
    spots, c = family_spots(acq.arrays["pattern"], kpp, a["g_expected"], rel_win=a.get("rel_win", 0.05))
    g, err, n = family_g(spots)
    # sub-pixel centroid quantisation: assume >= 0.1 px systematic floor
    floor = 0.1 * kpp
    unc = math.hypot(err if err == err else 0.0, floor)
    return MeasureResult(g, "1/Å", uncertainty=unc, k_feature=a["g_expected"],
                         extras={"n_spots": n, "k_per_px": kpp, "center_px": c, "k_nyquist": _edge_k(acq),
                                 "spots": [{"k": s["k"], "I": s["intensity"]} for s in spots[:12]]})


@measure("spot_family_intensity_ratio", "1",
         "mean integrated intensity of the n_top strongest spots of family g, divided by the same in a reference shot",
         modes=("diff",), needs_reference=True, required_args=("g", "n_top"),
         repro=_H + "i1 = family_intensity(family_spots(acq.arrays['pattern'], cal['k_per_px_invA'], {g})[0], {n_top})\n"
               "i0 = family_intensity(family_spots(ref.arrays['pattern'], ref.meta['calibration']['k_per_px_invA'], {g})[0], {n_top})\n"
               "value = i1 / i0")
def _family_ratio(acq, ref, a):
    s1, _ = family_spots(acq.arrays["pattern"], _kpp(acq), a["g"])
    s0, _ = family_spots(ref.arrays["pattern"], _kpp(ref), a["g"])
    i1, i0 = family_intensity(s1, a["n_top"]), family_intensity(s0, a["n_top"])
    return MeasureResult(i1 / i0, "1", k_feature=a["g"],
                         extras={"I": i1, "I_ref": i0, "n": len(s1[:a["n_top"]]), "n_ref": len(s0[:a["n_top"]]),
                                 "k_nyquist": _edge_k(acq)})


@measure("dw_delta_B_eff", "Å^2",
         "effective B(T) - B(T_ref) = -2 ln(I_g / I_g,ref) / g^2 (Å^2) from one spot family vs a reference shot",
         modes=("diff",), needs_reference=True, required_args=("g", "n_top"),
         repro=_H + "i1 = family_intensity(family_spots(acq.arrays['pattern'], cal['k_per_px_invA'], {g})[0], {n_top})\n"
               "i0 = family_intensity(family_spots(ref.arrays['pattern'], ref.meta['calibration']['k_per_px_invA'], {g})[0], {n_top})\n"
               "value = -2 * math.log(i1 / i0) / {g} ** 2")
def _dw_dB(acq, ref, a):
    s1, _ = family_spots(acq.arrays["pattern"], _kpp(acq), a["g"])
    s0, _ = family_spots(ref.arrays["pattern"], _kpp(ref), a["g"])
    i1, i0 = family_intensity(s1, a["n_top"]), family_intensity(s0, a["n_top"])
    v = -2 * math.log(i1 / i0) / a["g"] ** 2 if i1 > 0 and i0 > 0 else float("nan")
    return MeasureResult(v, "Å^2", k_feature=a["g"],
                         extras={"I": i1, "I_ref": i0, "ratio": i1 / i0 if i0 else None,
                                 "T": acq.meta.get("specimen_temperature_K"),
                                 "T_ref": ref.meta.get("specimen_temperature_K"), "k_nyquist": _edge_k(acq)})


@measure("spot_family_relative_intensity", "1",
         "mean integrated intensity of family g (n_top strongest) / that of family g_ref in the same pattern",
         modes=("diff",), required_args=("g", "n_top", "g_ref", "n_top_ref"),
         repro=_H + "pat = acq.arrays['pattern']; kpp = cal['k_per_px_invA']\n"
               "value = family_intensity(family_spots(pat, kpp, {g})[0], {n_top}) / "
               "family_intensity(family_spots(pat, kpp, {g_ref})[0], {n_top_ref})")
def _family_rel(acq, ref, a):
    pat, kpp = acq.arrays["pattern"], _kpp(acq)
    s1, c = family_spots(pat, kpp, a["g"])
    s0, _ = family_spots(pat, kpp, a["g_ref"])
    i1, i0 = family_intensity(s1, a["n_top"]), family_intensity(s0, a["n_top_ref"])
    return MeasureResult(i1 / i0, "1", k_feature=max(a["g"], a["g_ref"]),
                         extras={"I": i1, "I_ref": i0, "k_nyquist": _edge_k(acq),
                                 "pattern_sum": float(np.sum(pat))})


@measure("spot_family_fraction", "1",
         "fraction of total pattern intensity in the n_top strongest spots of family g (disk-integrated)",
         modes=("diff",), required_args=("g", "n_top"),
         repro=_H + "pat = acq.arrays['pattern']\n"
               "value = family_intensity(family_spots(pat, cal['k_per_px_invA'], {g})[0], {n_top}) * {n_top} / pat.sum()")
def _family_frac(acq, ref, a):
    pat, kpp = acq.arrays["pattern"], _kpp(acq)
    s1, c = family_spots(pat, kpp, a["g"])
    i1 = family_intensity(s1, a["n_top"])
    return MeasureResult(i1 * a["n_top"] / float(pat.sum()), "1", k_feature=a["g"],
                         extras={"I": i1, "total": float(pat.sum()), "k_nyquist": _edge_k(acq)})


@measure("friedel_family_max_asymmetry", "1",
         "max |I(g)-I(-g)|/(I(g)+I(-g)) over Friedel pairs of the spot family near g (1/Å)",
         modes=("diff",), required_args=("g",),
         repro=_H + "spots, c = family_spots(acq.arrays['pattern'], cal['k_per_px_invA'], {g})\n"
               "value = max(abs(x) for x in friedel_asymmetry_family(spots, 3 * cal['k_per_px_invA']))")
def _friedel_family(acq, ref, a):
    kpp = _kpp(acq)
    spots, c = family_spots(acq.arrays["pattern"], kpp, a["g"])
    imax = spots[0]["intensity"] if spots else 0
    spots = [s for s in spots if s["intensity"] >= a.get("min_frac", 0.05) * imax]
    asy = friedel_asymmetry_family(spots, 3 * kpp)
    v = max((abs(x) for x in asy), default=float("nan"))
    return MeasureResult(v, "1", k_feature=a["g"], extras={"asymmetries": asy, "n_pairs": len(asy),
                                                           "k_nyquist": _edge_k(acq)})


@measure("lattice_scale_ratio", "1",
         "median over the n_top strongest spots of |g_meas| / nearest kinematically allowed |g| for lattice a_A",
         modes=("diff",), required_args=("a_A", "lattice", "n_top"),
         repro=_H + "pat = acq.arrays['pattern']; kpp = cal['k_per_px_invA']; kmax = kpp * (min(pat.shape) // 2 - 4)\n"
               "spots, c = all_spots(pat, kpp, 0.1, kmax, n_max={n_top})\n"
               "value = lattice_scale_ratio(spots, allowed_g_values({a_A}, {lattice}, 1.3 * kmax))[0]")
def _lattice_scale(acq, ref, a):
    pat, kpp = acq.arrays["pattern"], _kpp(acq)
    kmax = _edge_k(acq)
    spots, c = all_spots(pat, kpp, a.get("k_min", 0.1), kmax, n_max=a["n_top"])
    v, err, per = lattice_scale_ratio(spots, allowed_g_values(a["a_A"], a["lattice"], 1.3 * kmax))
    return MeasureResult(v, "1", uncertainty=math.hypot(err if err == err else 0, 0.1 * kpp / max(min(
        (s["k"] for s in spots), default=1), 1e-9)), k_feature=None,
        extras={"k_per_px": kpp, "center_px": c, "n_spots": len(spots),
                "per_spot": [{"k": s["k"], "ratio": r, "g_allowed": g, "I": s["intensity"]}
                             for s, (r, g) in zip(spots, per)]})


@measure("inner_family_g", "1/Å",
         "mean |g| (1/Å) of the innermost strong Bragg-spot family, measured with the reported calibration",
         modes=("diff",), required_args=("n_top",),
         repro=_H + "pat = acq.arrays['pattern']; kpp = cal['k_per_px_invA']; kmax = kpp * (min(pat.shape) // 2 - 4)\n"
               "spots, c = all_spots(pat, kpp, 0.1, kmax, n_max={n_top})\n"
               "value = inner_family_g(spots)[0]")
def _inner_g(acq, ref, a):
    pat, kpp = acq.arrays["pattern"], _kpp(acq)
    spots, c = all_spots(pat, kpp, a.get("k_min", 0.1), _edge_k(acq), n_max=a["n_top"])
    g, n = inner_family_g(spots)
    return MeasureResult(g, "1/Å", uncertainty=0.1 * kpp, k_feature=g,
                         extras={"n_family": n, "k_per_px": kpp, "k_nyquist": _edge_k(acq),
                                 "calibration": dict(acq.calibration)})


@measure("dw_ratio_to_debye", "1",
         "[-2 ln(I_g/I_g,ref) / g^2] / [B_Debye(T) - B_Debye(T_ref)] with T from each shot's specimen_temperature_K",
         modes=("diff",), needs_reference=True, required_args=("g", "n_top", "theta_D", "mass_amu"),
         repro=_H + "i1 = family_intensity(family_spots(acq.arrays['pattern'], cal['k_per_px_invA'], {g})[0], {n_top})\n"
               "i0 = family_intensity(family_spots(ref.arrays['pattern'], ref.meta['calibration']['k_per_px_invA'], {g})[0], {n_top})\n"
               "T1, T0 = acq.meta['specimen_temperature_K'], ref.meta['specimen_temperature_K']\n"
               "value = (-2 * math.log(i1 / i0) / {g} ** 2) / (_debye_B(T1, {theta_D}, {mass_amu}) - _debye_B(T0, {theta_D}, {mass_amu}))")
def _dw_debye(acq, ref, a):
    s1, _ = family_spots(acq.arrays["pattern"], _kpp(acq), a["g"])
    s0, _ = family_spots(ref.arrays["pattern"], _kpp(ref), a["g"])
    i1, i0 = family_intensity(s1, a["n_top"]), family_intensity(s0, a["n_top"])
    T1, T0 = float(acq.meta["specimen_temperature_K"]), float(ref.meta["specimen_temperature_K"])
    dB_th = _debye_B(T1, a["theta_D"], a["mass_amu"]) - _debye_B(T0, a["theta_D"], a["mass_amu"])
    dB = -2 * math.log(i1 / i0) / a["g"] ** 2 if i1 > 0 and i0 > 0 else float("nan")
    return MeasureResult(dB / dB_th, "1", k_feature=a["g"],
                         extras={"I": i1, "I_ref": i0, "ratio": i1 / i0, "T": T1, "T_ref": T0, "dB_eff_A2": dB,
                                 "dB_debye_A2": dB_th, "kinematic_ratio_pred": math.exp(-dB_th * a["g"] ** 2 / 2),
                                 "k_nyquist": _edge_k(acq)})
