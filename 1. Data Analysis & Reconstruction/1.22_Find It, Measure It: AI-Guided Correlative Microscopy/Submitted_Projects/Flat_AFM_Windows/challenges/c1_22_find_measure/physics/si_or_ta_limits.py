"""Can the silicon verdict be wrong? Tries to make "all tantalum" fit, with the spectra saved by si_or_ta.py (si_or_ta.npz).

A. shape: energy scale, width of the detector and strength of the second Ta line are free at once. How far must the energy scale be wrong before Ta fits as well as Si?
   The scale is measured on Nb Ll (1902 eV), 1-3 eV off. Silicon is also tested with the measured peak of the polymer's silicon substrate, not only with the calculated one.
B. Ta L lines of both maps together, for 27 descriptions of the background, and for a Ta M yield that is wrong by a factor.
C. barrier: thickness from the Nb map, beside the 6 um stated by Quantum Design.
D. polymer: what the 15 kV EDS sees of the film.
Output: si_or_ta_limits.json
"""
import json
import numpy as np
from scipy.ndimage import gaussian_filter, label
from fsdata import OUT
from si_or_ta import LOW, SI, TA_M, background_choice, family, poisson_fit

Z = dict(np.load(f"{OUT}/si_or_ta.npz")); R = json.load(open(f"{OUT}/si_or_ta.json")); CUBES = ("ring1_200um", "ring2_440um")
W_M = [(1775.4, 1.0), (1835.0, 0.4)]                                  # tungsten M lines, same second-line share as Ta


def two(k):
    return [Z[f"{k}_{w}_copper"] + Z[f"{k}_{w}_inside"] for w in ("particles", "around")] + [Z[f"{k}_e"], tuple(R[k]["cal"])]


def chi(k, lines, move, wide):
    """Chi-square of one kind of line (free height) + surroundings (free height) + constant; scale moved by `move` eV, width times `wide`."""
    a, b, e, cal = two(k); m = (e >= LOW[0]) & (e <= LOW[1]); c = (cal[0] + move, cal[1], cal[2] * wide ** 2 + cal[3] * 1740 * (wide ** 2 - 1), cal[3])
    t = lines(e[m], c) if callable(lines) else family(e[m], e[1] - e[0], lines, c); n = int(m.sum()) - 3
    return poisson_fit(np.stack([t, b[m], np.ones(m.sum())], 1), a[m])[2] * n, n


def shape(k):
    ta = lambda r: [(p, r if i == 1 else q) for i, (p, q) in enumerate(TA_M)]; wide = np.arange(0.85, 1.16, 0.05); near = np.arange(-5, 5.1, 0.5); far = np.arange(-40, 40.1, 1.0)
    best = lambda L, moves, widths: min((chi(k, L, v, w)[0], float(v), round(float(w), 2)) for v in moves for w in widths); n = chi(k, SI, 0, 1)[1]
    o = dict(points_minus_terms=n, silicon=best(SI, near, [1.0]), silicon_width_free=best(SI, near, wide), tungsten=best(W_M, near, wide), all_ta={}, ta_as_good_as_si_if_scale_wrong_by_eV={})
    for r in (0.0, 0.2, 0.4, 0.7, 1.0):
        o["all_ta"][f"M4/M5 = {r}"] = best(ta(r), near, wide); o["ta_as_good_as_si_if_scale_wrong_by_eV"][f"M4/M5 = {r}"] = best(ta(r), far, wide)
    if k == "ring2_440um":                                           # same detector setting as the polymer spectrum: the measured peak of real silicon replaces the calculated one
        e, y = Z["silicon"]; s = R["known_silicon"]["scale_off_by_eV"]; y = np.where((e > 1600) & (e < 1900), y - np.interp(e, [1600, 1900], [y[(e > 1580) & (e < 1620)].mean(), y[(e > 1890) & (e < 1920)].mean()]), 0).clip(0)
        g = 8041.0 / (8041.0 + R["known_silicon"]["scale_from_brass"]["Cu Ka"]["seen_minus_table"])
        o["silicon_measured_on_the_substrate"] = min((chi(k, lambda x, c: np.interp(c[0] + c[1] * x, g * e - s, y / y.sum()), v, 1)[0], float(v)) for v in near)
    return o


def ta_l():
    v = [[q["ta_Lb"], q["ta_Lb_error"], q["ta_Lb_expected_if_ta"]] for q in (R[k]["all_particles"] for k in CUBES)]; n, s, x = v[0][0] + v[1][0], np.hypot(v[0][1], v[1][1]), v[0][2] + v[1][2]
    o = dict(found=n, error=round(float(s), 1), expected_if_all_ta=x, all_ta_off_by_errors=round(float((x - n) / np.hypot(s, np.sqrt(x))), 1), largest_ta_share_95=round(float((n + 1.645 * s) / x), 2), background={})
    for f in (1.5, 2.0, 3.0):
        o[f"all_ta_off_by_errors_if_M_is_{f}_times_stronger"] = round(float((x / f - n) / np.hypot(s, np.sqrt(x / f))), 1)
    for k, q in zip(CUBES, v):
        a, _, e, cal = two(k); b = background_choice(a, e, cal, q[2] / 100); o["background"][k] = {"descriptions_kept": b["descriptions_kept"], "ta_share_percent": b["ta_mass_percent"], "limit_95_percent": b["limit_95"]}
    return o


def barrier(k="ring1_200um", px=0.5):
    """Width at half height of the Nb signal across the barrier, row by row in the 200 um map (there the barrier runs almost vertically), times the cosine of its local slope."""
    nb = gaussian_filter(Z[f"{k}_map_nb"].astype(float), (2, 0.7)); L, _ = label(Z[f"{k}_mask_barrier"]); n = np.bincount(L.ravel()); n[0] = 0; ring = L == n.argmax(); w, at = [], []
    for i in np.flatnonzero(ring.any(1)):
        j = int(np.median(np.flatnonzero(ring[i]))); p = nb[i]; j = j - 6 + int(p[j - 6:j + 7].argmax()); low = p[j + 20:j + 60].mean(); half = low + 0.5 * (p[j] - low); l, r = j - int(np.argmax(p[j::-1] < half)), j + int(np.argmax(p[j:] < half))
        if l < j < r and (r - l) * px < 20:
            w.append((r - l - 1 + (p[r - 1] - half) / (p[r - 1] - p[r]) - 1 + (p[l + 1] - half) / (p[l + 1] - p[l])) * px); at.append((i, (l + r) / 2))
    i, c = np.array(at).T; slope = np.gradient(gaussian_filter(c, 10), i); w = np.array(w) * np.cos(np.arctan(slope))
    return dict(rows=len(w), width_um_median=round(float(np.median(w)), 1), width_um_10_90_percent=[round(float(q), 1) for q in np.percentile(w, (10, 90))], pixel_um=px)


def film():
    """Counts of the carbon line (0.28 keV) and of the silicon line as shares of all counts; the brass, which has no film, is the comparison for carbon."""
    import os
    from fsdata import BR, PO, ROOT
    o = {}
    for n, p in (("polymer", PO + "fine_area/EDS/"), ("brass", BR + "EDS/")):
        y, e = (np.load(os.path.join(ROOT, p + q)) for q in ("eds_cumulative_spectrum_counts.npy", "eds_spectral_energy_eV.npy")); t = np.load(os.path.join(ROOT, p + "eds_liveTime.npy")) if os.path.exists(os.path.join(ROOT, p + "eds_liveTime.npy")) else None
        w = lambda a, b: float(y[(e >= a) & (e < b)].sum()); o[n] = dict(all_counts=float(y.sum()), carbon_window_counts=w(235, 325), carbon_window_percent=round(100 * w(235, 325) / y.sum(), 4), silicon_window_percent=round(100 * w(1600, 1880) / y.sum(), 1), live_time_mean=None if t is None else float(np.mean(t)))
    return o


if __name__ == "__main__":
    out = dict(shape={k: shape(k) for k in CUBES}, ta_L_lines_both_maps=ta_l(), barrier=barrier(), film=film())
    json.dump(out, open(f"{OUT}/si_or_ta_limits.json", "w"), indent=1); print(json.dumps(out, indent=1))
