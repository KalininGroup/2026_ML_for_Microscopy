"""The wire supplement: is the peak near 1.74 keV silicon or tantalum?

Si K (1.740 keV) and the strongest Ta M lines (1.712 and 1.770 keV) are one peak for this detector. Two independent tests:
A. shape: fit the peak with a Si and a Ta template whose position and width come from other lines (Cu, Nb, Sn), never from this peak;
B. Ta L lines (9.34 and 9.64 keV): silicon has nothing there. Physics gives how many Ta L counts pure Ta would send beside the Cu K of pure Cu.
The same windows, masks and thresholds are used for the 200 um cube, the 440 um cube and the point spectrum. The 440 um cube is a second field, not a blind
test: both were in view while the settings were made. The share of the second Si line comes from the known silicon.
Particles are found with one random half of the X-ray counts and measured with the other half.
Checks with known answer: real silicon (the substrate under the polymer, same detector and voltage), Ta counts added by us, small count numbers.
Output: si_or_ta.json, si_or_ta.npz
"""
import json
import os
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, binary_fill_holes, gaussian_filter, label
from scipy.optimize import least_squares, nnls
from scipy.special import erf
from fsdata import BR, OUT, PO, ROOT

SUP = "wire_supp/"
E0 = 15.0                              # keV, from the files
LOW, HIGH = (1560, 2030), (9170, 10700)      # eV, fit windows of test A and test B
PEAK, SIDE = (1660, 1800), ((1580, 1640), (1820, 1880))
Z95 = 1.645                            # one-sided 95 % limit
# line energies (eV) and weights inside one family: Elam tables (xraydb 4.6)
SI = [(1739.6, 0.96), (1836.0, 0.04)]          # share of the second line measured on the known silicon (0.04; the table says 0.11)
TA_M = [(1711.5, 1.0), (1769.5, 0.4), (1967.6, 0.05)]          # M5 and M4 (0.4 = ratio of the two in pure()), M3 (assumed)
NB = [[(1902.2, 1.0)], [(1996.2, 1.0)], [(2165.9, 1.0)]]         # Ll, Leta, Lalpha, each with a free height
# K or L shell data: A coefficients and edge (eV) of the ionisation cross section (Bote and Salvat 2008, public-domain table of NIST), electrons in
# the formula included; fluorescence yield and share of the line (Elam); atomic mass and number for the stopping power
SHELL = {"Cu Ka": ([0.003, 5.0e-5, -0.00348, 0.00334, -0.00368], 8950.25, 0.441, 0.88, 63.546, 29),
         "Ta Lb1": ([0.0024, 4.71e-5, -0.00223, 0.00378, -0.0059], 11163.7, 0.258, 0.827, 180.948, 73),
         "Ta Lb2": ([0.0039, 6.74e-5, -0.00357, 0.00606, -0.00947], 9878.69, 0.243, 0.158, 180.948, 73),
         "Ta La": ([0.0039, 6.74e-5, -0.00357, 0.00606, -0.00947], 9878.69, 0.243, 0.799, 180.948, 73),
         "Ta M5": ([0.0314, 0.00023, -0.0352, 0.0765, -0.165], 1740.93, 0.0205, 1.0, 180.948, 73),
         "Ta M4": ([0.0247, 0.000184, -0.0276, 0.0595, -0.128], 1801.93, 0.013, 1.0, 180.948, 73),
         "Nb La": ([0.0172, 0.000132, -0.0187, 0.0325, -0.0569], 2372.35, 0.0356, 0.94, 92.906, 41)}


def pure(line):
    """X-rays generated per electron in the pure element (arbitrary common unit): cross section over stopping power, summed while the electron slows down."""
    a, edge, w, share, A, Z = SHELL[line]; E = np.linspace(edge, E0 * 1e3, 4000)[1:]; U = E / edge; o = 1 / (1 + U)
    s = (U - 1) * ((a[0] + a[1] * U + o * (a[2] + o ** 2 * (a[3] + o ** 2 * a[4]))) / U) ** 2
    J = 9.76 * Z + 58.5 * Z ** -0.19; k = 0.731 + 0.0688 * np.log10(Z); stop = Z / A / E * np.log(1.166 * (E + k * J) / J)     # Joy and Luo 1989
    return float(np.trapezoid(s / stop, E) * w * share / A)


def escape(A, Z, mu, angle):
    """Share of the X-rays that leave the pure element: depth profile over the Kanaya-Okayama range (peak at a quarter, width 0.35 of it), take-off angle in degrees (not in the files)."""
    R = 0.0276e-4 * A * E0 ** 1.67 / Z ** 0.89; z = np.linspace(0, R, 500); g = np.exp(-((z - 0.25 * R) / (0.35 * R)) ** 2); return float((g * np.exp(-mu * z / np.sin(np.radians(angle)))).sum() / g.sum())


def load(k):
    z = np.load(os.path.join(ROOT, SUP, k, "spectra.npz"))["spectra"]; e = np.load(os.path.join(ROOT, SUP, k, "energy_nominal_eV.npy"))
    return z.astype("uint8") if z.shape[0] > 1 else z, e


def silicon():
    """Known silicon: the substrate seen through the polymer film. Its energy scale comes from the brass spectrum of the same days (Cu and Zn lines)."""
    get = lambda p: (np.load(os.path.join(ROOT, p + "eds_cumulative_spectrum_counts.npy")).astype(float), np.load(os.path.join(ROOT, p + "eds_spectral_energy_eV.npy")))
    y, e = get(BR + "EDS/"); cal, lines = calibrate(y, e, ("Cu Ka", "Zn Ka")); y, e = get(PO + "fine_area/EDS/"); return y, e, (0.0, cal[1] + cal[0] / 8041.0, cal[2], FANO), lines


def line(e, de, pos, w, cal):
    """Counts per channel of a Gaussian line of area 1. cal = (offset, gain, noise, spread): channel energy -> true energy, and width^2 = noise + spread * E."""
    x = cal[0] + cal[1] * e; s = np.sqrt(cal[2] + cal[3] * pos); g = lambda t: 0.5 * (1 + erf((t - pos) / s / np.sqrt(2)))
    return w * (g(x + cal[1] * de / 2) - g(x - cal[1] * de / 2))


def family(e, de, lines, cal):
    return sum(line(e, de, p, w, cal) for p, w in lines) / sum(w for _, w in lines)


FANO = 0.42                            # eV, physics of a silicon detector (0.115 x 3.65 eV): width^2 = noise^2 + 0.42 E, only the noise is fitted
KNOWN = {"Nb La": (2040, 2420, [2165.9, 2257.4, 2367.0], 0), "Sn La": (3340, 3510, [3443.6], 0), "Cu Ka": (7900, 8190, [8041.0], 89), "Cu Kb": (8780, 9040, [8905.3], 0), "Zn Ka": (8560, 8740, [8630.8], 89)}


def calibrate(spec, e, use=("Nb La", "Sn La", "Cu Ka", "Cu Kb")):
    """Energy scale and width from lines of known elements; the peak near 1.74 keV is left out. The scale is exact at the first line, the nearest one."""
    de = e[1] - e[0]; out = []
    for lo, hi, L, double in (KNOWN[k] for k in use):
        m = (e >= lo) & (e <= hi); x, y = e[m], spec[m]; A = y.sum()
        f = lambda q: (sum(line(x, de, p + q[0], 1, (0, 1, q[1] ** 2, 0)) * h * A for p, h in zip(L, q[2:])) + (q[-2] + q[-1] * (x - L[0]) / 100) * y.min() - y) / np.sqrt(y + 1)
        q = least_squares(f, [0, 2 + np.sqrt(300 + FANO * L[0])] + [1] + [0.3] * (len(L) - 1) + [0.5, 0], x_scale=[5, 5] + [1] * (len(L) + 2))
        out.append((L[0], q.x[0], q.x[1] ** 2 - double - FANO * L[0], np.sqrt(np.linalg.pinv(q.jac.T @ q.jac)[0, 0]), abs(q.x[1])))
    a = np.array(out); seen = a[:, 0] + a[:, 1]; gain = np.polyfit(seen, a[:, 0], 1)[0]; cal = (a[0, 0] - gain * seen[0], gain, float(np.median(a[:, 2])), FANO)
    return cal, {k: dict(line_eV=float(r[0]), seen_minus_table=round(float(r[1]), 1), error=round(float(r[3]), 2), left_after_calibration=round(float(cal[0] + cal[1] * t - r[0]), 1), fwhm=round(2.355 * float(r[4]), 1)) for k, r, t in zip(use, a, seen)}


def poisson_fit(M, y):
    """Non-negative maximum-likelihood fit (weights from the model, iterated) with the covariance of the free terms."""
    w = 1 / np.sqrt(np.maximum(y, 1)); sc = M.sum(0)
    for _ in range(6):
        c, _ = nnls((M / sc) * w[:, None], y * w); w = 1 / np.sqrt(np.maximum((M / sc) @ c, 0.3))
    A = (M / sc) * w[:, None]; return c / sc, np.sqrt(np.diag(np.linalg.pinv(A.T @ A))) / sc, float((((M / sc) @ c - y) ** 2 * w ** 2).sum() / (len(y) - M.shape[1]))


def low_fit(spec, e, cal, nb=True, move=0.0, terms=(SI, TA_M)):
    """Test A. Net counts of Si K and Ta M in the peak, with errors; background: rising and falling straight lines (never negative)."""
    de = e[1] - e[0]; m = (e >= LOW[0]) & (e <= LOW[1]); x = e[m]; u = (x - LOW[0]) / (LOW[1] - LOW[0]); c2 = (cal[0] + move,) + tuple(cal[1:])
    M = [family(x, de, t, c2) for t in terms] + [np.ones_like(u), u, 1 - u, u ** 2] + ([family(x, de, n, c2) for n in NB] if nb else [])
    c, s, chi = poisson_fit(np.stack(M, 1), spec[m]); return c[:len(terms)], s[:len(terms)], chi, (x, spec[m], np.stack(M, 1), c)


def free_position(spec, e, cal, nb=True):
    """Centre (eV) of the peak when one line of the detector's width may move: the number to compare with 1740 (Si) or with the Ta blend."""
    g = np.arange(1690, 1791, 1.0); chi = np.array([low_fit(spec, e, cal, nb, terms=([(p, 1.0)],))[2] for p in g]); n = ((e >= LOW[0]) & (e <= LOW[1])).sum()
    i = int(np.clip(chi.argmin(), 1, len(g) - 2)); d2 = (chi[i + 1] - 2 * chi[i] + chi[i - 1]) * n
    return float(g[i]), float(np.sqrt(2 / max(d2, 1e-9)) * np.sqrt(max(chi.min(), 1)))


def high_fit(spec, e, cal, add=0.0):
    """Test B. Net counts of Ta Lbeta1 + Lbeta2 over a smooth background. The sign is left free, so that 'nothing there' scatters around zero."""
    de = e[1] - e[0]; m = (e >= HIGH[0]) & (e <= HIGH[1]); x = e[m]; u = (x - HIGH[0]) / (HIGH[1] - HIGH[0]); y = spec[m]
    r = pure("Ta Lb2") / pure("Ta Lb1"); T = family(x, de, [(9343.1, 1.0), (9651.8, r)], cal); M = np.stack([T, np.ones_like(u), u, u ** 2, line(x, de, 8905.3, 1, cal) * 1e3], 1)[:, :4]
    b = np.maximum(gaussian_filter(y.astype(float), 12 * 10 / de), 0.2); A = M / np.sqrt(b)[:, None]; C = np.linalg.pinv(A.T @ A); c = C @ A.T @ (y / np.sqrt(b))
    return float(c[0]), float(np.sqrt(C[0, 0]))


def cu_ka(spec, e):
    w = lambda lo, hi: spec[(e >= lo) & (e < hi)].sum(); return float(w(7880, 8210) - 0.5 * (w(7500, 7830) + w(8350, 8680)))


def windows(cube, e):
    w = lambda lo, hi: cube[:, :, (e >= lo) & (e < hi)].sum(2, dtype=float)
    return dict(cu=w(7900, 8200), nb=w(2100, 2240), sn=w(3380, 3510), peak=w(*PEAK), side=w(*SIDE[0]) + w(*SIDE[1]))


def masks(W, um):
    """Copper outside, barrier and filament zone, from the Cu, Nb and Sn lines only."""
    g = lambda a: gaussian_filter(a, 1.5 / um); nb, sn = g(W["nb"]), g(W["sn"]); top = np.percentile(nb, 99.5)
    has = nb > 0.12 * top; ring = nb > 0.6 * top; L, n = label(ring); size = np.bincount(L.ravel()); size[0] = 0; ring = (size > 0.1 * size.max())[L]
    out = ~has; L, n = label(out); big = [k for k in range(1, n + 1) if (L == k).sum() > 0.005 * L.size]; out = np.isin(L, big) & (g(W["cu"]) > 0.6 * np.percentile(g(W["cu"]), 95))
    core = ~np.isin(L, big) & ~binary_dilation(ring, iterations=int(round(3 / um)))
    return dict(copper=binary_erosion(out, iterations=int(round(4 / um))), barrier=ring & (nb > 0.75 * top), filaments=core)


def particles(peak, side, um):
    """Spots with more counts in the peak window than the sides predict, above 6 times the scatter of the map, at least 4 um2."""
    s = 1.0 / um; a, b = gaussian_filter(peak, s), gaussian_filter(side, s); x = a - b * np.median(a) / np.median(b); t = 1.4826 * np.median(np.abs(x - np.median(x)))
    L, n = label(x - np.median(x) > 6 * t); size = np.bincount(L.ravel()); keep = np.flatnonzero(size * um ** 2 >= 4); keep = keep[keep > 0]
    return np.isin(L, keep), L, keep


def judge(spec, e, cal, nb, law, cu_pure=None, area=None):
    """Everything the two tests say about one spectrum."""
    (si, ta), (ds, dt), chi, _ = low_fit(spec, e, cal, nb); P = si + ta; pos, dp = free_position(spec, e, cal, nb)
    sh = [low_fit(spec, e, cal, nb, move=v)[0] for v in (-3, 3)]; lb, dl = high_fit(spec, e, cal); exp = P / law["M_over_Lb"]
    o = dict(peak_counts=round(P), si=round(si), ta=round(ta), error=round(float(ds)), ta_share=round(float(ta / max(P, 1)), 3), ta_share_error=round(float(dt / max(P, 1)), 3),
             ta_share_if_scale_moved_3eV=[round(float(v[1] / max(v.sum(), 1)), 3) for v in sh], fit_chi2=round(chi, 2), centre_eV=round(pos, 1), centre_error=round(dp, 1),
             ta_Lb_counts=round(lb), ta_Lb_error=round(dl), ta_Lb_expected_if_peak_were_ta=round(float(exp)), distance_in_errors=round(float((exp - lb) / np.hypot(dl, np.sqrt(max(exp, 0)))), 1),
             largest_ta_share_allowed_by_L=round(float(max(lb, 0) + Z95 * dl) / max(exp, 1e-9), 3))
    if cu_pure:
        o["ta_mass_percent"] = round(100 * lb / area / cu_pure / law["Lb_over_CuKa"], 3); o["ta_mass_percent_95_limit"] = round(100 * (max(lb, 0) + Z95 * dl) / area / cu_pure / law["Lb_over_CuKa"], 3)
    return o


def particle_fit(a, b, e, cal, move=0.0):
    """Particles: Si and Ta templates on top of the spectrum of the ring around them (its height is free). Net counts, errors, fit."""
    de = e[1] - e[0]; m = (e >= LOW[0]) & (e <= LOW[1]); c2 = (cal[0] + move,) + tuple(cal[1:]); M = [family(e[m], de, t, c2) for t in (SI, TA_M)] + [b[m], np.ones(m.sum())]
    c, s, chi = poisson_fit(np.stack(M, 1), a[m]); return c[:2], s[:2], chi


def about(a, b, e, cal, law):
    """Verdict on a group of particles: a = their spectrum, b = the ring around them scaled to the same area."""
    (si, ta), (_, dt), chi = particle_fit(a, b, e, cal); P = si + ta; lb, dl = high_fit(a, e, cal); exp = P / law["M_over_Lb"]; m = (e >= 1640) & (e <= 1840); net = (a - b)[m] - np.median((a - b)[(e >= 1560) & (e < 1640) | (e > 1840) & (e < 1880)])
    x = cal[0] + cal[1] * e[m]; w = np.abs(x - 1740) < 60; centre = (net[w] * x[w]).sum() / net[w].sum(); dc = np.sqrt(((a + b * 0.3)[m][w] * (x[w] - centre) ** 2).sum()) / net[w].sum()
    return dict(net_counts=round(float(P)), ta_share=round(float(ta / P), 3), ta_share_error=round(float(dt / P), 3), ta_share_if_scale_moved_3eV=[round(float(v[1] / v.sum()), 3) for v in (particle_fit(a, b, e, cal, q)[0] for q in (-3, 3))], fit_chi2=round(chi, 2),
                centre_eV=round(float(centre), 1), centre_error=round(float(dc), 1), ta_Lb=round(lb), ta_Lb_error=round(dl), ta_Lb_expected_if_ta=round(float(exp)), distance_in_errors=round(float((exp - lb) / np.hypot(dl, np.sqrt(exp))), 1))


def free_scale(a, b, e, cal):
    """Particles again with the energy scale left free (one common shift) and three strengths of the second Ta line (the calculated one is 0.4): which Ta share fits, how much is allowed, how bad is 'all Ta'."""
    de = e[1] - e[0]; m = (e >= LOW[0]) & (e <= LOW[1]); dof = int(m.sum()) - 4; F = np.r_[np.arange(0, 0.42, 0.02), 1.0]; V = np.arange(-25, 25.1, 0.5); out = {}
    for w in (0.2, 0.4, 0.7):
        ta = [(p, w if i == 1 else q) for i, (p, q) in enumerate(TA_M)]; c = np.empty((len(F), len(V)))
        for j, v in enumerate(V):
            c2 = (cal[0] + v,) + tuple(cal[1:]); S, T = family(e[m], de, SI, c2), family(e[m], de, ta, c2)
            for i, f in enumerate(F):
                c[i, j] = poisson_fit(np.stack([(1 - f) * S + f * T, b[m], np.ones(m.sum())], 1), a[m])[2] * (m.sum() - 3)
        best = c.min(1); i = int(best[:-1].argmin()); ok = best[:-1] - best[i] < Z95 ** 2 * max(best[i] / dof, 1)
        out[f"M4/M5 = {w}"] = dict(best_ta_share=round(float(F[i]), 2), scale_move_eV=float(V[c[i].argmin()]), largest_ta_share_95=round(float(F[:-1][ok].max()), 2), chi2_best=round(float(best[i]), 1), chi2_all_ta=round(float(best[-1]), 1), points=int(m.sum()))
    return out


def background_choice(spec, e, cal, per_percent):
    """Ta L limit (mass %) for 27 descriptions of the background: three windows, three polynomials, and pile-up peaks of Cu Ka + Nb La (10.21 keV) and Cu Kb + Cu L (9.84 keV) or not.
    Descriptions that fit clearly worse than the best one of the same window (chi2 higher by more than 4) are left out."""
    de = e[1] - e[0]; keep = []
    for lo, hi in (HIGH, (9170, 11500), (9100, 10300)):
        m = (e >= lo) & (e <= hi); x = e[m]; u = (x - lo) / (hi - lo); y = spec[m]; b = np.maximum(gaussian_filter(y.astype(float), 12 * 10 / de), 0.2); r = []
        for pile in ((), (10207.0,), (10207.0, 9835.0)):
            for deg in (1, 2, 3):
                M = np.stack([family(x, de, [(9343.1, 1.0), (9651.8, pure("Ta Lb2") / pure("Ta Lb1"))], cal)] + [line(x, de, p, 1, (cal[0], cal[1], 2 * cal[2], cal[3])) for p in pile] + [u ** i for i in range(deg + 1)], 1)
                A = M / np.sqrt(b)[:, None]; C = np.linalg.pinv(A.T @ A); c = C @ A.T @ (y / np.sqrt(b)); r.append((float(((M @ c - y) ** 2 / b).sum()), c[0] / per_percent, (max(c[0], 0) + Z95 * np.sqrt(C[0, 0])) / per_percent))
        keep += [q for q in r if q[0] < min(w[0] for w in r) + 4]
    k = np.array(keep); return dict(descriptions_kept=len(k), ta_mass_percent=[round(float(v), 2) for v in (k[:, 1].min(), k[:, 1].max())], limit_95=[round(float(v), 2) for v in (k[:, 2].min(), k[:, 2].max())])


def silicon_move(y, e, cal):
    """By how many eV must the scale move for the known silicon to sit at 1739.6?"""
    g = np.arange(-12, 12.1, 0.25); return float(g[int(np.argmin([low_fit(y, e, cal, False, move=v, terms=(SI,))[2] for v in g]))])


def count_test(tmpl, around, e, cal, law, rng):
    """How many counts are needed to tell the two apart? Peaks of known origin on the real surroundings of the particles (`around`, per net count), 300 draws of each kind.
    Silicon: the measured substrate spectrum, put on its nominal position. Ta: our template, the only choice we have. With the exact energy scale, and with one that is off by 4 eV rms.
    Rules: label of the nearest main line (1711.5 or 1739.6) to the top of the peak; shape fit; Ta L lines, 'Ta' if more than half of the expected counts are there."""
    de = e[1] - e[0]; res = {}; pk = (e >= 1650) & (e <= 1830); lb = family(e, de, [(9343.1, 1.0), (9651.8, pure("Ta Lb2") / pure("Ta Lb1"))], cal) / law["M_over_Lb"]; flat = around[pk].min()
    for n in (30, 100, 300, 1000, 3000, 10000, 30000):
        res[n] = {}
        for scale in (0, 4):
            ok = {k: [] for k in ("nearest line", "shape", "Ta L lines")}
            for i in range(600):
                truth = i % 2; v = rng.normal(0, scale) if scale else 0.0; t = family(e, de, TA_M, (cal[0] + v,) + tuple(cal[1:])) + lb if truth else np.interp(e + v, e, tmpl); y = rng.poisson(n * (t + around)).astype(float)
                f = gaussian_filter(y - n * around, 20 / de); j = np.flatnonzero(pk)[f[pk].argmax()]; top = cal[0] + cal[1] * (e[j] + de * 0.5 * (f[j - 1] - f[j + 1]) / min(f[j - 1] - 2 * f[j] + f[j + 1], -1e-9))
                (q, a), _, _ = particle_fit(y, n * around, e, cal); l, _ = high_fit(y, e, cal)
                ok["nearest line"].append((abs(top - 1711.5) < abs(top - 1739.6)) == truth); ok["shape"].append((a > q) == truth); ok["Ta L lines"].append((l > 0.5 * n / law["M_over_Lb"]) == truth)
            res[n]["scale exact" if not scale else "scale off by 4 eV rms"] = {k: round(float(np.mean(v)), 3) for k, v in ok.items()}
    return res


def brass_control(law):
    """Is the small silicon peak present in another sample too? The brass holds neither Nb nor Ta."""
    get = lambda p: np.load(os.path.join(ROOT, BR, "EDS/" + p)).astype(float); y, e = get("eds_cumulative_spectrum_counts.npy"), get("eds_spectral_energy_eV.npy")
    cal, _ = calibrate(y, e, ("Cu Ka", "Zn Ka")); (s, t), err, chi, _ = low_fit(y, e, (0.0, cal[1] + cal[0] / 8041.0, cal[2], FANO), nb=False); return dict(peak_counts=round(float(s + t)), error=round(float(err[0])), share_of_all_counts_percent=round(float(100 * (s + t) / y.sum()), 3), fit_chi2=round(chi, 2))


def main():
    cu = pure("Cu Ka"); law = dict(Lb_over_CuKa=(pure("Ta Lb1") + pure("Ta Lb2")) / cu, La_over_CuKa=pure("Ta La") / cu, M_over_Lb=(pure("Ta M5") + pure("Ta M4")) / (pure("Ta Lb1") + pure("Ta Lb2")), M4_over_M5=pure("Ta M4") / pure("Ta M5"), NbLa_over_CuKa=pure("Nb La") / cu)
    # the same calculation on two elements we do have, pure Nb (barrier) and pure Cu; absorption coefficients in cm2/g (Elam)
    law["NbLa_over_CuKa_after_absorption_30_45_deg"] = [law["NbLa_over_CuKa"] * escape(92.906, 41, 730.5, a) / escape(63.546, 29, 51.8, a) for a in (30, 45)]; law["share_of_Ta_M_leaving_pure_Ta_30_45_deg"] = [escape(180.948, 73, 1175.6, a) for a in (30, 45)]
    res = dict(physics=law); rng = np.random.default_rng(0); save = {}
    for k in ("ring1_200um", "ring2_440um", "point_spectrum"):
        cube, e = load(k); tot = cube.sum((0, 1), dtype=float); cal, lines = calibrate(tot, e); r = res[k] = dict(calibration=lines, cal=[float(c) for c in cal])
        if k == "point_spectrum":
            r["whole"] = judge(tot, e, cal, True, law); save[k] = np.stack([e, tot]); print(k, json.dumps(r["whole"])); continue
        um = (200 if "200" in k else 440) / cube.shape[0]; W = windows(cube, e); M = masks(W, um)
        A = np.empty_like(cube)                                  # random half of the counts: finds the particles; the other half measures them
        for i in range(len(cube)):
            A[i] = rng.binomial(cube[i], 0.5)
        Wa = windows(A, e); spot, L, keep = particles(Wa["peak"], Wa["side"], um); near = binary_dilation(spot, iterations=int(round(3 / um)))
        B = cube - A; del A; S = lambda q, c=cube: c[q].sum(0, dtype=float)
        pure_cu = cu_ka(S(M["copper"] & ~near), e) / (M["copper"] & ~near).sum(); r["pure_copper_CuKa_per_pixel"] = pure_cu
        nbw = S(M["barrier"])[(e >= 2060) & (e <= 2240)].sum() / M["barrier"].sum(); r["barrier_NbLa_over_copper_CuKa_seen"] = float(nbw / pure_cu)
        r["regions"] = {}
        for n, q in M.items():
            q = q & ~near; s = S(q); r["regions"][n] = dict(pixels=int(q.sum()), window_counts=int(s[(e >= PEAK[0]) & (e < PEAK[1])].sum()), all_counts=int(s.sum()), **judge(s, e, cal, n != "copper", law, pure_cu, int(q.sum()))); r["regions"][n]["background_choice"] = background_choice(s, e, cal, pure_cu * q.sum() * law["Lb_over_CuKa"] / 100); save[f"{k}_{n}"] = s; print(k, n, json.dumps(r["regions"][n]))
        # particles: the unused half of the counts, minus the ring around them
        ring = near & ~binary_dilation(spot, iterations=int(round(1 / um)))
        for n, z in (("copper", M["copper"] | (binary_dilation(M["copper"], iterations=int(round(4 / um))) & spot)), ("inside the barrier", binary_dilation(M["filaments"], iterations=int(round(2 / um))))):
            q = spot & z; a, b = S(q, B), S(ring & z, B) * q.sum() / max((ring & z).sum(), 1); ids = np.unique(L[q]); o = about(a, b, e, cal, law)
            net = {}
            for nm, (lo, hi) in dict(C=(220, 330), O=(470, 580), Al=(1430, 1540), Cl=(2560, 2680), Ca=(3630, 3750), Ti=(4440, 4580)).items():
                w = (e >= lo) & (e < hi); net[nm] = [round(float(a[w].sum() - b[w].sum())), round(float(np.sqrt(a[w].sum() + b[w].sum() * q.sum() / max((ring & z).sum(), 1))))]
            o["net_counts_of_other_lines"] = net; r["regions"]["particles, " + n] = dict(number=int(len(ids)), pixels=int(q.sum()), **o); save[f"{k}_particles_{n.split()[0]}"] = a; save[f"{k}_around_{n.split()[0]}"] = b
            print(k, "particles", n, len(ids), json.dumps(o))
        ids = keep[np.argsort(-np.bincount(L.ravel())[keep])][:1]; q = L == ids[0]; n2 = binary_dilation(q, iterations=int(round(3 / um))) & ~binary_dilation(q, iterations=int(round(1 / um))) & ~spot     # the largest one alone
        r["largest_particle"] = dict(area_um2=round(float(q.sum() * um ** 2)), **about(S(q, B), S(n2, B) * q.sum() / n2.sum(), e, cal, law)); print(k, "largest", json.dumps(r["largest_particle"]))
        a, b = (sum(save[f"{k}_{w}_{n}"] for n in ("copper", "inside")) for w in ("particles", "around")); r["all_particles"] = about(a, b, e, cal, law); r["all_particles_scale_free"] = free_scale(a, b, e, cal); print(k, "all", json.dumps(r["all_particles"]), json.dumps(r["all_particles_scale_free"]))
        # the energy scale close to the peak: the weak Nb Ll line (1902 eV) was not used for it
        s = save[f"{k}_filaments"]; keepnb = NB[0][0]; g = np.arange(-8, 8.5, 0.5); chi = []
        for v in g:
            NB[0][0] = (keepnb[0] + v, 1.0); chi.append(low_fit(s, e, cal, True)[2])
        NB[0][0] = keepnb; off = r["Nb_Ll_line_off_by_eV"] = float(g[int(np.argmin(chi))]); (si, ta), err, chi = particle_fit(a, b, e, cal, -off)
        r["all_particles_scale_corrected_with_Nb_Ll"] = dict(ta_share=round(float(ta / (si + ta)), 3), error=round(float(err[1] / (si + ta)), 3), fit_chi2=round(chi, 2)); print(k, off, r["all_particles_scale_corrected_with_Nb_Ll"])
        # Ta added by us to the barrier and to the filament zone: 0, 0.5, 2 and 7.5 mass per cent
        de = e[1] - e[0]; inj = {}
        for n in ("barrier", "filaments"):
            s = save[f"{k}_{n}"]; N = r["regions"][n]["pixels"]
            for pc in (0, 0.5, 2, 7.5):
                lbn = pc / 100 * law["Lb_over_CuKa"] * pure_cu * N; add = lbn * family(e, de, [(9343.1, 1.0), (9651.8, pure("Ta Lb2") / pure("Ta Lb1"))], cal) + lbn * law["M_over_Lb"] * family(e, de, TA_M, cal)
                v = [[high_fit(t, e, cal)[0], low_fit(t, e, cal)[0][1]] for t in (s + rng.poisson(add) for _ in range(20))]; v = np.array(v)
                inj[f"{n}, {pc} %"] = dict(added_Lb=round(lbn), found_Lb=round(float(v[:, 0].mean())), found_mass_percent=round(float(100 * v[:, 0].mean() / N / pure_cu / law["Lb_over_CuKa"]), 2), added_M=round(lbn * law["M_over_Lb"]), found_M=round(float(v[:, 1].mean())))
        r["ta_added_by_us"] = inj; print(json.dumps(inj))
        save.update({f"{k}_map_{n}": v.astype("f4") for n, v in W.items()}); save.update({f"{k}_mask_{n}": v for n, v in M.items()}); save[f"{k}_mask_spot"] = spot; save[f"{k}_e"] = e
        del cube, B
        print(k, json.dumps({a: b for a, b in r.items() if a not in ("regions", "ta_added_by_us")}))
    k = "ring2_440um"; near = save[f"{k}_around_copper"] + save[f"{k}_around_inside"]; near = near / res[k]["all_particles"]["net_counts"]
    y, e, cal, lines = silicon(); (si, ta), err, chi, _ = low_fit(y, e, cal, nb=False); v = silicon_move(y, e, cal); (s2, t2), _, chi2, _ = low_fit(y, e, cal, nb=False, move=v)
    res["known_silicon"] = dict(scale_from_brass=lines, peak_counts=round(si + ta), ta_share=round(float(ta / (si + ta)), 3), scale_off_by_eV=-v, ta_share_on_the_right_position=round(float(t2 / (s2 + t2)), 3), ta_Lb=[round(q) for q in high_fit(y, e, cal)])
    res["brass_control"] = brass_control(law); print("brass", res["brass_control"]); save["silicon"] = np.stack([e, y])
    m = (e > 1600) & (e < 1900); t = np.where(m, y - np.interp(e, [1600, 1900], [y[(e > 1580) & (e < 1620)].mean(), y[(e > 1890) & (e < 1920)].mean()]), 0).clip(0)
    cal = tuple(res[k]["cal"]); e2 = save[f"{k}_e"]; t = np.interp(cal[0] + cal[1] * e2 - v, e, t); t /= t.sum()         # on the scale of the wire spectra, at its nominal position
    res["counts_needed"] = count_test(t, near, e2, cal, law, rng)
    print(json.dumps(res["known_silicon"])); print(json.dumps(res["counts_needed"])); print(json.dumps(law))
    json.dump(res, open(f"{OUT}/si_or_ta.json", "w"), indent=1); np.savez_compressed(f"{OUT}/si_or_ta.npz", **save)


if __name__ == "__main__":
    main()
