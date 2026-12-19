"""HH staircase from the raw frames: minority-domain area, wall length, wall displacement per frame vs bias and time."""
import numpy as np, pandas as pd
from scipy.ndimage import median_filter, binary_opening, binary_closing, gaussian_filter, label
from skimage.measure import find_contours
from scipy.optimize import curve_fit
M = pd.read_csv("2_1/output/pfm_series_metadata.csv"); g = M[M.series == "HH"].sort_values("frame")
V = g.TipVoltage.values.astype(float); t = g.t_meas_s.values.astype(float); n = len(V)
d = np.load("cache/pfm_raw_HH.npz"); A = d["amp"] * 1e12; P = np.deg2rad(d["phase"]); h = d["height"]
p0 = 0.5 * np.angle((A ** 2 * np.exp(2j * P)).mean()); PR = A * np.cos(P - p0)
px = 10000 / 512.0
print("phi0 %.1f deg ; PR distribution at frame 0: p10 %.1f p50 %.1f p90 %.1f pm ; last frame: %.1f %.1f %.1f" % (np.rad2deg(p0), *np.percentile(PR[0], [10, 50, 90]), *np.percentile(PR[-1], [10, 50, 90])))
minority = (PR[0] > 0).mean() < 0.5   # which sign is the minority at frame 0
sign = 1 if minority else -1
def clean(i):
    m = median_filter(((sign * PR[i]) > 0).astype(np.uint8), 9).astype(bool); m = binary_closing(binary_opening(m, iterations=3), iterations=3)
    lab, k = label(m)
    for j in range(1, k + 1):
        if (lab == j).sum() < 600: m[lab == j] = False
    return m
dom = np.stack([clean(i) for i in range(n)])
Ar = dom.sum((1, 2)) * px ** 2 / 1e6
def plen(m): return sum(np.hypot(*np.diff(c, axis=0).T).sum() for c in find_contours(gaussian_filter(m.astype(float), 2.5), 0.5)) * px / 1000
Pm = np.array([plen(m) for m in dom])
print("minority domain (sign %+d): area %.2f -> %.2f um2 ; wall length %.1f -> %.1f um" % (sign, Ar[0], Ar[-1], Pm[0], Pm[-1]))
dA = -np.diff(Ar); dt = np.diff(t); dx = dA / (0.5 * (Pm[1:] + Pm[:-1])) * 1000; up = np.diff(V) > 0
print("mean wall displacement / frame %.1f nm (std %.1f), %d/%d steps shrink; rising-bias steps %.1f nm (n=%d), falling %.1f nm (n=%d)" % (dx.mean(), dx.std(), (dx > 0).sum(), len(dx), dx[up].mean(), up.sum(), dx[~up].mean(), (~up).sum()))
for nm, x in (("V", V[1:]), ("running-max V", np.maximum.accumulate(V)[1:]), ("time", t[1:]), ("dV", np.diff(V))):
    print("   corr(dx, %s) = %.2f" % (nm, np.corrcoef(dx, x)[0, 1]))
f = lambda tt, Ainf, A0, tau, b: Ainf + (A0 - Ainf) * np.exp(-(tt / tau) ** b)
p, _ = curve_fit(f, t, Ar, p0=[5, Ar[0], 5000, 1], bounds=([0, 0, 100, 0.3], [40, 40, 1e6, 3]))
print("stretched exp: A_inf %.1f, tau %.0f s (%.0f min), beta %.2f, rms %.2f um2 | linear rms %.2f" % (p[0], p[2], p[2] / 60, p[3], (Ar - f(t, *p)).std(), np.std(Ar - np.polyval(np.polyfit(t, Ar, 1), t))))
# signed PR of the domains themselves: does it change with bias (electrostatic offset) while walls stand still?
inD = dom[0] & dom[-1]; outD = ~dom[0] & ~dom[-1]
print("mean PR inside stable minority domain vs stable majority domain (pm) over the series:")
for i in (0, 10, 20, 30, 38): print("   frame %2d V=%4.1f : inside %6.1f  outside %6.1f  difference %6.1f ; mean of both %6.1f" % (i, V[i], PR[i][inD].mean(), PR[i][outD].mean(), PR[i][inD].mean() - PR[i][outD].mean(), 0.5 * (PR[i][inD].mean() + PR[i][outD].mean())))
c = np.polyfit(V, 0.5 * np.array([PR[i][inD].mean() + PR[i][outD].mean() for i in range(n)]), 1)
print("  common (electrostatic-like) term: d<PR>/dV = %.2f pm/V" % c[0])
# height change: does topography move with the walls? (no)
print("height: frame0 rms %.2f nm, std of per-frame mean (drift) %.2f nm" % (1e9 * h[0].std(), 1e9 * h.mean((1, 2)).std()))
