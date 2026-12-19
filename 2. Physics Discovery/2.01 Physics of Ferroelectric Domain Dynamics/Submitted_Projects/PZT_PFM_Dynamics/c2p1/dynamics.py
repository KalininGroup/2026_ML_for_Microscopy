"""2.1 quantitative results from the recovered PFM panels: offsets, twin period, switching-bias heterogeneity, wall creep (HH)."""
import numpy as np, pandas as pd
from scipy.ndimage import median_filter, gaussian_filter, binary_erosion, binary_dilation, uniform_filter
M = pd.read_csv("2_1/output/pfm_series_metadata.csv")
D = np.load("cache/pfm_derived.npz")
L = lambda s: M[M.series == s].sort_values("frame")
# ---------- 1. bias of minimum mean amplitude (electrostatic/surface-potential offset candidate)
print("== amplitude minimum vs bias")
for s in ("CC", "DD"):
    V = D[f"{s}_V"]; a = D[f"{s}_amp"]; top = V.argmax(); bot = V.argmin()
    for nm, sl in (("up", slice(0, top + 1)), ("down", slice(top, bot + 1)), ("return", slice(bot, len(V)))):
        v, aa = V[sl], a[sl]; k = np.argmin(aa)
        print("  %s %-6s: min mean amplitude %.1f pm at V = %.1f ; amplitude at V=0 on this branch ~ %.1f" % (s, nm, aa[k], v[k], np.interp(0, v[np.argsort(v)], aa[np.argsort(v)])))
# ---------- 2. ferroelastic twin period from topography (CC, DD share the scan area)
print("== twin period from topography FFT (CC frame 0)")
T = np.load("cache/pfm_CC.npz")["topo"][0]; px_um = 4.0 / 250
T = T - gaussian_filter(T, 12); win = np.hanning(250)[:, None] * np.hanning(250)[None, :]
P = np.abs(np.fft.fftshift(np.fft.fft2(T * win))) ** 2
fy, fx = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(250, px_um)), np.fft.fftshift(np.fft.fftfreq(250, px_um)), indexing="ij"); fr = np.hypot(fx, fy)
rb = np.linspace(0.5, 12, 60); prof = [P[(fr >= a) & (fr < b)].mean() for a, b in zip(rb[:-1], rb[1:])]
k = int(np.argmax(prof)); print("  strongest spatial frequency %.2f 1/um -> period %.0f nm (radially averaged)" % ((rb[k] + rb[k + 1]) / 2, 1000 / ((rb[k] + rb[k + 1]) / 2)))
# ---------- 3. spatial scale of switching-bias heterogeneity vs twin period (DD, CC)
print("== switching-bias maps: spatial correlation length and spread")
for s in ("CC", "DD"):
    Vs = D[f"{s}_Vsw"]; m = np.isfinite(Vs); x = np.where(m, Vs - np.nanmean(Vs), 0.0)
    ac = np.fft.ifft2(np.abs(np.fft.fft2(x)) ** 2).real; ac /= ac[0, 0]; rr = np.hypot(*np.meshgrid(np.minimum(np.arange(250), 250 - np.arange(250)), np.minimum(np.arange(250), 250 - np.arange(250))))
    prof = [ac[(rr >= r) & (rr < r + 1)].mean() for r in range(0, 60)]
    lc = next((r for r, v in enumerate(prof) if v < 1 / np.e), 60) * px_um * 1000
    print("  %s: Vsw median %.1f V, std %.2f V, correlation length (1/e) %.0f nm" % (s, np.nanmedian(Vs), np.nanstd(Vs), lc))
# ---------- 4. HH: domain-wall motion under the staircase bias (creep analysis)
print("== HH wall motion")
d = np.load("cache/pfm_HH.npz"); ph = d["phase"]; g = L("HH"); V = g.TipVoltage.values.astype(float); t = g.t_meas_s.values.astype(float); n = len(V)
dom = np.stack([median_filter((ph[i] < 90).astype(np.uint8), 5).astype(bool) for i in range(n)])   # "0 deg" domains (shrinking)
px_nm = 10000 / 250.0
A = dom.sum((1, 2)) * px_nm ** 2 / 1e6                     # um^2
def perim(m): return (m ^ binary_erosion(m)).sum() * px_nm / 1000.0   # um (crude: boundary pixels)
Pm = np.array([perim(m) for m in dom])
print("  frames %d, scan 10 um, px %.0f nm ; domain area %.2f -> %.2f um^2 (%.0f%% of field -> %.0f%%)" % (n, px_nm, A[0], A[-1], 100 * A[0] / 100, 100 * A[-1] / 100))
v_nm_s = []; Vm = []
print("  frame  V(V)  dt(s)   dA(um2)  wall speed (nm/s)")
for i in range(1, n):
    dA = A[i - 1] - A[i]; dt = t[i] - t[i - 1]; pbar = 0.5 * (Pm[i] + Pm[i - 1])
    v = dA / pbar * 1000 / dt                              # um^2 / um -> um -> nm ; per s
    v_nm_s.append(v); Vm.append(V[i])
    print("  %3d  %5.1f  %5.0f  %7.3f  %7.2f%s" % (i, V[i], dt, dA, v, "   (bias decreased)" if V[i] < V[i - 1] else ""))
v_nm_s = np.array(v_nm_s); Vm = np.array(Vm)
up = np.array([V[i] > V[i - 1] for i in range(1, n)])
sel = up & (v_nm_s > 0.02)
if sel.sum() > 5:
    x = 1 / Vm[sel]; y = np.log(v_nm_s[sel]); c = np.polyfit(x, y, 1); r = np.corrcoef(x, y)[0, 1]
    print("  creep-type fit on %d rising-bias steps: ln v = %.2f + %.1f / V  (r = %.2f) -> activation voltage V0 = %.1f V" % (sel.sum(), c[1], c[0], r, -c[0]))
    # compare with linear v ~ V
    c2 = np.polyfit(Vm[sel], np.log(v_nm_s[sel]), 1); r2 = np.corrcoef(Vm[sel], np.log(v_nm_s[sel]))[0, 1]
    print("  alternative ln v vs V: slope %.2f /V (r = %.2f)" % (c2[0], r2))
# pinned versus mobile wall segments: pixels that belong to the wall at frame 0 and whether the final wall is within 2 px (80 nm) of them
w0 = dom[0] ^ binary_erosion(dom[0]); wN = dom[-1] ^ binary_erosion(dom[-1]); near = binary_dilation(wN, iterations=2)
print("  initial wall pixels still within 80 nm of a final wall: %.2f (pinned fraction) ; mobile fraction %.2f" % ((w0 & near).sum() / w0.sum(), 1 - (w0 & near).sum() / w0.sum()))
# hysteresis in the staircase: wall speed on the step after a bias decrease vs the preceding increase
dn = ~up
print("  mean wall speed on rising steps %.2f nm/s, on falling steps %.2f nm/s" % (v_nm_s[up].mean(), v_nm_s[dn].mean() if dn.any() else np.nan))
