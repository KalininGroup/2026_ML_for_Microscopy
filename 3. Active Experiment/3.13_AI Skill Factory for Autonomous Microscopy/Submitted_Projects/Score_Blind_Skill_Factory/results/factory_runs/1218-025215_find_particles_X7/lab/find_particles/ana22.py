import sys, json, math
import numpy as np
from scipy import ndimage as ndi, signal
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
seed = 175
d = json.load(open(LAB + "exp22_last_s%d.json" % seed))
P = d["objects"]["particles"]
cx, cy = d["centre_nm"]; px = d["px_nm"]; n = d["n"]
o = json.load(open(LAB + "ana21_orient_s%d.json" % seed))
M = np.array(o["M"]); sr, sc = o["shift"]
size = [40.0, 120.0]; asp = [1.0, 1.6]


def aspect(p):
    s = p["size_nm"]
    return s["L"] / max(s.get("d", 1.0), 1e-6) if "L" in s else 1.0


im = np.load(LAB + "exp22_full_s%d.npy" % seed).astype(float)
bg = ndi.gaussian_filter(im, 30)
c = im / bg - 1.0
xs = np.array([p["x_nm"] for p in P]); ys = np.array([p["y_nm"] for p in P])
deq = np.array([p["equivalent_diameter_nm"] for p in P])
asps = np.array([aspect(p) for p in P])
pops = np.array([p["population"] for p in P])
dx = (xs - cx) / px; dy = (ys - cy) / px
col = M[0, 0] * dx + M[0, 1] * dy + n / 2 + sc
row = M[1, 0] * dx + M[1, 1] * dy + n / 2 + sr
wanted = (deq >= size[0]) & (deq <= size[1]) & (asps >= asp[0]) & (asps <= asp[1])
inb = (col > 60) & (col < n - 60) & (row > 60) & (row < n - 60)
print("in-frame wanted", int((wanted & inb).sum()), "all", int(inb.sum()))
for pp in ("MgO cube", "Au sphere", "ZnO rod"):
    s = (pops == pp) & inb
    print(pp, int(s.sum()), "deq median %.1f min %.1f max %.1f" % (np.median(deq[s]), deq[s].min(), deq[s].max()),
          "aspect median %.2f" % np.median(asps[s]), "wanted", int((s & wanted).sum()))


def zmap(c, r_px):
    R = int(3 * r_px) + 2
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    rr = np.hypot(yy, xx)
    disc = (rr <= r_px).astype(float); disc /= disc.sum()
    ring = ((rr >= 1.5 * r_px) & (rr <= 2.5 * r_px)).astype(float); ring /= ring.sum()
    r = signal.fftconvolve(c, (disc - ring)[::-1, ::-1], mode="same")
    mad = 1.4826 * np.median(np.abs(r - np.median(r)))
    return r / mad


cache = {}
res = []
for i in np.where(inb)[0]:
    r_px = round(max(1.5, deq[i] / 2 / px) * 2) / 2
    if r_px not in cache:
        cache[r_px] = zmap(c, r_px)
    zm = cache[r_px]
    r0, c0 = int(round(row[i])), int(round(col[i]))
    res.append((i, zm[r0 - 2:r0 + 3, c0 - 2:c0 + 3].min()))
idx = np.array([r[0] for r in res]); zz = np.array([r[1] for r in res])
w = wanted[idx]
print("FULL DOSE wanted n=%d median z %.1f frac<-5 %.2f <-4 %.2f <-3 %.2f" % (w.sum(), np.median(zz[w]), (zz[w] < -5).mean(), (zz[w] < -4).mean(), (zz[w] < -3).mean()))
for pp in ("MgO cube", "Au sphere", "ZnO rod"):
    s = (pops[idx] == pp)
    print(pp, "all: n=%d median z %.1f frac<-5 %.2f" % (s.sum(), np.median(zz[s]), (zz[s] < -5).mean()),
          "| wanted: n=%d median %.1f" % ((s & w).sum(), np.median(zz[s & w]) if (s & w).any() else 0))

# radial profile of the wanted particles (contrast vs r/r_eq), noise-limited average
rbins = np.linspace(0, 3.0, 13)
prof = {pp: [[] for _ in range(len(rbins) - 1)] for pp in ("MgO cube", "Au sphere", "ZnO rod")}
sm = ndi.gaussian_filter(c, 0.7)
yy, xx = np.mgrid[0:n, 0:n]
for i in np.where(inb & wanted)[0]:
    r_px = deq[i] / 2 / px
    R = int(3.2 * r_px) + 2
    r0, c0 = int(round(row[i])), int(round(col[i]))
    if r0 - R < 0 or c0 - R < 0 or r0 + R >= n or c0 + R >= n:
        continue
    sub = sm[r0 - R:r0 + R + 1, c0 - R:c0 + R + 1]
    g = np.hypot(*np.mgrid[-R:R + 1, -R:R + 1]) / r_px
    for k in range(len(rbins) - 1):
        s = (g >= rbins[k]) & (g < rbins[k + 1])
        if s.any():
            prof[pops[i]][k].append(sub[s].mean())
for pp, pr in prof.items():
    print(pp, "n", len(pr[0]), " ".join("%.4f" % (np.mean(v) if v else 0) for v in pr))
print("noise MAD of smoothed c: %.5f" % (1.4826 * np.median(np.abs(sm - np.median(sm)))))
