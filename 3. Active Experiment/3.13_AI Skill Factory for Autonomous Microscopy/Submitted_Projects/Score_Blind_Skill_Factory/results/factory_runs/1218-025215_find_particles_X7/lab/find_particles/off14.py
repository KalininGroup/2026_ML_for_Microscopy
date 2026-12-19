import sys, json
import numpy as np
from scipy import ndimage as ndi
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
seed = int(sys.argv[1]); deltas = [int(v) for v in sys.argv[2].split(",")]
ang = float(sys.argv[3]) if len(sys.argv) > 3 else 6.0
meta = json.load(open(LAB + "exp6_s%d_meta.json" % seed))
parts = json.load(open(LAB + "exp6_s%d_parts.json" % seed))
px = meta["px"]; n = 1024
a = np.deg2rad(ang); ca, sa = np.cos(a), np.sin(a)
rows, cols = [], []
for p in parts:
    dx, dy = p["x"] - meta["cx"], p["y"] - meta["cy"]
    dx, dy = ca * dx - sa * dy, sa * dx + ca * dy
    rows.append(0.5 * (n - 1) + dx / px); cols.append(0.5 * (n - 1) + dy / px)
rows = np.array(rows); cols = np.array(cols)


def flat(img):
    b = 8
    small = img.reshape(n // b, b, n // b, b).mean(axis=(1, 3))
    bg = ndi.zoom(ndi.gaussian_filter(ndi.median_filter(small, size=15, mode="nearest"), 2.0), b, order=1)
    return img / bg - 1


def disc_kernel(r):
    R = int(np.ceil(2.2 * r)) + 1
    y, x = np.mgrid[-R:R + 1, -R:R + 1]
    rr = np.hypot(x, y)
    k = (rr <= r).astype(float); k /= k.sum()
    ring = ((rr >= 1.4 * r) & (rr <= 2.0 * r)).astype(float); ring /= ring.sum()
    return k - ring


for d in deltas:
    c = flat(np.load(LAB + "exp6_s%d_d%d.npy" % (seed, d)).astype(float))
    for rad_fac in (0.5,):
        out = []
        sel = [i for i, p in enumerate(parts) if p["wanted"] and 20 < rows[i] < n - 20 and 20 < cols[i] < n - 20]
        # group by radius (px)
        resp = np.zeros(len(parts)); noise = {}
        zs = []
        for i in sel:
            r = max(0.5 * parts[i]["d"] / px * 0.85, 1.5)
            rk = round(r * 2) / 2
            if rk not in noise:
                f = ndi.convolve(c, disc_kernel(rk), mode="nearest")
                noise[rk] = (f, 1.4826 * np.median(np.abs(f[40:-40, 40:-40] - np.median(f[40:-40, 40:-40]))))
            f, s = noise[rk]
            zs.append(f[int(round(rows[i])), int(round(cols[i]))] / s)
        zs = np.array(zs)
        # contrast (raw)
        print("delta", d, "n", len(zs), "median z %.2f" % np.median(zs), "frac z<-3: %.2f  <-4: %.2f  <-5: %.2f  <-6: %.2f" % tuple(np.mean(zs < -t) for t in (3, 4, 5, 6)),
              "noise(r=4) %.5f" % noise[min(noise, key=lambda k: abs(k - 4))][1] if noise else "")
        ds = np.array([parts[i]["d"] for i in sel])
        for lo_, hi_ in ((40, 60), (60, 90), (90, 121)):
            mk = (ds >= lo_) & (ds < hi_)
            if mk.sum():
                print("   d %d-%d n %d median z %.2f frac<-4 %.2f" % (lo_, hi_, mk.sum(), np.median(zs[mk]), np.mean(zs[mk] < -4)))
