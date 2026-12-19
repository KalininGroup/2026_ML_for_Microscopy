import sys, json, math
import numpy as np
from scipy import ndimage as ndi
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 175
d = json.load(open(LAB + "exp20_last_s%d.json" % seed))
P = d["particles"] if "particles" in d else d["objects"]["particles"]
cx, cy = d["centre_nm"]
px = d["px_nm"]
n = d["n"]
size = [40.0, 120.0]
asp = [1.0, 1.6]
if len(sys.argv) > 2:
    size = [float(sys.argv[2]), float(sys.argv[3])]
if len(sys.argv) > 4:
    asp = [float(sys.argv[4]), float(sys.argv[5])]


def aspect(p):
    s = p["size_nm"]
    return s["L"] / max(s.get("d", 1.0), 1e-6) if "L" in s else 1.0


def load(f):
    im = np.load(LAB + f).astype(float)
    bg = ndi.gaussian_filter(im, 30)
    return im / bg - 1.0


c0 = load("exp20_noap_s%d.npy" % seed)
c1 = load("exp20_ap_s%d.npy" % seed)
xs = np.array([p["x_nm"] for p in P]); ys = np.array([p["y_nm"] for p in P])
deq = np.array([p["equivalent_diameter_nm"] for p in P])
asps = np.array([aspect(p) for p in P])
wanted = (deq >= size[0]) & (deq <= size[1]) & (asps >= asp[0]) & (asps <= asp[1])
print("particles", len(P), "wanted", int(wanted.sum()))
pop = {}
for p in P:
    pop[p["population"]] = pop.get(p["population"], 0) + 1
print(pop)

# orientation search: image(row, col) = A @ (x-cx, y-cy)/px + n/2
best = None
sm = ndi.gaussian_filter(c0, 1.5) - ndi.gaussian_filter(c0, 8)
for flip in (False, True):
    for rot in np.arange(-180, 180, 1.0):
        th = math.radians(rot)
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        M = R @ (np.array([[1, 0], [0, -1]]) if flip else np.eye(2))
        dx = (xs - cx) / px; dy = (ys - cy) / px
        col = M[0, 0] * dx + M[0, 1] * dy + n / 2
        row = M[1, 0] * dx + M[1, 1] * dy + n / 2
        ok = (col > 20) & (col < n - 20) & (row > 20) & (row < n - 20) & (deq > 30)
        v = ndi.map_coordinates(sm, [row[ok], col[ok]], order=1)
        s = v.mean()
        if best is None or s < best[0]:
            best = (s, flip, rot, M)
print("best", best[:3])
s, flip, rot, M = best
# refine: small shift search
dx = (xs - cx) / px; dy = (ys - cy) / px
col = M[0, 0] * dx + M[0, 1] * dy + n / 2
row = M[1, 0] * dx + M[1, 1] * dy + n / 2
bsh = None
ok = (col > 40) & (col < n - 40) & (row > 40) & (row < n - 40) & (deq > 30)
for sr in range(-10, 11):
    for sc in range(-10, 11):
        v = ndi.map_coordinates(sm, [row[ok] + sr, col[ok] + sc], order=1).mean()
        if bsh is None or v < bsh[0]:
            bsh = (v, sr, sc)
print("shift", bsh)
row = row + bsh[1]; col = col + bsh[2]
json.dump({"M": M.tolist(), "shift": [bsh[1], bsh[2]], "flip": flip, "rot": rot}, open(LAB + "ana21_orient_s%d.json" % seed, "w"))


def zmap(c, r_px):
    yy, xx = np.mgrid[-int(3 * r_px) - 2:int(3 * r_px) + 3, -int(3 * r_px) - 2:int(3 * r_px) + 3]
    rr = np.hypot(yy, xx)
    disc = (rr <= r_px).astype(float); disc /= disc.sum()
    ring = ((rr >= 1.5 * r_px) & (rr <= 2.5 * r_px)).astype(float); ring /= ring.sum()
    k = disc - ring
    from scipy import signal
    r = signal.fftconvolve(c, k[::-1, ::-1], mode="same")
    mad = 1.4826 * np.median(np.abs(r - np.median(r)))
    return r / mad


for name, c in (("noap", c0), ("ap", c1)):
    zs = []
    zo = []
    for i in range(len(P)):
        if not (60 < col[i] < n - 60 and 60 < row[i] < n - 60):
            continue
        if deq[i] < 15:
            continue
        r_px = max(1.5, deq[i] / 2 / px)
        zm = zmap(c, r_px) if False else None
    # cache zmaps by rounded radius
    cache = {}
    out_w, out_o = [], []
    for i in range(len(P)):
        if not (60 < col[i] < n - 60 and 60 < row[i] < n - 60):
            continue
        r_px = round(max(1.5, deq[i] / 2 / px) * 2) / 2
        if r_px not in cache:
            cache[r_px] = zmap(c, r_px)
        zm = cache[r_px]
        r0, c0_ = int(round(row[i])), int(round(col[i]))
        v = zm[r0 - 2:r0 + 3, c0_ - 2:c0_ + 3].min()
        (out_w if wanted[i] else out_o).append(v)
    out_w = np.array(out_w)
    print(name, "wanted n=%d median z %.2f  frac<-5: %.2f  frac<-4: %.2f  frac<-3: %.2f" % (
        len(out_w), np.median(out_w), (out_w < -5).mean(), (out_w < -4).mean(), (out_w < -3).mean()))
    out_o = np.array(out_o)
    print(name, "others n=%d median z %.2f frac<-5: %.2f" % (len(out_o), np.median(out_o), (out_o < -5).mean()))
