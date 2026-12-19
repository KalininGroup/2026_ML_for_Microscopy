"""1.5 baseline: organizer ROI PL (22x40) -> AFM grid (64x128), integer-shift search, blocked-CV ridge AFM->PL."""
import sys, time, numpy as np
from skimage.transform import resize
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
t0 = time.time(); D = sys.argv[1]
topo, tfp, shift = (np.load(f"{D}/{n}.npy").astype(float) for n in ("topo", "tfp", "shift"))
pl = np.load(f"{D}/PL_brightness_ROI.npy")
print("AFM grid", topo.shape, "pixel 20um/128 = %.1f nm (x), 10um/64 = %.1f nm (y)" % (20e3/128, 10e3/64))
print("PL ROI", pl.shape, "PL raw is 90x90 px over 45 um -> 500 nm/px; ROI covers %.1f x %.1f um" % (pl.shape[1]*0.5, pl.shape[0]*0.5))
# plane-flatten topo
yy, xx = np.mgrid[:64, :128]
A = np.c_[xx.ravel(), yy.ravel(), np.ones(64*128)]
topo_f = topo - (A @ np.linalg.lstsq(A, topo.ravel(), rcond=None)[0]).reshape(64, 128)
z = lambda a: (a - a.mean()) / a.std()
chans = {"topo_flat": topo_f, "tfp": tfp, "shift": shift}
pl_up0 = resize(pl, (64, 128), order=3, mode="edge", anti_aliasing=False)

def corr(a, b): return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
def overlap(a, b, dy, dx):  # b shifted by (dy,dx) relative to a
    H, W = a.shape
    ya, yb = (slice(max(dy,0), H+min(dy,0)), slice(max(-dy,0), H+min(-dy,0)))
    xa, xb = (slice(max(dx,0), W+min(dx,0)), slice(max(-dx,0), W+min(-dx,0)))
    return a[ya, xa], b[yb, xb], (ya, xa)

print("\nPearson r of upsampled PL vs AFM channel, per flip of PL (no shift):")
flips = {"as-is": pl_up0, "flipud": pl_up0[::-1], "fliplr": pl_up0[:, ::-1], "rot180": pl_up0[::-1, ::-1]}
for fn, p in flips.items():
    print(f"  {fn:7s}", {k: round(corr(p, v), 3) for k, v in chans.items()})

def cv_r2(X, y, cols, nblk=4, label=""):
    """blocked spatial CV: hold out contiguous column blocks (each ~%d cols)."""
    edges = np.linspace(cols.min(), cols.max()+1, nblk+1).astype(int)
    pred = np.zeros_like(y); r2s = []
    for i in range(nblk):
        te = (cols >= edges[i]) & (cols < edges[i+1]); tr = ~te
        mu, sd = X[tr].mean(0), X[tr].std(0)
        m = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit((X[tr]-mu)/sd, y[tr])
        pred[te] = m.predict((X[te]-mu)/sd); r2s.append(r2_score(y[te], pred[te]))
    print(f"  {label:46s} R2 pooled held-out = {r2_score(y, pred):+.3f} | per-block {np.round(r2s,3).tolist()}")

def run(tag, p, dy, dx, sigma=0):
    feats = []
    for k, v in chans.items():
        v2 = gaussian_filter(v, sigma) if sigma else v
        a, b, (ya, xa) = overlap(v2, p, dy, dx); feats.append(a.ravel())
    cols = np.broadcast_to(np.arange(128)[None, :], (64, 128))[ya, xa].ravel()
    cv_r2(np.stack(feats, 1), b.ravel(), cols, label=tag)

print("\nBrute-force integer shift search (+-10 px y, +-16 px x), maximise |r| PL vs tfp / topo_flat:")
best = {}
for fn, p in flips.items():
    for k in ("tfp", "topo_flat"):
        r_best = max(((abs(corr(*overlap(chans[k], p, dy, dx)[:2])), dy, dx) for dy in range(-10, 11) for dx in range(-16, 17)))
        best[(fn, k)] = r_best
        print(f"  flip={fn:7s} ref={k:9s} best |r|={r_best[0]:.3f} at dy={r_best[1]:+d} dx={r_best[2]:+d} px")

print("\nRidge(topo_flat, tfp, shift) -> PL, 4-fold blocked spatial CV over x (32-col = 5 um blocks):")
run("as-is orientation, no shift, raw AFM", pl_up0, 0, 0)
run("as-is, no shift, AFM blurred sigma=2px(~310nm)", pl_up0, 0, 0, sigma=2)
r, dy, dx = best[("as-is", "tfp")]
run(f"as-is, shift dy={dy:+d} dx={dx:+d} (tfp search), raw", pl_up0, dy, dx)
run(f"as-is, shift dy={dy:+d} dx={dx:+d} (tfp search), blurred", pl_up0, dy, dx, sigma=2)
(fn, k), (r, dy, dx) = max(best.items(), key=lambda kv: kv[1][0])
run(f"best-|r| combo flip={fn} ref={k} dy={dy:+d} dx={dx:+d}, blur", flips[fn], dy, dx, sigma=2)
# null control: PL rotated 180 + large circular roll breaks correspondence
run("NULL control: PL circularly rolled by 64 cols", np.roll(pl_up0, 64, axis=1), 0, 0, sigma=2)
print("wall %.1fs" % (time.time() - t0))
