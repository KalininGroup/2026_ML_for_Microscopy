"""1.11 baseline: patch U-Net on 9 annotated TEM images, 3-fold image-level CV.
Input = plain .TIF (top 2048 rows, no annotation tint). Target = mask from .nxs event2.
Usage: python -I bm_unet_cv.py <dir> [seconds_per_fold=170]"""
import sys, glob, os, time, warnings, logging
import numpy as np, h5py, tifffile, torch, torch.nn as nn, torch.nn.functional as F
from scipy.ndimage import gaussian_filter

warnings.filterwarnings("ignore"); logging.getLogger("tifffile").setLevel(logging.CRITICAL)
D = sys.argv[1]; SEC = float(sys.argv[2]) if len(sys.argv) > 2 else 170
dev = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0); rng = np.random.default_rng(0)
DS, P, BS = 2, 256, 16  # downsample factor, patch size, batch size

def load():
    out = []
    for nx in sorted(glob.glob(os.path.join(D, "*_Basall*.nxs"))):
        n = os.path.basename(nx).split("_")[2]
        with h5py.File(nx, "r") as h:
            m = h["entry1/measurement/event2/image1/image_2d/real"][()] > 0
        t = tifffile.imread(os.path.join(D, f"Os80_IIb_{n}.TIF"))
        t = (t if t.ndim == 2 else t[..., 0])[: m.shape[0], : m.shape[1]].astype(np.float32) / 255.0
        out.append((n, t, m))
    return out

def down(x):  # average pool by DS
    H, W = x.shape
    return x.reshape(H // DS, DS, W // DS, DS).mean((1, 3))

def blk(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True))

class UNet(nn.Module):
    def __init__(s, c=24):
        super().__init__()
        s.e1, s.e2, s.e3, s.e4 = blk(1, c), blk(c, 2 * c), blk(2 * c, 4 * c), blk(4 * c, 8 * c)
        s.d3, s.d2, s.d1 = blk(12 * c, 4 * c), blk(6 * c, 2 * c), blk(3 * c, c)
        s.o = nn.Conv2d(c, 1, 1)
    def forward(s, x):
        e1 = s.e1(x); e2 = s.e2(F.max_pool2d(e1, 2)); e3 = s.e3(F.max_pool2d(e2, 2)); e4 = s.e4(F.max_pool2d(e3, 2))
        up = lambda a, b: torch.cat([F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1)
        d = s.d3(up(e4, e3)); d = s.d2(up(d, e2)); d = s.d1(up(d, e1))
        return s.o(d)

def dice_iou(p, g):
    tp = float((p & g).sum()); fp = float((p & ~g).sum()); fn = float((~p & g).sum())
    return (2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0, tp / (tp + fp + fn) if tp + fp + fn else 1.0)

def batch(imgs, msks):
    xs, ys = [], []
    for _ in range(BS):
        k = rng.integers(len(imgs)); im, mk = imgs[k], msks[k]; H, W = im.shape
        if rng.random() < 0.7 and mk.any():  # centre on a membrane pixel most of the time
            yy, xx = np.nonzero(mk); j = rng.integers(len(yy))
            y0 = int(np.clip(yy[j] - rng.integers(P), 0, H - P)); x0 = int(np.clip(xx[j] - rng.integers(P), 0, W - P))
        else:
            y0, x0 = rng.integers(H - P + 1), rng.integers(W - P + 1)
        a, b = im[y0:y0 + P, x0:x0 + P], mk[y0:y0 + P, x0:x0 + P]
        r = rng.integers(4); a, b = np.rot90(a, r), np.rot90(b, r)
        if rng.random() < 0.5: a, b = a[:, ::-1], b[:, ::-1]
        a = np.clip((a - 0.5) * rng.uniform(0.8, 1.25) + 0.5 + rng.uniform(-0.1, 0.1), 0, 1)  # contrast / brightness jitter
        xs.append(a.copy()); ys.append(b.astype(np.float32).copy())
    return (torch.from_numpy(np.stack(xs))[:, None].to(dev), torch.from_numpy(np.stack(ys))[:, None].to(dev))

T0 = time.time()
data = load()
ids = [d[0] for d in data]
full_m = [d[2] for d in data]
im_s = [down(d[1]) for d in data]
mk_s = [down(d[2].astype(np.float32)) > 0.5 for d in data]
sm_full = [gaussian_filter(d[1], 4) for d in data]  # smoothed full-res image for the threshold baseline
print(f"device {dev} | images {len(data)} | full {data[0][1].shape} | train res {im_s[0].shape} | membrane frac mean {100*np.mean([m.mean() for m in full_m]):.2f}%")
perm = np.random.default_rng(0).permutation(len(data)); folds = [perm[i::3] for i in range(3)]
rows = []
for f, te in enumerate(folds):
    tr = [i for i in range(len(data)) if i not in te]
    # trivial baseline: dark-pixel threshold on smoothed image, threshold picked on the training images only
    ths = np.arange(0.2, 0.8, 0.01)
    best = max(ths, key=lambda t: np.mean([dice_iou(sm_full[i] < t, full_m[i])[0] for i in tr]))
    net = UNet().to(dev); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    t0 = time.time(); it = 0; net.train(); run = 0.0
    while time.time() - t0 < SEC:
        x, y = batch([im_s[i] for i in tr], [mk_s[i] for i in tr])
        for g in opt.param_groups: g["lr"] = 2e-3 * (0.5 * (1 + np.cos(np.pi * min(1, (time.time() - t0) / SEC))) * 0.95 + 0.05)
        lg = net(x); pr = torch.sigmoid(lg)
        loss = F.binary_cross_entropy_with_logits(lg, y) + 1 - (2 * (pr * y).sum() + 1) / (pr.sum() + y.sum() + 1)
        opt.zero_grad(); loss.backward(); opt.step(); it += 1; run = 0.98 * run + 0.02 * loss.item() if it > 1 else loss.item()
    net.eval()
    for i in te:
        with torch.no_grad():
            x = torch.from_numpy(im_s[i])[None, None].to(dev)
            pr = sum(torch.rot90(torch.sigmoid(net(torch.rot90(x, k, (2, 3)))), -k, (2, 3)) for k in range(4)) / 4  # 4-rotation TTA
            pr = F.interpolate(pr, size=full_m[i].shape, mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        g = full_m[i]
        d, j = dice_iou(pr > 0.5, g); dt, jt = dice_iou(sm_full[i] < best, g); da, ja = dice_iou(np.ones_like(g), g)
        rows.append((ids[i], d, j, dt, jt, da, ja))
        print(f"fold {f} test img {ids[i]} | unet dice {d:.3f} iou {j:.3f} | threshold(<{best:.2f}) dice {dt:.3f} iou {jt:.3f} | all-foreground dice {da:.3f} iou {ja:.3f}", flush=True)
    print(f"fold {f} done: {it} iters in {time.time()-t0:.0f}s, smoothed train loss {run:.3f}", flush=True)
r = np.array([x[1:] for x in rows])
print("=== 3-fold image-level CV, membrane class, scored at full 2048x2048 resolution, n=9 images ===")
for name, a, b in [("U-Net (plain TIF input)", 0, 1), ("intensity threshold", 2, 3), ("all-foreground", 4, 5)]:
    print(f"{name:26s} mean Dice {r[:,a].mean():.3f} (sd {r[:,a].std():.3f}, min {r[:,a].min():.3f}, max {r[:,a].max():.3f}) | mean IoU {r[:,b].mean():.3f}")
print("all-background             mean Dice 0.000 | mean IoU 0.000 (no membrane pixel predicted)")
print(f"wall_s total {time.time()-T0:.0f}")
