"""1.20: U-Net heatmap detector for atomic columns (Gaussian heatmap regression, as in the organisers' STO_unet.py
approach) + log-parabola sub-pixel refinement on the predicted heatmap. Trained on images 0-149, threshold picked
on 150-199 (the baseline's dev range 0-199), reported on 200-999 with the baseline's match() rule (copied verbatim
from peaks120.py, which copied STO_unet.match).
usage: heat120.py data120/x/datasets_In2Se3/N1000_clean10_low0_high90 [--minutes 15] [--seed 0]
"""
import sys, csv, json, time, argparse, collections, numpy as np, tifffile, torch, torch.nn as nn, torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from skimage.feature import peak_local_max
ap = argparse.ArgumentParser(); ap.add_argument("R"); ap.add_argument("--minutes", type=float, default=15)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--hsig", type=float, default=1.0)
A = ap.parse_args(); R = A.R; t00 = time.time()
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
PX = json.load(open(f'{R}/recipe.json'))['pixel_A']; TOL, MARGIN = 0.5 / PX, 0.8 / PX
meta = list(csv.DictReader(open(f'{R}/meta.csv'))); gt = collections.defaultdict(list)
for r in csv.DictReader(open(f'{R}/labels.csv')): gt[int(r['image_id'])].append((float(r['x_px']), float(r['y_px'])))
imgs = np.stack([tifffile.imread(f"{R}/{m['file']}").astype(np.float32) for m in meta]); S = imgs.shape[1]
imgs = (imgs - imgs.mean((1, 2), keepdims=True)) / imgs.std((1, 2), keepdims=True)

def match(P, G):  # verbatim rule from peaks120.py / STO_unet.match
    ins = lambda p: (MARGIN <= p[0] <= S - 1 - MARGIN) and (MARGIN <= p[1] <= S - 1 - MARGIN)
    pairs = []
    if len(P) and len(G):
        D = np.hypot(P[:, None, 0] - G[None, :, 0], P[:, None, 1] - G[None, :, 1])
        r, c = linear_sum_assignment(np.where(D <= TOL, D, 1e6))
        pairs = [(i, j) for i, j in zip(r, c) if D[i, j] <= TOL]
    mp, mg = {i for i, _ in pairs}, {j for _, j in pairs}
    tp = [(i, j) for i, j in pairs if ins(G[j])]
    fn = sum(1 for j in range(len(G)) if j not in mg and ins(G[j]))
    fp = sum(1 for i in range(len(P)) if i not in mp and ins(P[i]))
    return tp, fn, fp

yy, xx = np.mgrid[:S, :S].astype(np.float32)
def heat(i):
    h = np.zeros((S, S), np.float32)
    for x, y in gt[i]:
        x0, x1, y0, y1 = int(max(x - 5, 0)), int(min(x + 6, S)), int(max(y - 5, 0)), int(min(y + 6, S))
        if x1 <= x0 or y1 <= y0: continue
        g = np.exp(-((xx[y0:y1, x0:x1] - x) ** 2 + (yy[y0:y1, x0:x1] - y) ** 2) / (2 * A.hsig ** 2))
        h[y0:y1, x0:x1] = np.maximum(h[y0:y1, x0:x1], g)
    return h

def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(o, o, 3, padding=1), nn.ReLU(inplace=True))
class UNet(nn.Module):
    def __init__(s, c=24):
        super().__init__(); ch = [c, 2 * c, 4 * c]
        s.d = nn.ModuleList([blk(1, ch[0]), blk(ch[0], ch[1]), blk(ch[1], ch[2])])
        s.u = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, 2) for i in range(2)])
        s.ub = nn.ModuleList([blk(2 * ch[i], ch[i]) for i in range(2)]); s.h = nn.Conv2d(ch[0], 1, 1)
    def forward(s, x):
        sk = []
        for i, d in enumerate(s.d): x = d(x if i == 0 else F.max_pool2d(x, 2)); sk.append(x)
        for i in (1, 0): x = s.ub[i](torch.cat([s.u[i](x), sk[i]], 1))
        return s.h(x)

torch.manual_seed(A.seed); rng = np.random.default_rng(A.seed)
TR, VA, EV = list(range(0, 150)), list(range(150, 200)), list(range(200, len(imgs)))
H = np.stack([heat(i) for i in TR]); X = imgs[TR]
net = UNet().to(DEV); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4); tot = A.minutes * 60; t0 = time.time(); it = 0
print(f"train {len(TR)} imgs, device {DEV}", flush=True)
while time.time() - t0 < tot:
    idx = rng.integers(len(TR), size=8); P = 128
    ys, xs = rng.integers(0, S - P + 1, 8), rng.integers(0, S - P + 1, 8)
    xb = np.stack([X[j, y:y + P, x:x + P] for j, y, x in zip(idx, ys, xs)])[:, None]
    hb = np.stack([H[j, y:y + P, x:x + P] for j, y, x in zip(idx, ys, xs)])[:, None]
    xb, hb = torch.from_numpy(xb).to(DEV), torch.from_numpy(hb).to(DEV)   # no flips: label convention must stay fixed
    loss = ((net(xb) - hb) ** 2 * (1 + 4 * hb)).mean()
    for g in opt.param_groups: g["lr"] = 2e-3 * 0.5 * (1 + np.cos(np.pi * min(1, (time.time() - t0) / tot)))
    opt.zero_grad(); loss.backward(); opt.step(); it += 1
    if it % 300 == 0: print(f"it {it} t {time.time()-t0:.0f}s loss {loss.item():.5f}", flush=True)
net.eval()
def predict(ids):
    out = []
    with torch.no_grad():
        for k in range(0, len(ids), 16):
            out.append(net(torch.from_numpy(imgs[ids[k:k + 16]][:, None]).to(DEV)).cpu().numpy()[:, 0])
    return np.concatenate(out)
def peaks(h, thr):
    pk = peak_local_max(h, min_distance=2, threshold_abs=thr, exclude_border=False); out = []
    L = np.log(np.clip(h, 1e-4, None))
    for y, x in pk:
        dx = dy = 0.0
        if 0 < x < S - 1:
            d = L[y, x - 1] - 2 * L[y, x] + L[y, x + 1]; dx = 0.5 * (L[y, x - 1] - L[y, x + 1]) / d if d < 0 else 0.0
        if 0 < y < S - 1:
            d = L[y - 1, x] - 2 * L[y, x] + L[y + 1, x]; dy = 0.5 * (L[y - 1, x] - L[y + 1, x]) / d if d < 0 else 0.0
        out.append((x + np.clip(dx, -1, 1), y + np.clip(dy, -1, 1)))
    return np.array(out).reshape(-1, 2)
def run(ids, hm, thr):
    acc = collections.defaultdict(lambda: dict(tp=0, fn=0, fp=0, e=[]))
    for i, h in zip(ids, hm):
        G = np.array(gt[i]); P = peaks(h, thr); tp, fn, fp = match(P, G)
        for key in (meta[i]['group'], 'all'):
            a = acc[key]; a['tp'] += len(tp); a['fn'] += fn; a['fp'] += fp; a['e'] += [((P[p] - G[g]) * PX * 100).tolist() for p, g in tp]
    return acc
hv = predict(VA); best = None
for thr in (0.1, 0.2, 0.3, 0.4, 0.5):
    a = run(VA, hv, thr)['all']; f1 = 2 * a['tp'] / max(2 * a['tp'] + a['fp'] + a['fn'], 1)
    if best is None or f1 > best[0]: best = (f1, thr)
print(f"{it} iters in {time.time()-t0:.0f}s; val (150-199) best threshold {best[1]} F1 {best[0]:.4f}")
t1 = time.time(); he = predict(EV); acc = run(EV, he, best[1])
for key in sorted(acc):
    a = acc[key]; e = np.array(a['e']); rad = np.hypot(e[:, 0], e[:, 1]); n_gt = a['tp'] + a['fn']
    print(f"EVAL images 200-999 [{key:5s}] n_gt {n_gt} detection_rate {a['tp']/n_gt:.4f} false_per_gt {a['fp']/n_gt:.4f} | "
          f"radial error mean {rad.mean():.2f} pm std {rad.std():.2f} pm median {np.median(rad):.2f} pm | "
          f"bias x/y {e[:,0].mean():+.2f}/{e[:,1].mean():+.2f} pm, precision x/y {e[:,0].std():.2f}/{e[:,1].std():.2f} pm")
print(f"inference+matching {time.time()-t1:.1f}s; wall {time.time()-t00:.1f}s")
