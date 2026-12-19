"""1.20: heatmap U-Net (port of the organisers' STO_unet.py recipe to In2Se3) + optional 2D-Gaussian
refinement on the raw image. Trains on images 0-179, early-stop on 180-199 (all inside the baseline's
dev range 0-199), picks the peak threshold on 0-199 by F1 (as the baseline does), reports 200-999 with
the baseline's exact match rule (Hungarian, tol 0.5 A, margin 0.8 A).
usage (repo root): .venv-shared/bin/python recon-a/atoms120/unet120.py --steps 3000 --seed 0
"""
import argparse, csv, json, time, collections, sys
from pathlib import Path
import numpy as np, tifffile, torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment, least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fill12'))
from common import block  # noqa: E402  (same conv block as the 1.2 U-Net)
import torch.nn as nn  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='recon-a/data120/x/datasets_In2Se3/N1000_clean10_low0_high90')
ap.add_argument('--steps', type=int, default=3000)
ap.add_argument('--bs', type=int, default=16)
ap.add_argument('--sigma_A', type=float, default=0.4)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--ckpt', default='recon-a/atoms120/ckpt/unet120.pt')
ap.add_argument('--skip_train', action='store_true')
a = ap.parse_args()
torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
R = a.root
PX = json.load(open(f'{R}/recipe.json'))['pixel_A']
TOL, MARGIN, MIND = 0.5 / PX, 0.8 / PX, 1.5 / PX
meta = list(csv.DictReader(open(f'{R}/meta.csv')))
gt = collections.defaultdict(list)
for r in csv.DictReader(open(f'{R}/labels.csv')):
    gt[int(r['image_id'])].append((float(r['x_px']), float(r['y_px']), r['site']))
imgs = np.stack([tifffile.imread(f"{R}/{m['file']}").astype(np.float32) for m in meta])
S = imgs.shape[1]
mu = imgs.mean((1, 2), keepdims=True); sd = imgs.std((1, 2), keepdims=True) + 1e-6
X = (imgs - mu) / sd


def heatmap(pts, sig):
    yy, xx = np.mgrid[0:S, 0:S]
    hm = np.zeros((S, S), np.float32)
    for x, y, _ in pts:
        r0, c0 = int(round(y)), int(round(x)); r = int(np.ceil(4 * sig))
        y0, y1, x0, x1 = max(r0 - r, 0), min(r0 + r + 1, S), max(c0 - r, 0), min(c0 + r + 1, S)
        if y0 >= y1 or x0 >= x1:
            continue
        g = np.exp(-((xx[y0:y1, x0:x1] - x) ** 2 + (yy[y0:y1, x0:x1] - y) ** 2) / (2 * sig ** 2))
        hm[y0:y1, x0:x1] = np.maximum(hm[y0:y1, x0:x1], g)
    return hm


class Net(nn.Module):
    def __init__(self, base=32, depth=4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth)]
        self.down = nn.ModuleList(); c = 1
        for co in ch:
            self.down.append(block(c, co)); c = co
        self.up = nn.ModuleList()
        for co in reversed(ch[:-1]):
            self.up.append(nn.ModuleDict({'t': nn.ConvTranspose2d(c, co, 2, stride=2), 'b': block(2 * co, co)})); c = co
        self.head = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        sk = []
        for i, d in enumerate(self.down):
            x = d(x)
            if i < len(self.down) - 1:
                sk.append(x); x = F.max_pool2d(x, 2)
        for u in self.up:
            x = u['b'](torch.cat([u['t'](x), sk.pop()], 1))
        return self.head(x)


TR, VA = list(range(0, 180)), list(range(180, 200))
DEV, EV = list(range(0, 200)), list(range(200, len(imgs)))
net = Net().to(dev)
t0 = time.time()
if not a.skip_train:
    Y = np.stack([heatmap(gt[i], a.sigma_A / PX) for i in range(200)])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=a.steps, pct_start=0.05)
    best = 1e9
    for step in range(1, a.steps + 1):
        idx = rng.choice(TR, a.bs)
        x, y = X[idx].copy(), Y[idx].copy()
        if rng.random() < 0.5: x, y = x[:, :, ::-1], y[:, :, ::-1]
        if rng.random() < 0.5: x, y = x[:, ::-1], y[:, ::-1]
        k = int(rng.integers(4)); x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k, (1, 2))
        xt = torch.from_numpy(np.ascontiguousarray(x)[:, None]).to(dev)
        yt = torch.from_numpy(np.ascontiguousarray(y)[:, None]).to(dev)
        loss = ((net(xt) - yt) ** 2 * (1 + 4 * yt)).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if step % 250 == 0 or step == a.steps:
            with torch.no_grad():
                net.eval()
                vx = torch.from_numpy(X[VA][:, None]).to(dev); vy = torch.from_numpy(Y[VA][:, None]).to(dev)
                vl = float(((net(vx) - vy) ** 2 * (1 + 4 * vy)).mean()); net.train()
            if vl < best:
                best = vl; Path(a.ckpt).parent.mkdir(parents=True, exist_ok=True)
                torch.save(net.state_dict(), a.ckpt)
            print(f'step {step} loss {loss.item():.5f} val {vl:.5f} {time.time() - t0:.0f}s', flush=True)
net.load_state_dict(torch.load(a.ckpt, map_location=dev, weights_only=True)); net.eval()
t_train = time.time() - t0


def predict(ids, bs=50):
    out = np.empty((len(ids), S, S), np.float32)
    with torch.no_grad():
        for k in range(0, len(ids), bs):
            x = torch.from_numpy(X[ids[k:k + bs]][:, None]).to(dev); acc = 0
            for fl in [(), (-1,), (-2,), (-1, -2)]:
                y = net(x.flip(fl) if fl else x)
                acc = acc + (y.flip(fl) if fl else y)
            out[k:k + bs] = (acc / 4)[:, 0].cpu().numpy()
    return out


def peaks(h, thr):
    t = torch.from_numpy(h)[None, None]
    k = 2 * int(round(MIND / 2)) + 1
    mx = F.max_pool2d(t, k, stride=1, padding=k // 2)[0, 0].numpy()
    ys, xs = np.nonzero((h == mx) & (h > thr))
    res = []
    for y, x in zip(ys, xs):                      # 3x3 quadratic (as STO_unet.peaks_from_heatmap)
        dx = dy = 0.0
        if 0 < x < S - 1:
            p, q, r = h[y, x - 1], h[y, x], h[y, x + 1]; den = p - 2 * q + r
            dx = 0.5 * (p - r) / den if den < 0 else 0.0
        if 0 < y < S - 1:
            p, q, r = h[y - 1, x], h[y, x], h[y + 1, x]; den = p - 2 * q + r
            dy = 0.5 * (p - r) / den if den < 0 else 0.0
        res.append((x + np.clip(dx, -.5, .5), y + np.clip(dy, -.5, .5)))
    return np.array(res).reshape(-1, 2)


def gauss_refine(img, P, r=4):
    """Atomap-style refinement: fit a 2D Gaussian + offset to the raw image around each column."""
    out = P.copy()
    for n, (x, y) in enumerate(P):
        xi, yi = int(round(x)), int(round(y))
        y0, y1, x0, x1 = max(yi - r, 0), min(yi + r + 1, S), max(xi - r, 0), min(xi + r + 1, S)
        if (y1 - y0) < 5 or (x1 - x0) < 5:
            continue
        w = img[y0:y1, x0:x1].astype(np.float64); yy, xx = np.mgrid[y0:y1, x0:x1]
        f = lambda p: (p[0] * np.exp(-((xx - p[1]) ** 2 + (yy - p[2]) ** 2) / (2 * p[3] ** 2)) + p[4] - w).ravel()
        p0 = [w.max() - w.min(), x, y, 2.0, w.min()]
        try:
            s = least_squares(f, p0, bounds=([0, x - 1.5, y - 1.5, 0.5, -np.inf], [np.inf, x + 1.5, y + 1.5, 6, np.inf]))
            out[n] = s.x[1:3]
        except Exception:
            pass
    return out


def match(P, G):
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


def run(ids, H, thr, refine=False):
    acc = collections.defaultdict(lambda: dict(tp=0, fn=0, fp=0, e=[], site=collections.defaultdict(list)))
    for n, i in enumerate(ids):
        G = np.array([(x, y) for x, y, _ in gt[i]]); P = peaks(H[n], thr)
        if refine:
            P = gauss_refine(imgs[i], P)
        tp, fn, fp = match(P, G)
        for key in (meta[i]['group'], 'all'):
            q = acc[key]; q['tp'] += len(tp); q['fn'] += fn; q['fp'] += fp
            for p, g in tp:
                e = ((P[p] - G[g]) * PX * 100).tolist(); q['e'].append(e); q['site'][gt[i][g][2]].append(np.hypot(*e))
    return acc


t1 = time.time()
Hd = predict(DEV); He = predict(EV)
t_inf = (time.time() - t1) / len(imgs)
rows = []
for refine in (False, True):
    best = None
    for thr in (0.1, 0.2, 0.3, 0.4, 0.5):
        q = run(DEV, Hd, thr, refine)['all']; f1 = 2 * q['tp'] / max(2 * q['tp'] + q['fp'] + q['fn'], 1)
        if best is None or f1 > best[0]:
            best = (f1, thr)
    acc = run(EV, He, best[1], refine)
    tag = 'unet+gaussfit' if refine else 'unet'
    print(f'{tag}: threshold {best[1]} (dev F1 {best[0]:.4f})')
    for key in sorted(acc):
        q = acc[key]; e = np.array(q['e']); rad = np.hypot(e[:, 0], e[:, 1]); n_gt = q['tp'] + q['fn']
        line = dict(method=tag, group=key, n_gt=n_gt, det=q['tp'] / n_gt, fp_per_gt=q['fp'] / n_gt, mean_pm=rad.mean(),
                    std_pm=rad.std(), median_pm=float(np.median(rad)),
                    per_site_mean_pm={s: float(np.mean(v)) for s, v in q['site'].items()})
        rows.append(line)
        print(f"EVAL 200-999 [{key:5s}] n_gt {n_gt} detection_rate {line['det']:.4f} false_per_gt {line['fp_per_gt']:.4f} | "
              f"radial error mean {rad.mean():.2f} pm std {rad.std():.2f} pm median {np.median(rad):.2f} pm | "
              f"per site {{{', '.join(f'{s}: {v:.2f}' for s, v in line['per_site_mean_pm'].items())}}}", flush=True)
json.dump(dict(rows=rows, train_s=t_train, infer_s_per_img=t_inf), open('recon-a/atoms120/out_unet120.json', 'w'), indent=1)
print(f'train {t_train:.0f}s, inference {1000 * t_inf:.1f} ms/img, wall {time.time() - t0:.0f}s')
