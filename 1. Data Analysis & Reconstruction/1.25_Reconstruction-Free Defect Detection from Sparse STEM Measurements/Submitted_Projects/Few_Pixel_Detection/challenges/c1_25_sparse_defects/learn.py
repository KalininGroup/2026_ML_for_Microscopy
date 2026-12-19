"""Two networks for the comparison, same size, same data (60 development images), any share of pixels from 0.5 to 100 %.
fill: completes the image; the site detector of direct.py then works on it.   find: draws a spot on every defect, straight from the sparse pixels.
python learn.py train fill|find STEPS ; python learn.py eval fill|find dev|val|test"""
import json, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from crystal import *
DEV = "cuda" if torch.cuda.is_available() else "cpu"; OUT = ROOT / "outputs/1.25"


class UNet(nn.Module):
    def __init__(self, c=48, depth=4):
        super().__init__(); b = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(), nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())
        w = [c * min(2 ** k, 6) for k in range(depth + 1)]; self.down = nn.ModuleList([b(3 if k == 0 else w[k - 1], w[k]) for k in range(depth + 1)]); self.up = nn.ModuleList([b(w[k + 1] + w[k], w[k]) for k in range(depth)]); self.out = nn.Conv2d(w[0], 1, 1)
    def forward(self, v, m):
        d = F.avg_pool2d(m, 9, 1, 4); x = torch.cat([v * m, m, F.avg_pool2d(v * m, 9, 1, 4) / (d + 1e-3)], 1); s = []
        for k, f in enumerate(self.down): x = f(x if k == 0 else F.max_pool2d(x, 2)); s.append(x)
        for k in reversed(range(len(self.up))): x = self.up[k](torch.cat([F.interpolate(x, scale_factor=2), s[k]], 1))
        return self.out(x)


def heat(d, s=2.):
    h = np.zeros((N, N), np.float32); yy, xx = np.mgrid[-7:8, -7:8]
    for a, b in d:
        i, j = int(round(a)), int(round(b))
        if 7 <= i < N - 7 and 7 <= j < N - 7: h[i-7:i+8, j-7:j+8] = np.maximum(h[i-7:i+8, j-7:j+8], np.exp(-((yy + i - a) ** 2 + (xx + j - b) ** 2) / 2 / s ** 2))
    return h


def train(kind, steps, batch=24, size=256):
    torch.manual_seed(0); X = [load(i) for i in split()[0]]; I = torch.tensor(np.stack([(x - 55) / 25 for x, _ in X]), device=DEV); H = torch.tensor(np.stack([heat(d) for _, d in X]), device=DEV); net = UNet().to(DEV); ema = UNet().to(DEV); ema.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), 6e-4, weight_decay=.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-4, steps, pct_start=.05); t = time.time(); run = 0
    for k in range(steps):
        n, r = torch.randint(len(I), (batch,)), torch.randint(N - size, (batch, 2)); g = int(torch.randint(8, (1,)))
        v, h = (torch.stack([A[a, b:b+size, c:c+size] for a, (b, c) in zip(n, r)])[:, None] for A in (I, H)); v, h = (torch.rot90(q.flip(-1) if g > 3 else q, g % 4, (2, 3)) for q in (v, h))
        f = torch.exp(torch.rand(batch, 1, 1, 1, device=DEV) * np.log(.005)); m = (torch.rand_like(v) < f).float()
        with torch.autocast(DEV, torch.bfloat16): o = net(v, m)
        o = o.float(); loss = F.mse_loss(o, v) if kind == "fill" else (F.binary_cross_entropy_with_logits(o, h, reduction="none") * (1 + 20 * h)).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step(); run += loss.item()
        with torch.no_grad(): [a.lerp_(b, .002 if k > 1000 else .05) for a, b in zip(ema.parameters(), net.parameters())]
        if (k + 1) % 1000 == 0: print(kind, k + 1, "loss %.4f" % (run / 1000), "%.0f s" % (time.time() - t), flush=True); run = 0; torch.save(ema.state_dict(), OUT / f"{kind}.pt")
    print(kind, "TRAINED", flush=True)


def infer(net, I, M):
    with torch.no_grad(), torch.autocast(DEV, torch.bfloat16): return net(*(torch.tensor(q.astype(np.float32), device=DEV)[None, None] for q in ((I - 55) / 25, M)))[0, 0].float().cpu().numpy()


def peaks(o):
    from scipy.ndimage import maximum_filter
    k = (o == maximum_filter(o, 7)) & (o > -6); return np.argwhere(k).astype(float), o[k]


def sites_job(a): J, d = a; x, _, _, l, _ = detect(J, np.ones((N, N), bool), PAR); return x, l


if __name__ == "__main__":
    if sys.argv[1] == "train": train(sys.argv[2], int(sys.argv[3])); sys.exit()
    from multiprocessing import get_context
    from evaluate import FR, PAR, prf
    from direct import detect, match
    kind, part = sys.argv[2:4]; S = dict(zip(("dev", "val", "test"), split()))[part]; S = S[::3] if part == "dev" else S; net = UNet().to(DEV).eval(); net.load_state_dict(torch.load(OUT / f"{kind}.pt", map_location=DEV)); T = OUT / f"thresholds_{kind}.json"; thr = {} if part == "dev" else json.load(open(T)); out = {}
    for f in FR:
        J, D, sec = [], [], []
        for i in S: I, d = load(i); M = mask(i, f); t = time.time(); o = infer(net, I, M); sec.append(time.time() - t); J.append(np.where(M, I, o * 25 + 55) if kind == "fill" else o); D.append(d)
        if kind == "fill":
            with get_context("fork").Pool(8) as p: Q = p.map(sites_job, list(zip(J, D)), chunksize=1)
        else: Q = [peaks(o) for o in J]
        R = []
        for i, (x, l), d, s in zip(S, Q, D, sec): h = match(x, d); R.append((i, f, kind, l, h, np.where(h >= 0, np.linalg.norm(x - d[np.maximum(h, 0)], axis=1), np.nan), len(d), s, None))
        if part == "dev": thr[str(f)] = prf(R); json.dump(thr, open(T, "w"))
        s = out[str(f)] = prf(R, thr[str(f)]); print(f"{kind:5s} {part} {100*f:5.1f}% F1 {s['f1']:.3f} P {s['precision']:.3f} R {s['recall']:.3f} AP {s['ap']:.3f} position {s['px']:.2f} px, network {s['sec']:.3f} s", flush=True)
    json.dump(out, open(OUT / f"eval_{kind}_{part}.json", "w"), default=float)
