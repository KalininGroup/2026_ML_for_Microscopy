"""Task 1.2: mask-aware residual U-Net with an uncertainty head.
  head=gauss : outputs mean + log-variance (beta-NLL, arXiv:2203.09168), std conformally scaled on the cal split
  head=quant : outputs mean + q05 + q95 (pinball loss, QUTCC-style arXiv:2507.14760), conformally scaled
usage:
  unet12.py train --head gauss --minutes 20 --out run12/models/gauss.pt
  unet12.py infer --model run12/models/gauss.pt --scar run12/scar25 --frac 0.25 --out run12/recon25/unet_gauss
"""
import sys, time, argparse, csv, json
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).parent)); import lib12 as L

DEV = "mps" if torch.backends.mps.is_available() else "cpu"

def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(o, o, 3, padding=1), nn.ReLU(inplace=True))
class UNet(nn.Module):
    def __init__(self, cin=3, cout=2, c=32):
        super().__init__(); ch = [c, 2*c, 4*c, 8*c]
        self.d = nn.ModuleList([blk(cin, ch[0]), blk(ch[0], ch[1]), blk(ch[1], ch[2]), blk(ch[2], ch[3])])
        self.u = nn.ModuleList([nn.ConvTranspose2d(ch[i+1], ch[i], 2, 2) for i in range(3)])
        self.ub = nn.ModuleList([blk(2*ch[i], ch[i]) for i in range(3)])
        self.head = nn.Conv2d(ch[0], cout, 1)
    def forward(self, x):
        s = []
        for i, d in enumerate(self.d):
            x = d(x if i == 0 else F.avg_pool2d(x, 2)); s.append(x)
        for i in (2, 1, 0): x = self.ub[i](torch.cat([self.u[i](x), s[i]], 1))
        return self.head(x)

def inputs(img, miss):
    lin = L.linear_fill(img, miss)
    return np.stack([lin, miss.astype(np.float32), np.where(miss, 0, img).astype(np.float32)]), lin

def predict(model, img, miss, head):
    """img 2-D unit range; returns mean, sigma (unscaled), both 2-D."""
    x, lin = inputs(img, miss); H, W = img.shape
    ph, pw = (-H) % 16, (-W) % 16
    xt = F.pad(torch.from_numpy(x)[None], (0, pw, 0, ph), mode="reflect").to(DEV)
    with torch.no_grad(): o = model(xt)[0, :, :H, :W].cpu().numpy().astype(np.float64)
    mean = lin + o[0]
    sig = np.exp(0.5 * o[1]) if head == "gauss" else np.maximum(np.abs(o[1]), np.abs(o[2])) + 1e-6
    mean = np.where(miss, mean, img); return mean, sig

def train(a):
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    sp = L.get_split(); imgs = [c for n in sp["train"] for c in L.channels(L.load(L.IMG_DIR / n))]
    print(f"{len(imgs)} training channels from {len(sp['train'])} images, device {DEV}", flush=True)
    model = UNet(cout=2 if a.head == "gauss" else 3).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-4)
    P, B = 128, a.batch; t0 = time.time(); it = 0; tot = a.minutes * 60; hist = []
    while time.time() - t0 < tot:
        X, Y, M = [], [], []
        for _ in range(B):
            im = imgs[rng.integers(len(imgs))]; y0 = rng.integers(0, im.shape[0]-P+1); x0 = rng.integers(0, im.shape[1]-P+1)
            c = im[y0:y0+P, x0:x0+P]
            if rng.random() < .5: c = c[:, ::-1]
            if rng.random() < .5: c = c[::-1]
            if rng.random() < .3: c = 1 - c
            c = np.ascontiguousarray(c); m = L.row_masks(c.shape, rng); x, lin = inputs(c, m)
            X.append(x); Y.append(c - lin); M.append(m)
        X, Y, M = (torch.from_numpy(np.stack(v)).float().to(DEV) for v in (X, Y, M))
        o = model(X); e = o[:, 0] - Y; w = M / M.sum().clamp(min=1)
        if a.head == "gauss":
            lv = o[:, 1].clamp(-20, 5); var = lv.exp()
            nll = 0.5 * (lv + e.detach()**2 / var) * var.detach() ** 0.5   # beta-NLL, beta=0.5
            loss = (w * (e**2) * 100).sum() + (w * nll).sum()
        else:
            r = Y - o[:, 0].detach()                                      # quantiles of the residual around the mean
            pin = lambda q, t: torch.maximum(t * (r + q), (t - 1) * (r + q))  # q stored as negative/positive offsets
            loss = (w * (e**2) * 100).sum() + (w * (pin(o[:, 1], .05) + pin(-o[:, 2], .95))).sum() * 10
        lr = 2e-3 * 0.5 * (1 + np.cos(np.pi * min(1, (time.time()-t0)/tot)))
        for g in opt.param_groups: g["lr"] = lr
        opt.zero_grad(); loss.backward(); opt.step(); it += 1
        if it % 200 == 0:
            mse = float((w * e.detach()**2).sum()); hist.append(mse)
            print(f"it {it} t {time.time()-t0:.0f}s lr {lr:.2e} loss {loss.item():.4f} miss-mse {mse:.3e} (psnr {10*np.log10(1/mse):.2f})", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "head": a.head, "iters": it, "seed": a.seed, "minutes": a.minutes}, a.out)
    print(f"saved {a.out} after {it} iters, {time.time()-t0:.0f}s")

def load_model(p):
    ck = torch.load(p, map_location="cpu"); m = UNet(cout=2 if ck["head"] == "gauss" else 3)
    m.load_state_dict(ck["state"]); return m.to(DEV).eval(), ck["head"]

def calibrate(model, head, frac, seed=123):
    """split-conformal scale on the cal images with random_rows masks of the same fraction (no test data)."""
    sys.path.insert(0, str(L.ROOT / "kit12")); import scar
    rng = np.random.default_rng(seed); sig, err = [], []
    for n in L.get_split()["cal"]:
        for ch in L.channels(L.load(L.IMG_DIR / n)):
            m = scar.make_mask(ch.shape, [("random_rows", {"fraction": frac})], seed=int(rng.integers(1 << 31)))
            mu, s = predict(model, ch, m, head); sig.append(s[m]); err.append(np.abs(mu - ch)[m])
    return L.conformal_scale(sig, err)

def infer(a):
    model, head = load_model(a.model); t0 = time.time()
    k = calibrate(model, head, a.frac) if a.frac else 1.0
    print(f"conformal scale (cal split, random_rows {a.frac}): {k:.3f}")
    out = Path(a.out); uo = Path(str(out) + "_std"); out.mkdir(parents=True, exist_ok=True); uo.mkdir(parents=True, exist_ok=True)
    scard = Path(a.scar); n = 0; t1 = time.time()
    for row in csv.DictReader(open(scard / "manifest.csv")):
        img = L.load(scard / row["output"]); mk = L.load(scard / row["mask"]); mk = (mk[..., 0] if mk.ndim == 3 else mk) > 127
        mx = 65535.0 if Path(row["source"]).suffix.lower() in (".png",) or img.ndim == 2 else 255.0
        src = L.load(L.ROOT.parent / row["source"]) if (L.ROOT.parent / row["source"]).exists() else L.load(L.ROOT / row["source"])
        mx = 65535.0 if src.dtype == np.uint16 else 255.0
        chans = [img] if img.ndim == 2 else [img[..., c] for c in range(img.shape[-1])]
        mus, sgs = [], []
        for c in chans:
            u = np.nan_to_num(c.astype(np.float64) / mx); mu, s = predict(model, u, mk, head)
            mus.append(mu * mx); sgs.append(s * k * mx)
        stem = Path(row["output"]).stem
        np.save(out / f"{stem}.npy", np.stack(mus, -1).squeeze().astype(np.float32) if len(mus) > 1 else mus[0].astype(np.float32))
        np.save(uo / f"{stem}.npy", np.stack(sgs, -1).astype(np.float32) if len(sgs) > 1 else sgs[0].astype(np.float32)); n += 1
    print(f"inferred {n} images in {time.time()-t1:.1f}s (+calibration {t1-t0:.1f}s)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--head", default="gauss")
    ap.add_argument("--minutes", type=float, default=20); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out"); ap.add_argument("--model")
    ap.add_argument("--scar"); ap.add_argument("--frac", type=float, default=0)
    a = ap.parse_args(); train(a) if a.cmd == "train" else infer(a)
