"""1.5: blur-consistent AFM->PL map (PixTransform-style guided super-resolution, Lutio et al. ICCV 2019,
github.com/prs-eth/PixTransform) + deep ensemble for uncertainty, scored with the EXACT baseline protocol of
registration/scripts/uw_baseline.py: organizer PL ROI cubic-upsampled to 64x128, shift dy=-10 dx=-4, 4-fold
blocked CV over x, pooled held-out R^2.
The model predicts a sharp PL map f(AFM features) on the AFM grid; only its PSF-blurred version G*f is fitted to
(and scored against) the diffraction-limited PL, so f itself is the sub-diffraction prediction.
usage: pl15.py registration/data/uw [--seeds 8] [--psf 2]
"""
import sys, time, argparse, numpy as np, torch, torch.nn as nn
from skimage.transform import resize
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
ap = argparse.ArgumentParser(); ap.add_argument("D"); ap.add_argument("--seeds", type=int, default=8)
ap.add_argument("--psf", type=float, default=2.0); ap.add_argument("--dy", type=int, default=-10); ap.add_argument("--dx", type=int, default=-4)
ap.add_argument("--epochs", type=int, default=1500)
A = ap.parse_args(); t0 = time.time(); D = A.D; torch.set_num_threads(4)
topo, tfp, shift = (np.load(f"{D}/{n}.npy").astype(float) for n in ("topo", "tfp", "shift"))
pl = np.load(f"{D}/PL_brightness_ROI.npy")
yy, xx = np.mgrid[:64, :128]; Am = np.c_[xx.ravel(), yy.ravel(), np.ones(64 * 128)]
topo_f = topo - (Am @ np.linalg.lstsq(Am, topo.ravel(), rcond=None)[0]).reshape(64, 128)
chans = [topo_f, tfp, shift]
pl_up = resize(pl, (64, 128), order=3, mode="edge", anti_aliasing=False)
dy, dx = A.dy, A.dx; H, W = 64, 128
ya, yb = slice(max(dy, 0), H + min(dy, 0)), slice(max(-dy, 0), H + min(-dy, 0))
xa, xb = slice(max(dx, 0), W + min(dx, 0)), slice(max(-dx, 0), W + min(-dx, 0))
target = pl_up[yb, xb]; cols = np.broadcast_to(np.arange(W)[None], (H, W))[ya, xa]
edges = np.linspace(cols.min(), cols.max() + 1, 5).astype(int)
blocks = [(cols >= edges[i]) & (cols < edges[i + 1]) for i in range(4)]

def report(name, pred, extra=""):
    r2s = [r2_score(target[b], pred[b]) for b in blocks]
    print(f"  {name:58s} R2 pooled held-out = {r2_score(target.ravel(), pred.ravel()):+.3f} | per-block {np.round(r2s, 3).tolist()} {extra}")
    return r2_score(target.ravel(), pred.ravel())

# 0) baseline reproduction: ridge on sigma=2 blurred AFM (same as uw_baseline.py)
X = np.stack([gaussian_filter(c, 2)[ya, xa] for c in chans], -1); pred = np.zeros_like(target)
for b in blocks:
    tr = ~b; mu, sd = X[tr].mean(0), X[tr].std(0)
    m = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit((X[tr] - mu) / sd, target[tr]); pred[b] = m.predict((X[b] - mu) / sd)
print(f"shift dy={dy} dx={dx}, 4 x-blocks, pooled held-out R2 vs upsampled PL (baseline protocol)")
r_base = report("ridge, AFM blurred sigma=2 (baseline reproduction)", pred)

# features on the full AFM grid: raw + multi-scale blurs + local gradient magnitude, z-scored
feats = []
for c in chans:
    for s in (0, 1, 2, 4): feats.append(gaussian_filter(c, s) if s else c)
    gy, gx = np.gradient(gaussian_filter(c, 1)); feats.append(np.hypot(gy, gx))
F0 = np.stack(feats, 0); F0 = (F0 - F0.mean((1, 2), keepdims=True)) / F0.std((1, 2), keepdims=True)
Ft = torch.tensor(F0, dtype=torch.float32)[None]

def gauss_kernel(s):
    r = int(np.ceil(4 * s)); x = torch.arange(-r, r + 1, dtype=torch.float32); g = torch.exp(-x ** 2 / (2 * s * s)); g /= g.sum()
    return g, r
def blur(f, s):
    g, r = gauss_kernel(s); f = nn.functional.pad(f, (r, r, r, r), mode="reflect")
    f = nn.functional.conv2d(f, g.view(1, 1, 1, -1)); return nn.functional.conv2d(f, g.view(1, 1, -1, 1))

class PixNet(nn.Module):  # per-pixel MLP on AFM features (1x1 convs), as in PixTransform
    def __init__(s, cin, h=32):
        super().__init__(); s.n = nn.Sequential(nn.Conv2d(cin, h, 1), nn.ReLU(), nn.Conv2d(h, h, 1), nn.ReLU(), nn.Conv2d(h, 1, 1))
    def forward(s, x): return s.n(x)

def fit_predict(train_mask, seed, psf):
    torch.manual_seed(seed); net = PixNet(Ft.shape[1]); opt = torch.optim.Adam(net.parameters(), 3e-3, weight_decay=1e-4)
    tgt = torch.tensor(target, dtype=torch.float32); tm = torch.tensor(train_mask)
    mu, sd = tgt[tm].mean(), tgt[tm].std(); tz = (tgt - mu) / sd
    for ep in range(A.epochs):
        f = net(Ft); g = blur(f, psf)[0, 0][ya, xa]
        loss = ((g - tz)[tm] ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        f = net(Ft); g = blur(f, psf)[0, 0][ya, xa]
    return (g.numpy() * sd.item() + mu.item()), (f[0, 0].numpy() * sd.item() + mu.item())

# 1) blur-consistent per-pixel MLP ensemble, PSF sigma fixed a priori
for psf in (A.psf,):
    preds = np.zeros((A.seeds,) + target.shape); sharp = np.zeros((4, A.seeds, H, W)); resid_sd = np.zeros(target.shape)
    for bi, b in enumerate(blocks):
        for s in range(A.seeds):
            g, f = fit_predict(~b, s, psf); preds[s][b] = g[b]; sharp[bi, s] = f
            if s == 0: resid_sd[b] = np.std((g - target)[~b])            # aleatoric floor from training residual
    mean = preds.mean(0); epi = preds.std(0); tot = np.sqrt(epi ** 2 + resid_sd ** 2)
    cov = np.mean(np.abs(mean - target) <= 1.645 * tot); cov_e = np.mean(np.abs(mean - target) <= 1.645 * epi)
    r_new = report(f"PixTransform-MLP ensemble x{A.seeds}, psf sigma={psf}", mean,
                   f"| coverage90 ens+resid {cov:.3f}, ens-only {cov_e:.3f}")
np.save(f"{D}/../../../recon-a/run15_sharp_pl.npy" if False else "/dev/null", np.zeros(1))
print(f"delta vs ridge baseline: {r_new - r_base:+.3f}; wall {time.time() - t0:.1f}s")
