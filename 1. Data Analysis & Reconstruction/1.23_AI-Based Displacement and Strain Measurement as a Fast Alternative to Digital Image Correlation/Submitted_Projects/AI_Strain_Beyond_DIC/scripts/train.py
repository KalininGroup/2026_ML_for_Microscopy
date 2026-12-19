"""Train RefineNet on synthetic pairs (ground truth known exactly).

python scripts/train.py --seed 0 --minutes 12 --out models/refine_s0.pt [--data data/synth/train] [--init models/x.pt]
"""
import argparse, glob, math, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aidic.net import RefineNet, refine  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--minutes", type=float, default=12)
ap.add_argument("--bs", type=int, default=24)
ap.add_argument("--lr", type=float, default=4e-4)
ap.add_argument("--out", default="models/refine_s0.pt")
ap.add_argument("--data", default="data/synth/train")
ap.add_argument("--init", default=None, help="fine-tune from these weights")
ap.add_argument("--lam_grad", type=float, default=4.0)
ap.add_argument("--heavy_noise", type=float, default=0.0, help="fraction of samples with SEM-like heavy noise")
a = ap.parse_args()
torch.manual_seed(a.seed)
np.random.seed(a.seed)
dev = "cuda"

files = sorted(glob.glob(str(ROOT / a.data / "**" / "shard_*.npz"), recursive=True))
D = {k: [] for k in ["ref", "def", "flow", "valid", "disc"]}
for f in files:
    z = np.load(f)
    for k in D:
        D[k].append(z[k])
D = {k: torch.from_numpy(np.concatenate(v)) for k, v in D.items()}
N = len(D["ref"])
print(f"{N} training pairs from {len(files)} shards", flush=True)

net = RefineNet().to(dev)
if a.init:
    net.load_state_dict(torch.load(a.init, map_location=dev))
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
print("params", sum(p.numel() for p in net.parameters()), flush=True)


def smooth_noise(B, H, W, amp):
    """Random smooth perturbation field (B,2,H,W) with per-sample amplitude amp (B,)."""
    g = int(np.random.choice([2, 3, 4, 6]))
    n = torch.randn(B, 2, g, g, device=dev)
    n = F.interpolate(n, size=(H, W), mode="bicubic", align_corners=True)
    n = n / (n.abs().amax(dim=(1, 2, 3), keepdim=True) + 1e-6)
    return n * amp.view(B, 1, 1, 1)


def batch():
    idx = torch.randint(0, N, (a.bs,))
    ref = D["ref"][idx].to(dev).float() / 255
    de = D["def"][idx].to(dev).float() / 255
    fl = D["flow"][idx].to(dev).float()
    va = D["valid"][idx].to(dev)
    di = D["disc"][idx].to(dev)
    # geometric augmentation (flow must transform consistently)
    if np.random.rand() < 0.5:
        ref, de, va, di = ref.flip(-1), de.flip(-1), va.flip(-1), di.flip(-1)
        fl = fl.flip(-1)
        fl[:, 0] = -fl[:, 0]
    if np.random.rand() < 0.5:
        ref, de, va, di = ref.flip(-2), de.flip(-2), va.flip(-2), di.flip(-2)
        fl = fl.flip(-2)
        fl[:, 1] = -fl[:, 1]
    if np.random.rand() < 0.5:
        ref, de, va, di = ref.transpose(-1, -2), de.transpose(-1, -2), va.transpose(-1, -2), di.transpose(-1, -2)
        fl = fl.transpose(-1, -2).flip(1)
    # photometric: random contrast/brightness on each image independently
    ref = ref * (1 + 0.2 * (torch.rand(a.bs, 1, 1, device=dev) - 0.5)) + 0.05 * (torch.rand(a.bs, 1, 1, device=dev) - 0.5)
    if a.heavy_noise > 0:
        ref, de = sem_noise(ref, de)
    return ref.contiguous(), de.contiguous(), fl.contiguous(), va, di


def _blur(x, s):
    """Gaussian blur of (B,H,W) with per-sample sigma s (B,) (0 = identity)."""
    r = 4
    t = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-0.5 * (t[None] / s.clamp(min=1e-3)[:, None]) ** 2)
    k = k / k.sum(1, keepdim=True)
    B = x.shape[0]
    y = F.conv2d(F.pad(x[None], (r, r, 0, 0), mode="reflect"), k[:, None, None, :], groups=B)
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), k[:, None, :, None], groups=B)
    return y[0]


def sem_noise(ref, de):
    """SEM-like nuisances on a random subset of the batch: strong independent shot/thermal noise,
    scan-line (row) offsets and blur of both images (also mimics a denoising pre-filter)."""
    B = ref.shape[0]
    sel = (torch.rand(B, device=dev) < a.heavy_noise).float().view(B, 1, 1)
    sig = 0.09 * torch.rand(B, 1, 1, device=dev) * sel
    srow = 0.02 * torch.rand(B, 1, 1, device=dev) * sel * (torch.rand(B, 1, 1, device=dev) < 0.5)
    bl = 1.5 * torch.rand(B, device=dev) * (torch.rand(B, device=dev) < 0.4) * sel.view(B)
    out = []
    for x in (ref, de):
        x = x + sig * torch.randn_like(x) + srow * torch.randn(B, x.shape[1], 1, device=dev)
        x = torch.where(bl.view(B, 1, 1) > 0.05, _blur(x, bl), x)
        out.append(x)
    return out


def grad_xy(f):
    return f[..., :, 1:] - f[..., :, :-1], f[..., 1:, :] - f[..., :-1, :]


B0 = 6  # ignore borders (warping needs context)
t_end = time.time() + 60 * a.minutes
step = 0
hist = []
total_steps_est = None
t_start = time.time()
while time.time() < t_end:
    ref, de, fl, va, di = batch()
    B, H, W = ref.shape
    # initial estimate = truth + smooth error (mimics a coarse estimator / previous iteration)
    r = torch.rand(B, device=dev)
    amp = torch.where(r < 0.25, 0.3 * torch.rand(B, device=dev), 3.0 * torch.rand(B, device=dev))
    init = fl + smooth_noise(B, H, W, amp)
    init = torch.where((torch.rand(B, 1, 1, 1, device=dev) < 0.15),
                       torch.round(fl.mean(dim=(2, 3), keepdim=True)).expand_as(fl), init)
    outs = refine(net, ref, de, init.detach(), n_iter=2, return_all=True)
    # stop gradient between iterations is implicit? no: keep it (unrolled), cheap at 2 iters
    m = va[:, None, B0:-B0, B0:-B0].float()
    loss = 0
    for k, (f, lb) in enumerate(outs):
        e = (f - fl)[..., B0:-B0, B0:-B0]
        l1 = (e.abs() * m).sum() / (2 * m.sum() + 1)
        w = 0.5 if k == 0 else 1.0
        loss = loss + w * l1
    f, lb = outs[-1]
    # gradient (strain) loss away from discontinuities
    gx, gy = grad_xy(f - fl)
    mg = (va & ~di)[:, None].float()
    mx = (mg[..., :, 1:] * mg[..., :, :-1])[..., B0:-B0, B0:-B0]
    my = (mg[..., 1:, :] * mg[..., :-1, :])[..., B0:-B0, B0:-B0]
    lg = (gx[..., B0:-B0, B0:-B0].abs() * mx).sum() / (2 * mx.sum() + 1) + \
         (gy[..., B0:-B0, B0:-B0].abs() * my).sum() / (2 * my.sum() + 1)
    loss = loss + a.lam_grad * lg
    # heteroscedastic Laplace NLL on the detached error (uncertainty head only), all pixels
    e = (f.detach() - fl)[..., B0:-B0, B0:-B0].abs().sum(1, keepdim=True)
    lbc = lb[..., B0:-B0, B0:-B0].clamp(-9, 5)
    nll = (e / torch.exp(lbc) + 2 * lbc).mean()
    loss = loss + 0.05 * nll
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    # cosine schedule on wall-clock fraction
    frac = min(1.0, (time.time() - t_start) / (60 * a.minutes))
    for gp in opt.param_groups:
        gp["lr"] = a.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * frac))) * min(1.0, (step + 1) / 300)
    opt.step()
    hist.append([l1.item(), lg.item(), nll.item()]) if step % 10 == 0 else None
    if step % 500 == 0 and step > 0:  # periodic checkpoint (survives power cuts)
        Path(ROOT / a.out).parent.mkdir(exist_ok=True, parents=True)
        torch.save(net.state_dict(), str(ROOT / a.out) + ".ckpt")
    if step % 500 == 0:
        h = np.mean(hist[-50:], 0) if hist else [0, 0, 0]
        print(f"step {step} t={time.time()-t_start:.0f}s l1={h[0]:.4f} lgrad={h[1]:.4f} nll={h[2]:.3f}", flush=True)
    step += 1
Path(ROOT / a.out).parent.mkdir(exist_ok=True, parents=True)
torch.save(net.state_dict(), ROOT / a.out)
print("saved", a.out, "steps", step, flush=True)
