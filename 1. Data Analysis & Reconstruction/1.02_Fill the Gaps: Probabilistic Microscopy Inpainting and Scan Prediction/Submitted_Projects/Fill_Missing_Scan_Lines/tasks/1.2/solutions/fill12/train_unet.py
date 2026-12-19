"""Train the mask-aware residual U-Net with a heteroscedastic (mean + log sigma) head for task 1.2.
Training images only (test 24 and their +-3 neighbouring frames excluded, calibration 60 held out).
usage (repo root): .venv-shared/bin/python recon-a/fill12/train_unet.py --steps 6000 --seed 0
"""
import argparse, time
from pathlib import Path
import numpy as np, torch
from common import split, channels, read_image, make_mask, random_specs, linear_fill, norm_stats, UNet, ROOT

ap = argparse.ArgumentParser()
ap.add_argument('--steps', type=int, default=6000)
ap.add_argument('--bs', type=int, default=12)
ap.add_argument('--crop', type=int, default=192)
ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', default=str(ROOT / 'fill12' / 'ckpt' / 'unet12.pt'))
a = ap.parse_args()

rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
train, cal, _ = split()
chans = [c for p in train for c in channels(read_image(p))]
print(f'{len(train)} train images -> {len(chans)} channels, device {dev}', flush=True)
POOL = ['random_rows', 'pixel_runs', 'regular_rows', 'lines', 'lakes', 'blobs', 'fibonacci']


def draw_mask(shape):
    u = rng.random()
    if u < 0.6:
        specs = [('random_rows', {'fraction': float(rng.uniform(0.1, 0.6))})]
    elif u < 0.75:
        specs = [('regular_rows', {'interval': int(rng.integers(2, 5)), 'keep_every': bool(rng.random() < 0.5)})]
    else:
        specs = random_specs(rng, k=(1, 2), pool=POOL)
    m = make_mask(shape, specs, seed=int(rng.integers(2 ** 32)))
    return m


def sample():
    x = chans[rng.integers(len(chans))]
    m = draw_mask(x.shape)
    if m.all() or not m.any():
        return sample()
    mu, s = norm_stats(x, m)                          # whole-image stats, exactly as at test time
    if s < 1e-3 * (np.abs(x).max() + 1):
        return sample()
    H, W = x.shape; c = a.crop
    i, j = rng.integers(0, H - c + 1), rng.integers(0, W - c + 1)
    x, m = x[i:i + c, j:j + c], m[i:i + c, j:j + c]
    if m.all() or not m.any():
        return sample()
    if rng.random() < 0.5: x, m = x[:, ::-1], m[:, ::-1]
    if rng.random() < 0.5: x, m = x[::-1], m[::-1]
    lf = linear_fill(np.where(m, 0, x), m)
    if rng.random() < 0.5: x, lf, mu = -x, -lf, -mu   # contrast inversion (height <-> depth)
    return np.stack([(lf - mu) / s, m]), ((x - lf) / s)[None], m[None]


net = UNet().to(dev)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
t0 = time.time(); run = []
for step in range(1, a.steps + 1):
    b = [sample() for _ in range(a.bs)]
    inp = torch.tensor(np.stack([q[0] for q in b]), dtype=torch.float32, device=dev)
    tgt = torch.tensor(np.stack([q[1] for q in b]), dtype=torch.float32, device=dev)
    msk = torch.tensor(np.stack([q[2] for q in b]), dtype=torch.float32, device=dev)
    r, ls = net(inp)
    n = msk.sum().clamp(min=1)
    mse = ((r - tgt) ** 2 * msk).sum() / n
    nll = ((0.5 * ((r.detach() - tgt) ** 2) * torch.exp(-2 * ls) + ls) * msk).sum() / n
    loss = mse + 0.1 * nll
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    run.append((mse.item(), nll.item()))
    if step % 250 == 0:
        mm = np.mean(run, 0); run = []
        print(f'step {step} mse {mm[0]:.4f} nll {mm[1]:.3f} {time.time() - t0:.0f}s', flush=True)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
torch.save({'state': net.state_dict(), 'args': vars(a)}, a.out)
print('saved', a.out, f'{time.time() - t0:.0f}s')
