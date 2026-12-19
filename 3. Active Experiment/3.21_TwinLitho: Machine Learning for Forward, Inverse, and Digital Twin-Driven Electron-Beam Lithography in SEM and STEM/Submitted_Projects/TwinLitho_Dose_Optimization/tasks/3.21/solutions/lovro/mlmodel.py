"""Physics-trained U-Net for TwinLitho: the network is trained THROUGH a differentiable copy of the simulator.

No imitation labels: the loss is the same development loss the L-BFGS planner minimises (class-balanced softplus on
the logit of exposure vs threshold), evaluated by the torch forward model (two-Gaussian PSF, drift, gain). With
`randomize=True` the training processes are drawn from a generic distribution around nominal (gain, core, drift),
which makes the plan robust without seeing the test shift.

Training data: random lines / dots / rings (TwinLitho's own generator, training seeds only) plus generic random
shapes (rectangles, ellipses, triangles, polygons). Bowties are never generated: they stay an unseen family.
"""
import math, sys, time
from dataclasses import replace
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ext" / "TwinLitho"))
from twinlitho import geometry, PRESETS  # noqa: E402

DEV = torch.device("cpu")
EXCLUDE = set(range(100, 104)) | set(range(200, 208)) | set(range(300, 304))


def gauss1d(sigma_px):
    r = int(math.ceil(4 * sigma_px)); x = torch.arange(-r, r + 1, dtype=torch.float32)
    w = torch.exp(-0.5 * (x / sigma_px) ** 2); return w / w.sum()


class TorchTwin:
    """Batched forward model; identical to TwinLitho.forward (zero boundary, integer drift, gain)."""
    def __init__(self, pitch=0.5, halo=13.0, fraction=0.18):
        self.pitch, self.fraction = pitch, fraction
        self.kh = gauss1d(halo / pitch)

    @staticmethod
    def sep(a, k):
        r = (k.numel() - 1) // 2
        a = F.conv2d(F.pad(a, (r, r, 0, 0)), k.view(1, 1, 1, -1))
        return F.conv2d(F.pad(a, (0, 0, r, r)), k.view(1, 1, -1, 1))

    def forward(self, dose, core, gain, dx, dy):
        """dose (B,1,H,W); core, gain: (B,) tensors; dx, dy: lists of ints."""
        out = torch.empty_like(dose)
        halo = self.sep(dose, self.kh)
        for b in range(dose.shape[0]):
            kc = gauss1d(float(core[b]) / self.pitch)
            e = (1 - self.fraction) * self.sep(dose[b:b + 1], kc) + self.fraction * halo[b:b + 1]
            e = torch.roll(e, shifts=(dy[b], dx[b]), dims=(2, 3))
            H, W = e.shape[2:]
            if dy[b] > 0: e[:, :, :dy[b]] = 0
            if dy[b] < 0: e[:, :, H + dy[b]:] = 0
            if dx[b] > 0: e[:, :, :, :dx[b]] = 0
            if dx[b] < 0: e[:, :, :, W + dx[b]:] = 0
            out[b] = gain[b] * e[0]
        return out


def dev_loss(e, target, c=24.0, margin=0.0):
    frac = target.mean(dim=(1, 2, 3), keepdim=True).clamp(1e-3, 1 - 1e-3)
    w_in, w_out = 0.5 / frac, 0.5 / (1 - frac)
    l = w_in * target * F.softplus(c * (1 + margin - e)) + w_out * (1 - target) * F.softplus(c * (e - 1 + margin))
    return l.mean()


def block(ci, co):
    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.GroupNorm(8, co), nn.SiLU(),
                         nn.Conv2d(co, co, 3, padding=1), nn.GroupNorm(8, co), nn.SiLU())


class UNet(nn.Module):
    def __init__(self, cin=3, b=32, cap=4.0):
        super().__init__()
        self.cap = cap
        self.e1, self.e2, self.e3 = block(cin, b), block(b, 2 * b), block(2 * b, 4 * b)
        self.mid = block(4 * b, 4 * b)
        self.d3, self.d2, self.d1 = block(8 * b, 2 * b), block(4 * b, b), block(2 * b, b)
        self.out = nn.Conv2d(b, 1, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(F.max_pool2d(e1, 2)); e3 = self.e3(F.max_pool2d(e2, 2))
        m = self.mid(e3)
        d3 = self.d3(torch.cat([m, e3], 1))
        d2 = self.d2(torch.cat([F.interpolate(d3, scale_factor=2), e2], 1))
        d1 = self.d1(torch.cat([F.interpolate(d2, scale_factor=2), e1], 1))
        return self.cap * torch.sigmoid(self.out(d1))


def inputs(target, process):
    """Channels: target, distance-to-edge (signed, nm), local density (halo scale)."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    t = np.asarray(target, float)
    sd = (distance_transform_edt(t) - distance_transform_edt(1 - t)) * process.pitch
    dens = gaussian_filter(t, process.halo / process.pitch, mode="constant")
    return np.stack([t, np.tanh(sd / 2.0), dens * 4.0])


def random_shape(rng, size=80, pitch=0.5):
    y, x = (np.indices((size, size)) - (size - 1) / 2) * pitch
    m = np.zeros((size, size), bool)
    for _ in range(rng.integers(1, 6)):
        cx, cy = rng.uniform(-12, 12, 2); kind = rng.integers(4)
        a, b = rng.uniform(0.8, 8, 2); th = rng.uniform(0, np.pi)
        u = (x - cx) * np.cos(th) + (y - cy) * np.sin(th); v = -(x - cx) * np.sin(th) + (y - cy) * np.cos(th)
        if kind == 0: m |= (np.abs(u) < a) & (np.abs(v) < b)
        elif kind == 1: m |= (u / a) ** 2 + (v / b) ** 2 < 1
        elif kind == 2: m |= (u > 0) & (u < 2 * a) & (np.abs(v) < 0.6 * u * b / a)   # wedge / triangle
        else: m |= np.abs(np.hypot(u, v) - a) < b / 4                                   # ring segment
    edge = size * pitch * 0.39
    return (m & (np.abs(x) < edge) & (np.abs(y) < edge)).astype(float)


def sample_target(rng, process, generic=True):
    if generic and rng.random() < 0.35:
        return random_shape(rng)
    fam = ("lines", "dots", "rings")[rng.integers(3)]
    while True:
        s = int(rng.integers(1000, 10 ** 7))
        if s not in EXCLUDE: break
    return geometry(fam, s, 80, process.pitch)


def train(process, steps=2500, batch=16, randomize=False, generic=True, seed=0, log_every=250, lr=2e-3):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = UNet().to(DEV); tw = TorchTwin(process.pitch, process.halo, process.fraction)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    t0 = time.time()
    for it in range(steps):
        tg = [sample_target(rng, process, generic) for _ in range(batch)]
        x = torch.tensor(np.stack([inputs(t, process) for t in tg]), dtype=torch.float32)
        T = torch.tensor(np.stack(tg)[:, None], dtype=torch.float32)
        if randomize:
            gain = torch.tensor(process.gain * rng.uniform(0.85, 1.15, batch), dtype=torch.float32)
            core = torch.tensor(process.core * rng.uniform(0.85, 1.25, batch), dtype=torch.float32)
            dx = [process.dx + int(rng.integers(-1, 2)) for _ in range(batch)]; dy = [process.dy + int(rng.integers(-1, 2)) for _ in range(batch)]
        else:
            gain = torch.full((batch,), process.gain); core = torch.full((batch,), process.core)
            dx = [process.dx] * batch; dy = [process.dy] * batch
        c = 8.0 + 40.0 * min(1.0, it / (0.7 * steps))
        dose = net(x)
        loss = dev_loss(tw.forward(dose, core, gain, dx, dy), T, c=c) + 1e-3 * dose.mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % log_every == 0 or it == steps - 1:
            print(f"it {it} loss {loss.item():.4f} c {c:.0f} ({time.time() - t0:.0f}s)", flush=True)
    return net


def predict(net, target, process):
    with torch.no_grad():
        x = torch.tensor(inputs(target, process)[None], dtype=torch.float32)
        return net(x)[0, 0].numpy().astype(float)
