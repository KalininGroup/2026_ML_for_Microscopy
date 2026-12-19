"""Neural controls for the 150-sample within-scan comparison."""

import numpy as np
import torch as T
from torch import nn

dev = "cpu"


def masks():
    for k in [75, 50, 30]:
        for o in range(150 // k):
            yield k, "uniform", o, np.arange(o, 150, 150 // k)
        for seed in [71, 114, 211]:
            rng = np.random.default_rng(seed)
            yield k, "random", seed, np.sort(rng.choice(150, k, replace=False))
            b = np.arange(k + 1) * 150 // k
            yield k, "stratified", seed, rng.integers(b[:-1], b[1:])


class Net(nn.Module):
    def __init__(self, kind, h):
        super().__init__()
        self.kind = kind
        self.enc = nn.Sequential(
            nn.Linear(300, 192),
            nn.SiLU(),
            nn.Linear(192, h * (2 if kind == "vib" else 1)),
        )
        self.dec = nn.Sequential(nn.Linear(h, 192), nn.SiLU(), nn.Linear(192, 150))

    def forward(self, x, m, mu, sd):
        z = ((x - mu) / sd) * m
        code = self.enc(T.cat([z, m], 1))
        kl = 0.0
        if self.kind == "vib":
            code, lv = code.chunk(2, 1)
            lv = lv.clamp(-10, 5)
            kl = 0.5 * (code.square() + lv.exp() - lv - 1).mean()
            if self.training:
                code = code + T.randn_like(code) * (lv * 0.5).exp()
        p = self.dec(code) * sd + mu
        return T.where(m.bool(), x, p), kl


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(3, 48, 7, padding=3),
            nn.SiLU(),
            nn.Conv1d(48, 48, 7, padding=6, dilation=2),
            nn.SiLU(),
            nn.Conv1d(48, 32, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(32, 1, 3, padding=1),
        )

    def forward(self, x, m, mu, sd):
        # Fourier or linear base already filled. The caller never supplies hidden truth.
        a = T.stack([x / 10, m, (x - mu) / sd], 1)
        return T.where(m.bool(), x, x + self.conv(a)[:, 0]), 0.0


def prepare(y, m, kind, k, off, noise=0.0):
    x = T.where(m.bool(), y + T.randn_like(y) * noise if noise else y, 0.0)
    if kind == "regular":
        f = T.fft.rfft(x[:, off :: 150 // k].contiguous())
        if k % 2 == 0:
            f[:, -1] *= 0.5
        p = T.fft.irfft(f, n=150) * (150 / k)
        p = p.roll(off, 1)
    else:
        j = T.arange(150, device=dev)[None].expand_as(x)
        lo = T.where(m.bool(), j, -1).cummax(1).values
        hi = T.where(m.bool(), j, 150).flip(1).cummin(1).values.flip(1)
        lo = T.where(lo < 0, hi, lo)
        hi = T.where(hi >= 150, lo, hi)
        p = x.gather(1, lo) + (x.gather(1, hi) - x.gather(1, lo)) * (
            (j - lo) / (hi - lo).clamp_min(1)
        )
    return T.where(m.bool(), x, p)


def compare(pilots, test, steps=560):
    from .metrics import errors, passed

    z = T.tensor(pilots, dtype=T.float32)
    y = T.tensor(test, dtype=T.float32)
    mu, sd = z.mean(0), z.std(0).clamp_min(0.06)
    cases = []
    for k, g, o, a in masks():
        m = T.zeros(150)
        m[a.tolist()] = 1
        cases.append((k, "regular" if g == "uniform" else g, o, m))
    for name, h in [("residual", 0), ("vib", 32)]:
        T.manual_seed(119)
        model = Residual() if h == 0 else Net(name, h)
        opt = T.optim.AdamW(model.parameters(), lr=0.002)
        sched = T.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        rng = np.random.default_rng(93)
        for i in range(steps):
            k, g, o, m = cases[i % len(cases)]
            target = z[rng.integers(0, len(z), 96).tolist()]
            mask = m.expand(len(target), -1)
            pred, kl = model(prepare(target, mask, g, k, o), mask, mu, sd)
            loss = (
                nn.functional.smooth_l1_loss(pred, target, beta=0.08)
                + 0.05
                * (
                    (pred.amax(1) - target.amax(1)).abs().mean()
                    + (pred[:, 75:].amin(1) - target[:, 75:].amin(1)).abs().mean()
                )
                + 0.0001 * kl
            )
            opt.zero_grad()
            loss.backward()
            T.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
        model.eval()
        with T.no_grad():
            for k, g, o, m in cases[:2]:
                mask = m.expand(len(test), -1)
                pred, _ = model(prepare(y, mask, g, k, o), mask, mu, sd)
                yield name, o, passed(errors(test, pred.numpy())).mean()
