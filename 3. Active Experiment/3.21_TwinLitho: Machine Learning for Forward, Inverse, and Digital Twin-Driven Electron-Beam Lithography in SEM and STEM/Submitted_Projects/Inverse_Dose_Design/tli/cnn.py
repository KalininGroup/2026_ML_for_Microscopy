"""Physics-trained CNN dose predictor.

A small U-Net maps a target mask to a dose map in one forward pass. It is
trained without dose labels: the TwinLitho forward model is re-implemented in
PyTorch (same separable two-Gaussian blur, zero padding, integer drift and
gain), and the loss is the same smooth-hinge threshold margin used by the
L-BFGS-B solver. The network therefore learns to solve the inverse problem
directly, for the nominal process it is trained on.

Training layouts are lines, dots and rings from seeds 1000+ (disjoint from the
host's train 0-11, held-out 100-103, our validation 50-61 and bowtie 200-207).
Bowties are never seen in training.
"""
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import geometry
from .solver import DEFAULTS


class TorchTwin(nn.Module):
    """Differentiable copy of twinlitho.TwinLitho.forward for a fixed process."""

    def __init__(self, twin):
        super().__init__()
        p = twin.process
        self.f, self.gain, self.dx, self.dy = p.fraction, p.gain, p.dx, p.dy
        self.register_buffer('kc', torch.tensor(twin.core, dtype=torch.float32))
        self.register_buffer('kh', torch.tensor(twin.halo, dtype=torch.float32))

    @staticmethod
    def _sep(x, k):
        r = (k.numel() - 1) // 2
        x = F.conv2d(x, k.view(1, 1, -1, 1), padding=(r, 0))   # rows (axis 0)
        return F.conv2d(x, k.view(1, 1, 1, -1), padding=(0, r))  # cols (axis 1)

    def forward(self, dose):
        e = (1 - self.f) * self._sep(dose, self.kc) + self.f * self._sep(dose, self.kh)
        out = torch.zeros_like(e)
        h, w = e.shape[-2:]
        dx, dy = self.dx, self.dy
        out[..., max(0, dy):min(h, h + dy), max(0, dx):min(w, w + dx)] = \
            e[..., max(0, -dy):min(h, h - dy), max(0, -dx):min(w, w - dx)]
        return self.gain * out


def torch_margin_loss(exposure, target, k=DEFAULTS['k'], margin=DEFAULTS['margin']):
    sign = 1 - 2 * target                    # -1 inside, +1 outside
    offset = torch.where(target > 0, 1 + margin, -(1 - margin))
    z = sign * exposure + offset
    return F.softplus(k * z).mean() / k


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GELU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.GELU())


class UNet(nn.Module):
    def __init__(self, ch=24, cap=4.0):
        super().__init__()
        self.cap = cap
        self.e1, self.e2, self.e3 = block(1, ch), block(ch, 2 * ch), block(2 * ch, 4 * ch)
        self.mid = block(4 * ch, 4 * ch)
        self.d3, self.d2, self.d1 = block(8 * ch, 2 * ch), block(4 * ch, ch), block(2 * ch, ch)
        self.out = nn.Conv2d(ch, 1, 1)

    def forward(self, t):
        a = self.e1(t)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))
        m = self.mid(c)
        x = self.d3(torch.cat([m, c], 1))
        x = self.d2(torch.cat([F.interpolate(x, scale_factor=2), b], 1))
        x = self.d1(torch.cat([F.interpolate(x, scale_factor=2), a], 1))
        return self.cap * torch.sigmoid(self.out(x) - 2.0)   # bounded in (0, cap)


def training_masks(n, start=1000, size=80, pitch=0.5):
    fams = ('lines', 'dots', 'rings')
    return np.stack([geometry(fams[i % 3], start + i, size, pitch) for i in range(n)]).astype(np.float32)


def train(twin, n_layouts=3000, epochs=40, batch=32, lr=2e-3, lam=DEFAULTS['lam'], seed=0, log=print,
          on_epoch=None):
    """on_epoch(epoch, net, mean_loss), if given, runs after each epoch (eval only; no effect on training)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sim = TorchTwin(twin)
    net = UNet(cap=twin.process.cap)
    data = torch.from_numpy(training_masks(n_layouts))[:, None]
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(data) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    for ep in range(epochs):
        idx = rng.permutation(len(data))
        tot = 0.0
        for j in range(len(data) // batch):
            t = data[idx[j * batch:(j + 1) * batch]]
            # cheap augmentation that keeps the geometry family: flips and 90-degree turns
            if rng.random() < 0.5:
                t = t.flip(-1)
            if rng.random() < 0.5:
                t = t.transpose(-1, -2)
            d = net(t)
            loss = torch_margin_loss(sim(d), t) + lam * d.mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        log(f'epoch {ep + 1}/{epochs} loss {tot / (len(data) // batch):.5f}')
        if on_epoch is not None:
            net.eval()
            with torch.no_grad():
                on_epoch(ep + 1, net, tot / (len(data) // batch))
            net.train()
    return net.eval()


class CNNPlanner:
    def __init__(self, net):
        self.net = net.eval()
        torch.set_num_threads(max(1, torch.get_num_threads()))

    @torch.no_grad()
    def __call__(self, mask):
        t = torch.from_numpy(np.asarray(mask, np.float32))[None, None]
        return self.net(t)[0, 0].double().numpy()


def save(net, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), path)


def load(path, cap=4.0):
    net = UNet(cap=cap)
    net.load_state_dict(torch.load(path, map_location='cpu'))
    return net.eval()
