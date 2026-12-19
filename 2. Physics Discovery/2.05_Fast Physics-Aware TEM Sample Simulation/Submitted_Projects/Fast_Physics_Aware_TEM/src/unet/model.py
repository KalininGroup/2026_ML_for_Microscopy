"""U-Net that corrects the mesoscale exit wave, followed by the (fixed) objective lens and camera of the twin."""
import math
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage as ndi
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hkphys as P  # noqa: E402

NW, NT, D, PATCH = 608, 864, 0.04, 256
PX = 89.5404 / 1024
D0 = PX / 1.5


class LensLayer(nn.Module):
    """Exit wave and incoherent intensity on the D0 grid -> image on the camera pixels of the patch (differentiable)."""

    def __init__(self, pad=0):
        super().__init__()
        xt = (np.arange(NT) - (NT - 1) / 2) * D
        x0 = -(NW - 1) / 2 * D0
        self.register_buffer("A", torch.tensor(P.sinc_matrix(xt, x0, D0, NW)), persistent=False)
        box = ndi.uniform_filter1d(np.eye(NT), int(round(PX / D)), axis=0, mode="nearest")
        self.size = PATCH + 2 * pad
        c = ((np.arange(self.size) - (self.size - 1) / 2) * PX - xt[0]) / D
        i = np.clip(np.floor(c).astype(int), 0, NT - 2)
        B = np.zeros((self.size, NT))
        B[np.arange(self.size), i] = 1 - (c - i)
        B[np.arange(self.size), i + 1] += c - i
        B = torch.tensor((B @ box).astype(np.float32))
        self.register_buffer("Bx", B, persistent=False)
        self.register_buffer("By", B.flip(0), persistent=False)              # camera rows run towards -y
        k = np.fft.fftfreq(NT, D)
        self.register_buffer("k2", torch.tensor(k[None] ** 2 + k[:, None] ** 2, dtype=torch.float64), persistent=False)
        lam = P.wavelength_nm(300.0)
        self.o = dict(lam=lam, Cs=1.2e6, ill=0.2e-3, delta=1.4e6 * 0.8 / (3e5 * math.sqrt(8 * math.log(2))))

    def H(self, df):
        o, k2 = self.o, self.k2[None]
        df = df.double()[:, None, None]
        chi = math.pi * o["lam"] * df * k2 + 0.5 * math.pi * o["Cs"] * o["lam"] ** 3 * k2 * k2
        sp = math.pi * o["ill"] * k2.sqrt() * (o["Cs"] * o["lam"] ** 2 * k2 + df)
        env = torch.exp(-sp * sp - 0.5 * math.pi ** 2 * o["lam"] ** 2 * o["delta"] ** 2 * k2 * k2)
        return torch.polar(env, -chi).to(torch.complex64)

    def forward(self, w, df):
        """w (B, 3, NW, NW): Re, Im, incoherent."""
        return self.image((self.A @ w.float()) @ self.A.T, df)

    def image(self, w, df):
        """The same for a wave on the D grid."""
        a = torch.fft.ifft2(torch.fft.fft2(torch.complex(w[:, 0], w[:, 1])) * self.H(df))
        return (self.By @ (a.real ** 2 + a.imag ** 2 + w[:, 2])) @ self.Bx.T


class ResLens(LensLayer):
    """Image of base + correction: base (B, 3, NT, NT) is the physics wave on the D grid, the correction is on the D0 grid."""

    def __init__(self, pad=0):
        super().__init__(pad)
        k = np.abs(np.fft.fftfreq(NT, D))
        lp = np.fft.ifft(np.fft.fft(np.eye(NT), axis=0) * np.clip((0.5 / D0 - k) / 0.4, 0, 1)[:, None], axis=0).real
        x, h = (np.arange(NW) - (NW - 1) / 2) * D0, (NT - 1) / 2 * D
        self.register_buffer("R", torch.tensor((P.sinc_matrix(np.clip(x, -h, h), -h, D, NT) @ lp).astype(np.float32)), persistent=False)

    def down(self, b):
        return (self.R @ b) @ self.R.T

    def forward(self, d, base, df):
        return self.image(base + (self.A @ d.float()) @ self.A.T, df)


def widen(state, cin):
    """Weights of a network with fewer inputs for one with cin inputs: the new inputs and the output layer start at zero."""
    s = dict(state); w = s["net.stem.weight"]
    s["net.stem.weight"] = torch.cat([w, w.new_zeros(w.shape[0], cin - w.shape[1], *w.shape[2:])], 1)
    for k in ("net.out.weight", "net.out.bias"):
        s[k] = torch.zeros_like(s[k])
    return s


class LN(nn.Module):
    """Layer norm over the channels of every pixel: no statistics of the patch, hence no patch-dependent offsets."""

    def __init__(self, c):
        super().__init__()
        self.n = nn.LayerNorm(c)

    def forward(self, x):
        return self.n(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class Block(nn.Module):
    def __init__(self, c, full=False, e=4):
        super().__init__()
        self.a = nn.Conv2d(c, c, 5 if full else 7, padding=2 if full else 3, groups=1 if full else c)
        self.n = LN(c)
        self.b = nn.Conv2d(c, e * c, 1)
        self.c = nn.Conv2d(e * c, c, 1)
        self.g = nn.Parameter(0.1 * torch.ones(1, c, 1, 1))

    def forward(self, x):
        return x + self.g * self.c(F.gelu(self.b(self.n(self.a(x)))))


class UNet(nn.Module):
    def __init__(self, cin=11, cout=3, ch=(48, 96, 192, 384), n=(2, 2, 4, 6)):
        super().__init__()
        self.stem = nn.Conv2d(cin, ch[0], 3, padding=1)
        self.enc = nn.ModuleList([nn.Sequential(*[Block(c, full=i == 0, e=2 if i < 2 else 4) for _ in range(k)]) for i, (c, k) in enumerate(zip(ch, n))])
        self.down = nn.ModuleList([nn.Sequential(LN(a), nn.Conv2d(a, b, 4, stride=2, padding=1)) for a, b in zip(ch, ch[1:])])
        self.up = nn.ModuleList([nn.Conv2d(b, 4 * a, 1) for a, b in zip(ch, ch[1:])])
        self.mix = nn.ModuleList([nn.Conv2d(2 * a, a, 1) for a in ch[:-1]])
        self.dec = nn.ModuleList([nn.Sequential(*[Block(c, full=i == 0, e=2 if i < 2 else 4) for _ in range(k)]) for i, (c, k) in enumerate(zip(ch[:-1], n))])
        self.out = nn.Conv2d(ch[0], cout, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        x = self.stem(x)
        s = []
        for i, e in enumerate(self.enc):
            x = e(x)
            if i < len(self.down):
                s.append(x)
                x = self.down[i](x)
        for i in reversed(range(len(s))):
            x = self.dec[i](self.mix[i](torch.cat([F.pixel_shuffle(self.up[i](x), 2), s[i]], 1)))
        return self.out(x)


class FastNet(nn.Module):
    """Small version: 2 x 2 pixels are folded into channels first, so nothing is computed on the full grid."""

    def __init__(self, cin=4, cout=3, ch=(48, 96, 192), n=(2, 2, 6)):
        super().__init__()
        self.body = UNet(4 * cin, 4 * cout, ch, n)

    def forward(self, x):
        return F.pixel_shuffle(self.body(F.pixel_unshuffle(x, 2)), 2)


def base_wave(x):
    """Known corrections of the mesoscale wave: film absorption at the atomic level, texture of thin layers."""
    a = torch.exp(-x[:, 9] / 10)
    c, s = torch.cos(x[:, 10]), torch.sin(x[:, 10])
    return torch.stack([a * (x[:, 0] * c - x[:, 1] * s), a * (x[:, 0] * s + x[:, 1] * c), a * a * x[:, 2]], 1)


class Surrogate(nn.Module):
    def __init__(self, fast=False, **kw):
        super().__init__()
        self.net = (FastNet if fast else UNet)(**kw)

    def forward(self, x, mask):
        """Exit wave (Re, Im) and incoherent intensity at the atomic level."""
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.device.type == "cuda"):
            d = self.net(x)
        return base_wave(x) + mask[:, None] * d.float()
