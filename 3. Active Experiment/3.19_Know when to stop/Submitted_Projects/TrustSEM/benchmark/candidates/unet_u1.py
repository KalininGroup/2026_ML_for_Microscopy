# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""U1: small U-Net with appearance augmentations. See ../PROTOCOL-UNET.md. Runs in the PyTorch (GPU) environment."""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from reliable_sem.core import normalize

SEMILLA = int(os.environ.get("SEED", "12345"))
VISTA = "bse_low"
PASOS, LOTE, LADO = 1500, 12, 192
DISP = "cuda" if torch.cuda.is_available() else "cpu"


def bloque(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, c=(16, 32, 64, 128)):
        super().__init__()
        self.enc = nn.ModuleList([bloque(1, c[0]), bloque(c[0], c[1]), bloque(c[1], c[2]), bloque(c[2], c[3])])
        self.fondo = bloque(c[3], c[3])
        self.dec = nn.ModuleList([bloque(c[3] * 2, c[2]), bloque(c[2] * 2, c[1]), bloque(c[1] * 2, c[0]), bloque(c[0] * 2, c[0])])
        self.sal = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        pieles = []
        for e in self.enc:
            x = e(x); pieles.append(x); x = F.max_pool2d(x, 2)
        x = self.fondo(x)
        for d, p in zip(self.dec, reversed(pieles)):
            x = F.interpolate(x, size=p.shape[-2:], mode="bilinear", align_corners=False)
            x = d(torch.cat([x, p], dim=1))
        return self.sal(x)


def aumentar(x, g):
    """x: (B,1,H,W) in [0,1]. Changes the appearance the way moving from one specimen to another would."""
    b = x.shape[0]
    gamma = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.7, 1.4, generator=g)
    cont = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.8, 1.25, generator=g)
    brillo = torch.empty(b, 1, 1, 1, device=x.device).uniform_(-0.12, 0.12, generator=g)
    x = x.clamp(0, 1) ** gamma
    x = (x - 0.5) * cont + 0.5 + brillo
    x = x + 0.03 * torch.randn(x.shape, device=x.device, generator=g)
    return x.clamp(0, 1)


class Metodo:
    def fit(self, ent):
        torch.manual_seed(SEMILLA)
        g = torch.Generator(device=DISP); g.manual_seed(SEMILLA)
        imgs = [torch.from_numpy(normalize(ent.image(r["roi"], VISTA)).astype(np.float32)).to(DISP) for r in ent.regions]
        labs = [torch.from_numpy(np.asarray(ent.label(r["roi"])).astype(np.float32)).to(DISP) for r in ent.regions]
        self.red = UNet().to(DISP)
        opt = torch.optim.Adam(self.red.parameters(), lr=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, PASOS)
        rng = np.random.default_rng(SEMILLA)
        self.red.train()
        for paso in range(PASOS):
            xs, ys = [], []
            for _ in range(LOTE):
                k = int(rng.integers(len(imgs))); h, w = imgs[k].shape
                i, j = int(rng.integers(0, h - LADO + 1)), int(rng.integers(0, w - LADO + 1))
                x, y = imgs[k][i:i + LADO, j:j + LADO], labs[k][i:i + LADO, j:j + LADO]
                r = int(rng.integers(4))
                x, y = torch.rot90(x, r), torch.rot90(y, r)
                if rng.random() < 0.5: x, y = x.flip(0), y.flip(0)
                xs.append(x); ys.append(y)
            x = aumentar(torch.stack(xs)[:, None], g); y = torch.stack(ys)[:, None]
            logit = self.red(x)
            p = torch.sigmoid(logit)
            dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
            perdida = F.binary_cross_entropy_with_logits(logit, y) + dice
            opt.zero_grad(); perdida.backward(); opt.step(); sched.step()
        self.red.eval()

    @torch.inference_mode()
    def decidir(self, replay):
        img = replay.request(VISTA).image
        x = torch.from_numpy(normalize(img).astype(np.float32)).to(DISP)[None, None]
        alto, ancho = x.shape[-2:]
        x = F.pad(x, (0, (-ancho) % 16, 0, (-alto) % 16), mode="reflect")
        p = torch.sigmoid(self.red(x))[..., :alto, :ancho]
        return {"fraction": float((p > 0.5).float().mean()), "accept": True, "risk": float((4 * p * (1 - p)).mean())}
