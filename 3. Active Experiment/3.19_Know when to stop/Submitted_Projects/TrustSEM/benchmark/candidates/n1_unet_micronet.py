# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""N1: U-Net with a MicroNet-ResNet18 encoder unfrozen at a low learning rate. See ../../PREREGISTRO.md."""
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from reliable_sem.core import normalize

SEMILLA = int(os.environ.get("SEED", "12345"))
VISTA = os.environ.get("VISTA", "bse_low")
PESOS = Path(__file__).resolve().parents[2] / ".venvs/micronet/pesos/resnet18_micronet_weights.pth"  # path adjusted to this repository (copy with no other changes)
PREENTRENADO = os.environ.get("PRETRAINED", "1") == "1"
LR_ENC = float(os.environ.get("LR_ENC", "1e-4"))
PASOS, LOTE, LADO = int(os.environ.get("PASOS", "1500")), 12, 192
DISP = "cuda" if torch.cuda.is_available() else "cpu"
MEDIA = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
DESV = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def bloque(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Red(nn.Module):
    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet18(weights=None)
        if PREENTRENADO:
            est = torch.load(PESOS, map_location="cpu", weights_only=True)
            faltan, sobran = r.load_state_dict(est, strict=False)
            if sobran or any(not k.startswith("fc.") for k in faltan):
                raise RuntimeError(f"pesos incompatibles {faltan[:3]} {sobran[:3]}")
        self.r = r
        self.register_buffer("media", MEDIA.clone()); self.register_buffer("desv", DESV.clone())
        self.d4 = bloque(512 + 256, 128)   # 1/16
        self.d3 = bloque(128 + 128, 64)    # 1/8
        self.d2 = bloque(64 + 64, 32)      # 1/4
        self.d1 = bloque(32 + 64, 16)      # 1/2
        self.sal = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        H, W = x.shape[-2:]
        x = (x.expand(-1, 3, -1, -1) - self.media) / self.desv
        r = self.r
        c1 = r.relu(r.bn1(r.conv1(x)))            # 64 @1/2
        l1 = r.layer1(r.maxpool(c1))              # 64 @1/4
        l2 = r.layer2(l1)                         # 128 @1/8
        l3 = r.layer3(l2)                         # 256 @1/16
        l4 = r.layer4(l3)                         # 512 @1/32
        up = lambda a, b: torch.cat([F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1)
        y = self.d4(up(l4, l3)); y = self.d3(up(y, l2)); y = self.d2(up(y, l1)); y = self.d1(up(y, c1))
        y = F.interpolate(y, size=(H, W), mode="bilinear", align_corners=False)
        return self.sal(y)


def aumentar(x, g):
    b = x.shape[0]
    gamma = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.7, 1.4, generator=g)
    cont = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.8, 1.25, generator=g)
    brillo = torch.empty(b, 1, 1, 1, device=x.device).uniform_(-0.12, 0.12, generator=g)
    x = x.clamp(0, 1) ** gamma
    x = (x - 0.5) * cont + 0.5 + brillo
    x = x + 0.03 * torch.randn(x.shape, device=x.device, generator=g)
    return x.clamp(0, 1)


_ENTRENADAS = {}   # same process, same training regions and same configuration -> same network (not retrained)


class Metodo:
    def fit(self, ent):
        clave = (tuple(sorted(r["roi"] for r in ent.regions)), SEMILLA, PREENTRENADO, LR_ENC, PASOS, VISTA)
        if os.environ.get("CACHE", "1") == "1" and clave in _ENTRENADAS:
            self.red = _ENTRENADAS[clave]
            return
        self._entrenar(ent)
        _ENTRENADAS[clave] = self.red

    def _entrenar(self, ent):
        torch.manual_seed(SEMILLA)
        g = torch.Generator(device=DISP); g.manual_seed(SEMILLA)
        imgs = [torch.from_numpy(normalize(ent.image(r["roi"], VISTA)).astype(np.float32)).to(DISP) for r in ent.regions]
        labs = [torch.from_numpy(np.asarray(ent.label(r["roi"])).astype(np.float32)).to(DISP) for r in ent.regions]
        self.red = Red().to(DISP)
        enc = list(self.red.r.parameters())
        ids = {id(p) for p in enc}
        dec = [p for p in self.red.parameters() if id(p) not in ids]
        opt = torch.optim.AdamW([{"params": enc, "lr": LR_ENC}, {"params": dec, "lr": 1e-3}], weight_decay=1e-4)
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
        x = F.pad(x, (0, (-ancho) % 32, 0, (-alto) % 32), mode="reflect")
        p = torch.sigmoid(self.red(x))[..., :alto, :ancho]
        riesgo = float((4 * p * (1 - p)).mean())
        if os.environ.get("RISK_TTA", "0") == "1":   # risk = dispersion of the fraction under 8 symmetries x 3 gammas (24 passes)
            fr = []
            for gam in (1.0, 0.8, 1.25):
                for r in range(4):
                    for fl in (False, True):
                        xx = torch.rot90(x.clamp(0, 1) ** gam, r, (2, 3))
                        xx = xx.flip(3) if fl else xx
                        q = torch.sigmoid(self.red(xx)); q = q.flip(3) if fl else q
                        q = torch.rot90(q, -r, (2, 3))[..., :alto, :ancho]
                        fr.append(float((q > 0.5).float().mean()))
            riesgo = float(np.std(fr))
        return {"fraction": float((p > 0.5).float().mean()), "accept": True, "risk": riesgo}
