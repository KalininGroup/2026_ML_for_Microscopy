# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""M1: MicroNet features (pretrained ResNet18, frozen) + the same random forest as method B.

Written protocol: ../PROTOCOL-MICRONET.md. Weights: huggingface.co/jstuckner/microscopy-resnet18-micronet (MIT),
encoder from github.com/nasa/pretrained-microscopy-models. No leakage: fit() only uses `entrenamiento`.
Separate environment: .venvs/micronet (PyTorch with GPU).
"""
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from sklearn.ensemble import RandomForestClassifier

from reliable_sem.core import normalize

SEMILLA = int(os.environ.get("SEED", "12345"))
VISTA = "bse_low"
PESOS = Path(__file__).resolve().parents[2] / ".venvs/micronet/pesos/resnet18_micronet_weights.pth"
PARCHE, MARGEN = 256, 32
PIXELES_POR_IMAGEN, SUBMUESTRA_PREDICCION = 8000, 100000
DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"


def _cargar_red():
    red = torchvision.models.resnet18(weights=None)
    estado = torch.load(PESOS, map_location="cpu", weights_only=True)
    faltan, sobran = red.load_state_dict(estado, strict=False)
    if sobran or any(not k.startswith("fc.") for k in faltan):   # never load partial weights silently
        raise RuntimeError(f"pesos incompatibles: faltan {faltan[:5]} sobran {sobran[:5]}")
    return red.eval().to(DISPOSITIVO)


RED = _cargar_red()
MEDIA = torch.tensor([0.485, 0.456, 0.406], device=DISPOSITIVO).view(1, 3, 1, 1)
DESV = torch.tensor([0.229, 0.224, 0.225], device=DISPOSITIVO).view(1, 3, 1, 1)


@torch.inference_mode()
def _rasgos_en(img, indices):
    """Features (n, 512) for the pixels `indices` of the image, patch by patch."""
    a = normalize(img).astype(np.float32)
    alto, ancho = a.shape
    relleno_h, relleno_w = (-alto) % PARCHE, (-ancho) % PARCHE
    ap = np.pad(a, ((MARGEN, MARGEN + relleno_h), (MARGEN, MARGEN + relleno_w)), mode="reflect")
    filas, cols = np.divmod(indices, ancho)
    out = np.zeros((indices.size, 512), dtype=np.float32)
    lado = PARCHE + 2 * MARGEN
    for y0 in range(0, alto, PARCHE):
        for x0 in range(0, ancho, PARCHE):
            sel = np.flatnonzero((filas >= y0) & (filas < y0 + PARCHE) & (cols >= x0) & (cols < x0 + PARCHE))
            if sel.size == 0:
                continue
            t = torch.from_numpy(ap[y0:y0 + lado, x0:x0 + lado].copy()).to(DISPOSITIVO)
            t = (t.expand(1, 3, lado, lado) - MEDIA) / DESV
            c1 = RED.relu(RED.bn1(RED.conv1(t)))
            l1 = RED.layer1(RED.maxpool(c1))
            l2 = RED.layer2(l1)
            l3 = RED.layer3(l2)
            xy = np.stack([cols[sel] - x0 + MARGEN, filas[sel] - y0 + MARGEN], axis=1).astype(np.float32)
            rejilla = torch.from_numpy((xy + 0.5) / lado * 2 - 1).to(DISPOSITIVO).view(1, 1, -1, 2)
            v = [F.grid_sample(m, rejilla, mode="bilinear", align_corners=False)[0, :, 0] for m in (c1, l1, l2, l3)]
            out[sel] = torch.cat(v, dim=0).T.float().cpu().numpy()
    return out


class Metodo:
    def fit(self, ent):
        rng = np.random.default_rng(SEMILLA)
        xs, ys = [], []
        for r in ent.regions:
            lab = np.asarray(ent.label(r["roi"]))
            idx = rng.choice(lab.size, size=min(PIXELES_POR_IMAGEN, lab.size), replace=False)
            xs.append(_rasgos_en(ent.image(r["roi"], VISTA), idx)); ys.append(lab.reshape(-1)[idx])
        X, y = np.concatenate(xs), np.concatenate(ys)
        self.bosque = RandomForestClassifier(n_estimators=120, max_depth=16, min_samples_leaf=30,
                                             class_weight="balanced", n_jobs=-1, random_state=SEMILLA).fit(X, y)
        self.pos = int(np.flatnonzero(self.bosque.classes_)[0])

    def decidir(self, replay):
        img = replay.request(VISTA).image
        n = img.size
        idx = np.arange(n)
        if n > SUBMUESTRA_PREDICCION:
            idx = np.random.default_rng(SEMILLA + 1).choice(n, size=SUBMUESTRA_PREDICCION, replace=False)
        p = self.bosque.predict_proba(_rasgos_en(img, idx))[:, self.pos]
        return {"fraction": float(np.mean(p > 0.5)), "accept": True, "risk": float(np.mean(4 * p * (1 - p)))}
