# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""O1: method B + object filter on the predicted mask (opening with r=3 and objects < 1000 px removed). See ../PROTOCOL-OBJECTS.md."""
import os
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_opening, label

os.environ["EXTRA"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import claude_code_r2 as b

RADIO, MIN_PX = 3, 1000
yy, xx = np.mgrid[-RADIO:RADIO + 1, -RADIO:RADIO + 1]
DISCO = (xx ** 2 + yy ** 2) <= RADIO ** 2


class Metodo(b.Metodo):
    def decidir(self, replay):
        img = replay.request(b.VISTA).image
        feats = b._rasgos(b.normalize(img))
        alto, ancho = feats.shape[:2]
        p = self.bosque.predict_proba(feats.reshape(-1, feats.shape[-1]))[:, self.pos] if self.pos is not None else np.zeros(alto * ancho)
        mascara = (p > 0.5).reshape(alto, ancho)
        abierta = binary_opening(mascara, structure=DISCO)
        etiquetas, n = label(abierta)
        tam = np.bincount(etiquetas.ravel(), minlength=n + 1)
        quedan = tam >= MIN_PX
        quedan[0] = False
        frac = float(quedan[etiquetas].mean())
        return {"fraction": frac, "accept": True, "risk": float(np.mean(4 * p * (1 - p)))}
