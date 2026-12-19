# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""B + the three decisions: accept, request another view, abstain. Rule: ../PROTOCOL-DECISION.md.

The measurement is B's (same features and random forest), with one random forest per view. The decision uses "two tones" (Otsu's eta),
which needs no masks. STATUS: see the result at the end of the preregistration before trusting the decision.
"""
import os
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

os.environ["EXTRA"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import claude_code_r2 as b


def dos_tonos(img):
    """Otsu's eta in [0, 1]: how much of the grey-level variation is explained by splitting the image into two tones."""
    s = gaussian_filter(b.normalize(img), 1)
    h, e = np.histogram(s, bins=256)
    c = (e[:-1] + e[1:]) / 2
    w = np.cumsum(h) / h.sum()
    mu = np.cumsum(h * c) / h.sum()
    entre = (mu[-1] * w - mu) ** 2 / (w * (1 - w) + 1e-12)
    return float(entre.max() / max(s.var(), 1e-12))


class Metodo:
    def fit(self, ent):
        self.bosques, self.umbral = {}, {}
        for vista in ("bse_low", "bse_high"):
            b.VISTA = vista
            m = b.Metodo(); m.fit(ent)
            self.bosques[vista] = m
            self.umbral[vista] = float(np.median([dos_tonos(ent.image(r["roi"], vista)) for r in ent.regions]))

    def _medir(self, replay, vista):
        b.VISTA = vista
        out = self.bosques[vista].decidir(replay)
        eta = dos_tonos(replay.request(vista).image)          # the view was already requested: it is not charged again
        return out["fraction"], eta

    def decidir(self, replay):
        frac, eta = self._medir(replay, "bse_low")
        if eta >= self.umbral["bse_low"]:
            return {"fraction": frac, "accept": True, "risk": 1 - eta}
        frac, eta_alta = self._medir(replay, "bse_high")
        return {"fraction": frac, "accept": bool(eta_alta >= self.umbral["bse_high"]), "risk": 1 - eta}
