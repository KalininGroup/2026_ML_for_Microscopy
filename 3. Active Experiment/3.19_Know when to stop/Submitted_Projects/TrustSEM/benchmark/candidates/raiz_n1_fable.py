# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""N1: two phases at object scale; threshold at the midpoint between the two grey-level modes of the image itself. See PREREGISTRO.md (root)."""
import os

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, label

# Preregistered values; the environment variables exist only for the sensitivity analysis (N2).
SIGMA_PX = float(os.environ.get("N1_SIGMA", "4"))
SIGMA_H = float(os.environ.get("N1_SIGMA_H", "3"))
SEP_MIN = 10
VALLE_MAX = float(os.environ.get("N1_VALLE", "0.8"))
MIN_PX = int(os.environ.get("N1_MIN_PX", "1000"))
VISTA = os.environ.get("N1_VISTA", "bse_low")


def modos(s):
    """Returns (p1, p2, valle_rel) from the smoothed histogram of the smoothed grey level; p2=None if it is unimodal."""
    h = np.bincount(np.clip(np.rint(s), 0, 255).astype(int).ravel(), minlength=256) / s.size
    hs = gaussian_filter1d(h, SIGMA_H, mode="constant")
    picos = [i for i in range(256) if hs[i] > 0 and (i == 0 or hs[i] > hs[i - 1]) and (i == 255 or hs[i] >= hs[i + 1])]
    picos.sort(key=lambda i: -hs[i])
    p1 = picos[0]
    for p in picos[1:]:
        if abs(p - p1) < SEP_MIN:
            continue
        a, b = sorted((p, p1))
        valle = hs[a:b + 1].min()
        if valle <= VALLE_MAX * hs[p]:
            return p1, p, float(valle / hs[p]), hs
    return p1, None, 1.0, hs


def perturbar(img):
    """Only for N6 (simulated robustness to detector settings); without environment variables it does nothing."""
    c, g = float(os.environ.get("N1_CONTRASTE", "1")), float(os.environ.get("N1_GAMMA", "1"))
    if c == 1 and g == 1:
        return img
    a = np.asarray(img, dtype=np.float64)
    a = 255.0 * (a / 255.0) ** g
    a = (a - 128.0) * c + 128.0
    return np.clip(np.rint(a), 0, 255)


def quitar_pequenos(m, min_px=MIN_PX):
    if min_px <= 0:
        return m
    et, n = label(m)
    tam = np.bincount(et.ravel(), minlength=n + 1)
    q = tam >= min_px
    q[0] = False
    return q[et]


def segmentar(img, oscuro=True):
    s = gaussian_filter(np.asarray(img, dtype=np.float64), SIGMA_PX)
    p1, p2, valle, hs = modos(s)
    if p2 is None:
        return None, dict(p1=p1, p2=None, valle=1.0, t=None, s=s)
    t = 0.5 * (p1 + p2)
    m = (s < t) if oscuro else (s > t)
    return quitar_pequenos(m), dict(p1=p1, p2=p2, valle=valle, t=t, s=s)


class Metodo:
    def fit(self, ent):
        self.media = float(np.mean([ent.label(r["roi"]).mean() for r in ent.regions]))
        dif = [ent.image(r["roi"], VISTA)[ent.label(r["roi"])].mean() - ent.image(r["roi"], VISTA)[~ent.label(r["roi"])].mean() for r in ent.regions]
        self.oscuro = bool(np.nanmean(dif) < 0)  # nanmean: training regions with no carbide (bug fix, N3)

    def decidir(self, replay):
        m, info = segmentar(perturbar(replay.request(VISTA).image), self.oscuro)
        if m is None:
            return {"fraction": self.media, "accept": True, "risk": 1.0}
        return {"fraction": float(m.mean()), "accept": True, "risk": info["valle"]}
