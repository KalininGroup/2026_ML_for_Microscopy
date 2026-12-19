"""Análisis libre SIN máscaras (no cuenta como nodo): histogramas de las vistas bse_low.

Hipótesis a distinguir en AsCast_Detail_Nital (verdad 0,62 pero medida ~0,19):
  H1 polaridad invertida: valle profundo con la masa CLARA ~0,6-0,8.
  H2 sin separación de fases: valle poco profundo, masas intermedias.
También imprime el dwell de cada región desde index.json (Nital 0,3 / Vilella 0,5 µs).
"""
import json
from pathlib import Path

import numpy as np

DATOS = Path("repos/michack3-reliable-sem/data/processed")
MUESTRAS = ("AsCast", "Q980_0h_WC", "Q980_9h_AC")
SUFIJOS = ("Detail_Nital", "Detail_Vilella", "Overview_Nital", "Overview_Vilella")
VISTA = "bse_low"


def masa_otsu(a):
    h, _ = np.histogram(a, bins=256, range=(0.0, 1.0))
    p = h.astype(np.float64) / max(h.sum(), 1)
    c = (np.arange(256) + 0.5) / 256.0
    w0 = np.cumsum(p)
    w1 = 1.0 - w0
    m = np.cumsum(p * c)
    mu0 = m / np.maximum(w0, 1e-12)
    mu1 = (m[-1] - m) / np.maximum(w1, 1e-12)
    var = w0 * w1 * (mu0 - mu1) ** 2
    i = int(np.argmax(var))
    t = (i + 1) / 256.0
    prof = float(var[i] / max(float(np.var(a)), 1e-12))
    d = float(np.mean(a < t))
    return d, 1.0 - d, t, prof


idx = json.loads((DATOS / "index.json").read_text())
print("index.json tipo:", type(idx).__name__, "claves:", list(idx)[:12] if isinstance(idx, dict) else "lista")
elem = idx["regions"][0] if isinstance(idx, dict) and "regions" in idx else (idx[0] if isinstance(idx, list) else idx)
print("primer elemento:", json.dumps(elem, default=str)[:400])
print("roi|dwell|media|m_osc|m_clar|umbral|prof_valle")
for esp in MUESTRAS:
    for suf in SUFIJOS:
        roi = f"{esp}_{suf}"
        arr = np.load(DATOS / "images" / f"{roi}__{VISTA}.npy")
        a = np.clip((arr.astype(np.float64) - np.percentile(arr, 1)) /
                    max(np.percentile(arr, 99) - np.percentile(arr, 1), 1e-6), 0.0, 1.0)
        d, l, t, prof = masa_otsu(a)
        dwell = "?"
        if isinstance(idx, dict):
            for r in idx.get("regions", idx.get("rois", [])):
                if r.get("roi") == roi:
                    dwell = r.get("dwell") or r.get("views") or r.get("dwell_s")
        elif isinstance(idx, list):
            for r in idx:
                if r.get("roi") == roi:
                    dwell = r.get("dwell") or r.get("views") or r.get("dwell_s")
        print(f"{roi}|{dwell}|{float(arr.mean()):.1f}|{d:.3f}|{l:.3f}|{t:.3f}|{prof:.3f}")
