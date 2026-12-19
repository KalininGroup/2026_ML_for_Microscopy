# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Candidate R3 (Claude Code) — REGISTERED IN A WRITTEN PROTOCOL in notas/STATE.md (2026-12-15 23:15) before implementing it.

Hypothesis: random forest B (multiscale features with within-image rank normalization; see borradores/mimo/candidato_mimo.py,
reused with attribution) gives more signal with `bse_high` (within-specimen correlation ~0.60 vs ~0.2), and its own
ambiguity on `bse_low` weakly predicts when the expensive view helps. Sequential policy with NO other tuning:
  1. request bse_low; ambiguity a = mean(4·p·(1−p)) of the bse_low random forest;
  2. if a <= tau: accept the bse_low fraction;  otherwise: request bse_high and use a second random forest (trained on high views).
tau (training only): median of the ambiguity predicted by cross-validation ACROSS training specimens
(if there is only one specimen, as in the internal bench: leave one region out; this underestimates the ambiguity; it is declared).
No leakage: fit() uses only `entrenamiento`; decidir() only replay.request(...). A single internal run.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from sklearn.ensemble import RandomForestClassifier

from reliable_sem.core import normalize

PIXELES_POR_REGION, SUBMUESTRA, SEMILLA, BINS = 8000, 100000, 12345, 256
VISTAS = ("bse_low", "bse_high")


def _rango01(ch):
    h, edges = np.histogram(ch, bins=BINS)
    cdf = np.cumsum(h).astype(np.float64)
    cdf /= max(cdf[-1], 1.0)
    return cdf[np.clip(np.searchsorted(edges, ch, side="right") - 1, 0, BINS - 1)].astype(np.float32)


def _var_local(a, s):
    m, m2 = gaussian_filter(a, s), gaussian_filter(a * a, s)
    return np.maximum(m2 - m * m, 0.0) ** 0.5


def _rasgos(a):
    fs = [a] + [gaussian_filter(a, s) for s in (1.0, 2.0, 4.0, 8.0)]
    for s in (1.0, 3.0):
        gy, gx = np.gradient(gaussian_filter(a, s))
        fs.append(np.hypot(gx, gy))
    fs += [gaussian_filter(a, 2.0, order=o) for o in ((2, 0), (1, 1), (0, 2))]
    fs += [a - gaussian_filter(a, 1.0), _var_local(a, 2.0), _var_local(a, 4.0),
           maximum_filter(a, size=5) - minimum_filter(a, size=5)]
    return np.stack([_rango01(c) for c in fs], axis=-1)


def _bosque(X, y, n=120):
    return RandomForestClassifier(n_estimators=n, max_depth=16, min_samples_leaf=30, class_weight="balanced",
                                  n_jobs=-1, random_state=SEMILLA).fit(X, y)


def _proba(b, X):
    if len(b.classes_) < 2:
        return np.full(X.shape[0], 1.0 if bool(b.classes_[0]) else 0.0)
    return b.predict_proba(X)[:, int(np.flatnonzero(b.classes_)[0])]


def _ambig(p):
    return float(np.mean(4.0 * p * (1.0 - p)))


class Metodo:
    def fit(self, ent):
        rng = np.random.default_rng(SEMILLA)
        self.mu = {}    # (roi, view) -> (training X, y)
        self.pred = {}  # roi -> subsampled bse_low features used to measure ambiguity
        for r in ent.regions:
            lab = np.asarray(ent.label(r["roi"])).reshape(-1)
            for v in VISTAS:
                f = _rasgos(normalize(ent.image(r["roi"], v)))
                flat = f.reshape(-1, f.shape[-1])
                idx = rng.choice(lab.size, size=min(PIXELES_POR_REGION, lab.size), replace=False)
                self.mu[(r["roi"], v)] = (flat[idx], lab[idx])
                if v == "bse_low":
                    j = rng.choice(lab.size, size=min(SUBMUESTRA, lab.size), replace=False)
                    self.pred[r["roi"]] = flat[j]
        todos = [r["roi"] for r in ent.regions]
        self.bosque = {v: _bosque(np.concatenate([self.mu[(q, v)][0] for q in todos]),
                                  np.concatenate([self.mu[(q, v)][1] for q in todos])) for v in VISTAS}
        # tau: ambiguity predicted out of sample (training only)
        amb = []
        esp = ent.especimenes()
        grupos = ([(s, [r["roi"] for r in ent.regions if r["specimen"] == s]) for s in esp] if len(esp) >= 2
                  else [(q, [q]) for q in todos])  # a single specimen: leave one region out
        for _g, fuera in grupos:
            dentro = [q for q in todos if q not in fuera]
            if not dentro:
                continue
            b = _bosque(np.concatenate([self.mu[(q, "bse_low")][0] for q in dentro]),
                        np.concatenate([self.mu[(q, "bse_low")][1] for q in dentro]), n=60)
            amb += [_ambig(_proba(b, self.pred[q])) for q in fuera]
        self.tau = float(np.median(amb)) if amb else 1.0
        self.amb_cv = amb

    def _frac_amb(self, imagen, vista):
        f = _rasgos(normalize(imagen))
        flat = f.reshape(-1, f.shape[-1])
        if flat.shape[0] > SUBMUESTRA:
            flat = flat[np.random.default_rng(SEMILLA + 1).choice(flat.shape[0], size=SUBMUESTRA, replace=False)]
        p = _proba(self.bosque[vista], flat)
        return float(np.mean(p > 0.5)), _ambig(p)

    def decidir(self, replay):
        f_lo, a_lo = self._frac_amb(replay.request("bse_low").image, "bse_low")
        if a_lo <= self.tau:
            return {"fraction": f_lo, "accept": True, "risk": a_lo}
        f_hi, a_hi = self._frac_amb(replay.request("bse_high").image, "bse_high")
        return {"fraction": f_hi, "accept": True, "risk": a_hi}
