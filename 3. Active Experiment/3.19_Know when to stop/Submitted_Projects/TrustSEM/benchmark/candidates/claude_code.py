# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Candidate E (Claude Code): shrinkage towards the training mean + acceptance gate.

Idea (a hypothesis, not a result): the training mean beats standalone thresholds, so the per-image
estimate is blended with that mean, using a weight w chosen by cross-fitting ACROSS training
specimens. The risk is the instability of the estimate: max(|f_Otsu - f_fitted_threshold|,
sensitivity to ±0.04 of the threshold). Sequential policy: request bse_low; if risk <= tau, accept; otherwise
request bse_high and decide again; if risk > tau even then, abstain (accept=False) but still report the fraction.
Everything (w, tau) is set using training specimens only. SE is not used (a worse estimator with a global threshold).
"""
import numpy as np
from reliable_sem.core import ThresholdModel

VISTAS = ("bse_low", "bse_high")


def _estimar(mo, mf, imagen, vista):
    po, pf = mo.predict(imagen, vista), mf.predict(imagen, vista)
    riesgo = max(abs(po.fraction - pf.fraction), po.features[0])
    return po.fraction, riesgo


class Metodo:
    def fit(self, ent):
        regs = ent.regions
        self.media = float(np.mean([ent.label(r["roi"]).mean() for r in regs]))
        self.mo = ThresholdModel("otsu").fit(regs, ent.image, ent.label)
        self.mf = ThresholdModel("fitted").fit(regs, ent.image, ent.label)
        filas = {v: [] for v in VISTAS}  # (f_img, risk, ground truth, mean of the rest)
        if len(ent.especimenes()) >= 2:
            for _s, tr, va in ent.pliegues_internos():
                mo = ThresholdModel("otsu").fit(tr, ent.image, ent.label)
                mf = ThresholdModel("fitted").fit(tr, ent.image, ent.label)
                m_tr = float(np.mean([ent.label(r["roi"]).mean() for r in tr]))
                for r in va:
                    verdad = float(ent.label(r["roi"]).mean())
                    for v in VISTAS:
                        f, k = _estimar(mo, mf, ent.image(r["roi"], v), v)
                        filas[v].append((f, k, verdad, m_tr))
        pesos = np.linspace(0, 1, 11)
        self.w = {}
        for v, rows in filas.items():
            if rows:
                err = [np.mean([abs(w * f + (1 - w) * m - t) for f, _k, t, m in rows]) for w in pesos]
                self.w[v] = float(pesos[int(np.argmin(err))])
            else:
                self.w[v] = 0.5  # no cross-fit possible (a single training specimen)
        riesgos = [k for _f, k, _t, _m in filas["bse_low"]]
        self.tau = float(np.median(riesgos)) if riesgos else 0.05

    def _frac(self, f, vista):
        return float(np.clip(self.w[vista] * f + (1 - self.w[vista]) * self.media, 0, 1))

    def decidir(self, replay):
        obs = replay.request("bse_low")
        f, r = _estimar(self.mo, self.mf, obs.image, "bse_low")
        if r <= self.tau:
            return {"fraction": self._frac(f, "bse_low"), "accept": True, "risk": r}
        obs = replay.request("bse_high")
        f2, r2 = _estimar(self.mo, self.mf, obs.image, "bse_high")
        return {"fraction": self._frac(f2, "bse_high"), "accept": r2 <= self.tau, "risk": r2}
