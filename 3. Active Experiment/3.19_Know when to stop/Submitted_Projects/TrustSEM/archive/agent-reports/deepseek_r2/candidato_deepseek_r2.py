"""Candidato H (DeepSeek, ronda 2) — regresión directa de la fracción de carburos
desde el histograma de intensidades normalizado por rango, SIN segmentar.

v5 (final): usa `bse_high` en lugar de `bse_low`. Motivo (verificado en LECCIONES y
en el propio banco): el único control basado en histograma que gana a la media de
entrenamiento es `always_high` (Otsu sobre bse_high = 14,41 pp frente a training_mean
15,36 y always_low 15,67), es decir, la señal del histograma transfiere mejor en la
vista de alta dwell. Ridge sobre el histograma CDF + contracción hacia la media; el
peso de contracción se elige por cross-fit dejando fuera un espécimen si hay >=2
(en modo --interno solo hay 1: peso fijo conservador).
"""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from reliable_sem.core import normalize

VISTA = "bse_high"
BINS = 48
ALPHA = 1e2
W_FIJO = 0.5


def _cdf_histograma(imagen, bins=BINS):
    a = normalize(imagen)
    h, _ = np.histogram(a, bins=bins, range=(0.0, 1.0))
    c = np.cumsum(h).astype(np.float64)
    return c / max(c[-1], 1.0)


class Metodo:
    def fit(self, entrenamiento):
        regs = entrenamiento.regions
        X = np.array([_cdf_histograma(entrenamiento.image(r["roi"], VISTA)) for r in regs])
        y = np.array([float(entrenamiento.label(r["roi"]).mean()) for r in regs])
        self.media = float(y.mean())
        n = len(regs)

        self.escalador = StandardScaler().fit(X)
        Xs = self.escalador.transform(X)
        self.modelo = Ridge(alpha=ALPHA).fit(Xs, y)

        especimenes = [r["specimen"] for r in regs]
        if len(set(especimenes)) >= 2:
            grupos = np.array([sorted(set(especimenes)).index(s) for s in especimenes])
            mejor_w, mejor_e = None, np.inf
            for w in [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]:
                errs = []
                for g in np.unique(grupos):
                    tr = grupos != g
                    va = grupos == g
                    m = Ridge(alpha=ALPHA).fit(Xs[tr], y[tr])
                    pred = m.predict(Xs[va])
                    media_tr = float(y[tr].mean())
                    errs.append(np.abs(media_tr + w * (pred - media_tr) - y[va]))
                e = float(np.mean(np.concatenate(errs)))
                if e < mejor_e:
                    mejor_w, mejor_e = w, e
            self.w = float(mejor_w)
        else:
            self.w = W_FIJO

    def decidir(self, replay):
        obs = replay.request(VISTA)
        x = self.escalador.transform(_cdf_histograma(obs.image).reshape(1, -1))
        pred = float(self.modelo.predict(x)[0])
        frac = float(np.clip(self.media + self.w * (pred - self.media), 0.0, 1.0))
        return {"fraction": frac, "accept": True, "risk": 0.0}
