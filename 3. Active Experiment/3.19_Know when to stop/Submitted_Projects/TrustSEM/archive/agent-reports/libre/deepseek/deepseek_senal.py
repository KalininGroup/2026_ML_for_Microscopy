"""deepseek: base B (claude_code_r2, bse_low) + señal de riesgo configurable. Ver ../PREREGISTRO.md.

La fracción es EXACTAMENTE la base B (se importa claude_code_r2 y se reutiliza su bosque de bse_low);
solo cambia el `risk` devuelto según SIGNAL. Los bosques de diagnóstico (bse_high, se_low) usan
semillas fijas distintas y no tocan el bosque base. Sin fuga: fit() solo `entrenamiento`.

SIGNAL (env):
  S1 |frac(bse_high) - media|   S2 |frac(se_low) - media|   S3 |frac(bse_high)-frac(se_low)|
  S7 |media_gris(bse_low) - media|   S8 frac(bse_high)
"""
import os
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

os.environ.setdefault("EXTRA", "0")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import claude_code_r2 as b

SIGNAL = os.environ.get("SIGNAL", "S1")
SEMILLA = b.SEMILLA


def _media_gris(img):
    return float(gaussian_filter(b.normalize(img), 1.0).mean())


def _frac_con(img, bosque, pos):
    f = b._rasgos(b.normalize(img))
    f = f.reshape(-1, f.shape[-1])
    if f.shape[0] > b.SUBMUESTRA_PREDICCION:
        f = f[np.random.default_rng(SEMILLA + 1).choice(f.shape[0], size=b.SUBMUESTRA_PREDICCION, replace=False)]
    p = bosque.predict_proba(f)[:, pos] if pos is not None else np.zeros(f.shape[0])
    return float(np.mean(p > 0.5))


class Metodo:
    def fit(self, ent):
        # base B exacta (bse_low)
        self.base = b.Metodo()
        self.base.fit(ent)
        self.media = self.base.media
        # bosques de diagnóstico
        self.diag = {}
        for vista, sem in (("bse_high", SEMILLA + 11), ("se_low", SEMILLA + 22)):
            rng = np.random.default_rng(sem)
            xs, ys = [], []
            for r in ent.regions:
                x, y = b._muestrear(ent.image(r["roi"], vista), ent.label(r["roi"]), rng)
                xs.append(x); ys.append(y)
            from sklearn.ensemble import RandomForestClassifier
            X, Y = np.concatenate(xs), np.concatenate(ys)
            rf = RandomForestClassifier(n_estimators=b.N_ESTIMADORES, max_depth=b.MAX_DEPTH,
                                        min_samples_leaf=b.MIN_SAMPLES_LEAF, class_weight="balanced",
                                        n_jobs=-1, random_state=sem).fit(X, Y)
            pos = int(np.flatnonzero(rf.classes_)[0]) if len(rf.classes_) > 1 else None
            self.diag[vista] = (rf, pos)

    def _frac_diag(self, replay, vista):
        obs = replay.request(vista)
        return _frac_con(obs.image, *self.diag[vista])

    def decidir(self, replay):
        frac = self.base.decidir(replay)["fraction"]
        if SIGNAL == "S1":
            risk = abs(self._frac_diag(replay, "bse_high") - self.media)
        elif SIGNAL == "S2":
            risk = abs(self._frac_diag(replay, "se_low") - self.media)
        elif SIGNAL == "S3":
            fh = self._frac_diag(replay, "bse_high")
            fs = self._frac_diag(replay, "se_low")
            risk = abs(fh - fs)
        elif SIGNAL == "S7":
            obs = replay.request("bse_low")
            risk = abs(_media_gris(obs.image) - self.media)
        elif SIGNAL == "S8":
            risk = self._frac_diag(replay, "bse_high")
        else:
            raise ValueError(SIGNAL)
        return {"fraction": frac, "accept": True, "risk": float(risk)}
