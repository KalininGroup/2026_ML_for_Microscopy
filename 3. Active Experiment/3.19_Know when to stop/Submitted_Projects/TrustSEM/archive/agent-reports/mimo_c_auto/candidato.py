"""ADAPTACION sin etiquetas: autoentrenamiento con pseudo-etiquetas de pixeles seguros del test.

Base: clasificador de pixeles tipo B (bosque sobre rasgos multiescala normalizados por rango
intra-imagen, rasgos copiados de trabajo-3.19/candidatos/claude_code_r2.py).
Mecanismo: en decidir() se predicen probabilidades del test, se toman pixeles "seguros"
(p >= T_HI positivos, p <= T_LO negativos) como pseudo-etiquetas, y se reentrena un bosque
adaptado que vuelve a decidir los pixeles ambiguos de ESA imagen.
Hipotesis: el error dominante es la transferencia entre especimenes (IoU cruzado 0,59 vs
intra 0,69); anclar el borde a la distribucion de la imagen de test debe recortarlo.
RESULTADO MEDIDO (interno, 5/5 ejecuciones): la hipotesis es falsa — base sin adaptar 13,93 pp;
adaptado: mix 14,30 · mix+mixto 14,54 · solo_pseudo 14,74 (14,75 sin class_weight). ADAPTAR=False
reproduce la base (13,93). Ver NOTAS.md.
Sin fuga: fit() solo lee `entrenamiento`; decidir() solo usa replay.request(VISTA).
"""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from sklearn.ensemble import RandomForestClassifier

from reliable_sem.core import normalize

VISTA = "bse_low"
SEMILLA = 12345
BINS_RANGO = 256
N_ESTIMADORES, MAX_DEPTH, MIN_SAMPLES_LEAF = 120, 16, 30
N_EST_ADAPT, MAX_DEPTH_ADAPT, MIN_LEAF_ADAPT = 100, 16, 30
PIXELES_POR_IMAGEN = 8000
POOL_FUENTE = 40000
EVAL_PIXELES = 200000
T_HI, T_LO = 0.95, 0.05
N_SAFE_CLASE = 12000
MIN_PSEUDO = 500
MODO = "mix"          # "mix": fuente + pseudo | "solo_pseudo": solo pseudo-etiquetas del test
CLASES_ADAPT = "balanced"   # None: pesos empiricos | "balanced"
ESTIMADOR = "duro"    # "duro": mean(p>0.5) | "mixto": seguros duros + ambiguos suaves
ADAPTAR = True        # True: familia ADAPTACION (mix, duro = 14.30 pp) | False: base sin adaptar (13.93 pp)
PESO_PSEUDO = 1       # repeticiones de los pseudo-pixeles en el bosque adaptado


def _rango01(ch):
    h, edges = np.histogram(ch, bins=BINS_RANGO)
    cdf = np.cumsum(h).astype(np.float64)
    cdf /= max(cdf[-1], 1.0)
    idx = np.clip(np.searchsorted(edges, ch, side="right") - 1, 0, BINS_RANGO - 1)
    return cdf[idx].astype(np.float32)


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


def _bosque(X, y, rng_seed):
    return RandomForestClassifier(n_estimators=N_EST_ADAPT, max_depth=MAX_DEPTH_ADAPT,
                                  min_samples_leaf=MIN_LEAF_ADAPT, class_weight=CLASES_ADAPT,
                                  n_jobs=-1, random_state=rng_seed).fit(X, y)


def _proba_pos(bosque, X, pos):
    if pos is None:
        return np.zeros(X.shape[0], dtype=np.float64)
    return bosque.predict_proba(X)[:, pos]


class Metodo:
    def __init__(self):
        self._diag = []

    def fit(self, ent):
        rng = np.random.default_rng(SEMILLA)
        xs, ys = [], []
        for r in ent.regions:
            img = ent.image(r["roi"], VISTA)
            lab = np.asarray(ent.label(r["roi"])).reshape(-1)
            feats = _rasgos(normalize(img)).reshape(img.size, -1)
            idx = rng.choice(lab.size, size=min(PIXELES_POR_IMAGEN, lab.size), replace=False)
            xs.append(feats[idx]); ys.append(lab[idx])
        X, y = np.concatenate(xs), np.concatenate(ys)
        self.media = float(np.mean([ent.label(r["roi"]).mean() for r in ent.regions]))
        self.bosque = RandomForestClassifier(n_estimators=N_ESTIMADORES, max_depth=MAX_DEPTH,
                                             min_samples_leaf=MIN_SAMPLES_LEAF, class_weight="balanced",
                                             n_jobs=-1, random_state=SEMILLA).fit(X, y)
        self.pos = int(np.flatnonzero(self.bosque.classes_)[0]) if len(self.bosque.classes_) > 1 else None
        if X.shape[0] > POOL_FUENTE:
            i2 = rng.choice(X.shape[0], size=POOL_FUENTE, replace=False)
            self.X_fuente, self.y_fuente = X[i2], y[i2]
        else:
            self.X_fuente, self.y_fuente = X, y

    def decidir(self, replay):
        obs = replay.request(VISTA)
        feats = _rasgos(normalize(obs.image)).reshape(obs.image.size, -1)
        rng = np.random.default_rng(SEMILLA + 1)
        idx = rng.choice(feats.shape[0], size=min(EVAL_PIXELES, feats.shape[0]), replace=False)
        Xe = feats[idx]
        p0 = _proba_pos(self.bosque, Xe, self.pos)
        frac_base = float(np.mean(p0 > 0.5))
        self._diag.append(frac_base)
        if len(self._diag) >= 12:
            import sys
            print("DIAG_BASE", " ".join("%.4f" % v for v in self._diag), file=sys.stderr)
            self._diag = []

        i_pos = np.flatnonzero(p0 >= T_HI)
        i_neg = np.flatnonzero(p0 <= T_LO)
        if i_pos.size > N_SAFE_CLASE:
            i_pos = rng.choice(i_pos, size=N_SAFE_CLASE, replace=False)
        if i_neg.size > N_SAFE_CLASE:
            i_neg = rng.choice(i_neg, size=N_SAFE_CLASE, replace=False)
        seguros = np.zeros(p0.size, dtype=bool)
        seguros[i_pos] = True
        seguros[i_neg] = True

        p1 = p0
        if ADAPTAR and i_pos.size + i_neg.size >= MIN_PSEUDO:
            partes_x, partes_y = [], []
            if MODO == "mix":
                partes_x.append(self.X_fuente); partes_y.append(self.y_fuente)
            xp = np.concatenate([Xe[i_pos], Xe[i_neg]]) if (i_pos.size and i_neg.size) else (
                Xe[i_pos] if i_pos.size else Xe[i_neg])
            yp = np.concatenate([np.ones(i_pos.size, dtype=bool), np.zeros(i_neg.size, dtype=bool)]) if (
                i_pos.size and i_neg.size) else (
                np.ones(i_pos.size, dtype=bool) if i_pos.size else np.zeros(i_neg.size, dtype=bool))
            for _ in range(PESO_PSEUDO):
                partes_x.append(xp); partes_y.append(yp)
            Xa = np.concatenate(partes_x)
            ya = np.concatenate(partes_y)
            if ya.sum() > 0 and (~ya).sum() > 0:
                adaptado = _bosque(Xa, ya, SEMILLA + 2)
                pos_a = int(np.flatnonzero(adaptado.classes_)[0]) if len(adaptado.classes_) > 1 else None
                p1 = _proba_pos(adaptado, Xe, pos_a)

        if ESTIMADOR == "mixto":
            frac = float((float(i_pos.size) + float(np.sum(p1[~seguros]))) / p0.size)
        else:
            frac = float(np.mean(p1 > 0.5))
        return {"fraction": float(np.clip(frac, 0.0, 1.0)), "accept": True,
                "risk": float(np.mean(4.0 * p1 * (1.0 - p1)))}
