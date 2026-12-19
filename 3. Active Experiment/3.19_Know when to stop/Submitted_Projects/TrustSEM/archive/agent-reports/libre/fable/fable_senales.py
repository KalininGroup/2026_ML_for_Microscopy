"""Cinco señales nuevas de "cuándo parar" sobre B (claude_code_r2), preregistradas en ../../PREREGISTRO.md.

La medida es la de B sin tocar (bse_low, semilla de B, EXTRA=0). Solo cambia `risk` (y `accept`, con umbral T fijado
dejando una región de entrenamiento fuera). Lo nuevo: en `decidir` se usan las regiones de ENTRENAMIENTO con su máscara
como patrón. Cada candidato fable_s*.py elige una señal con `crear(nombre)`. Sin fuga: `decidir` solo ve el replay.
"""
import os
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

os.environ["EXTRA"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import claude_code_r2 as b  # noqa: E402

N_MUESTRA, N_CHICA, N_TESTIGO = 100000, 20000, 50000
ARBOLES, PROF, HOJA = 60, 12, 30


def crudos(a):
    """Los mismos 14 rasgos de B, ANTES de ordenarlos por rango (lista de canales 2D)."""
    fs = [a] + [gaussian_filter(a, s) for s in (1.0, 2.0, 4.0, 8.0)]
    for s in (1.0, 3.0):
        gy, gx = np.gradient(gaussian_filter(a, s))
        fs.append(np.hypot(gx, gy))
    fs += [gaussian_filter(a, 2.0, order=o) for o in ((2, 0), (1, 1), (0, 2))]
    fs += [a - gaussian_filter(a, 1.0), b._var_local(a, 2.0), b._var_local(a, 4.0),
           maximum_filter(a, size=5) - minimum_filter(a, size=5)]
    return fs


class Foto:
    """Lo que las señales necesitan de una imagen, en los mismos 100 000 píxeles que usa B al decidir."""

    def __init__(self, img, mascara=None):
        a = b.normalize(img)
        canales = crudos(a)
        n = a.size
        idx = np.random.default_rng(b.SEMILLA + 1).choice(n, size=min(N_MUESTRA, n), replace=False)
        self.crudo = np.stack([c.reshape(-1)[idx] for c in canales], axis=-1).astype(np.float32)
        self.rango = np.stack([b._rango01(c).reshape(-1)[idx] for c in canales], axis=-1)
        s = gaussian_filter(a, 1.5)
        self.rugosidad = b._var_local(s, 4.0).reshape(-1)[idx]
        g = canales[6]                                    # módulo del gradiente de gauss 3
        self.interior = (g < np.median(g)).reshape(-1)[idx]
        self.real = None if mascara is None else float(np.asarray(mascara).mean())


def _carburo(metodo, foto):
    if metodo.pos is None:
        return np.zeros(len(foto.rango), bool)
    return metodo.bosque.predict_proba(foto.rango)[:, metodo.pos] > 0.5


def testigo(metodo, foto, patrones):
    errores = []
    for p in patrones:
        juntos = [b._rango01(np.concatenate([p.crudo[:, k], foto.crudo[:, k]]))[:N_TESTIGO]
                  for k in range(p.crudo.shape[1])]
        x = np.stack(juntos, axis=-1)
        medida = float(np.mean(metodo.bosque.predict_proba(x)[:, metodo.pos] > 0.5)) if metodo.pos is not None else 0.0
        errores.append(abs(medida - p.real))
    return 100 * float(np.mean(errores))


def inversa(metodo, foto, patrones):
    y = _carburo(metodo, foto)[:N_CHICA]
    if y.all() or not y.any():
        medir = lambda p: float(y[0])  # noqa: E731
    else:
        r = RandomForestClassifier(n_estimators=ARBOLES, max_depth=PROF, min_samples_leaf=HOJA, n_jobs=-1,
                                   random_state=b.SEMILLA).fit(foto.crudo[:N_CHICA], y)
        medir = lambda p: float(r.predict(p.crudo[:N_TESTIGO]).mean())  # noqa: E731
    return 100 * float(np.mean([abs(medir(p) - p.real) for p in patrones]))


def lisura(metodo, foto, patrones):
    y = _carburo(metodo, foto)[foto.interior]
    rug = foto.rugosidad[foto.interior]
    if y.all() or not y.any():
        return 1.0
    return 1.0 - float(roc_auc_score(~y, rug))            # = P(rugosidad carburo > rugosidad matriz)


def tiron(metodo, foto, patrones):
    return 100 * abs(float(_carburo(metodo, foto).mean()) - float(np.mean([p.real for p in patrones])))


def novedad(metodo, foto, patrones):
    cada = N_CHICA // len(patrones)
    x = np.concatenate([foto.rango[:N_CHICA]] + [p.rango[:cada] for p in patrones])
    d = np.r_[np.ones(N_CHICA, bool), np.zeros(cada * len(patrones), bool)]
    r = RandomForestClassifier(n_estimators=ARBOLES, max_depth=PROF, min_samples_leaf=HOJA, n_jobs=-1, oob_score=True,
                               random_state=b.SEMILLA).fit(x, d)
    return float(roc_auc_score(d, np.nan_to_num(r.oob_decision_function_[:, 1], nan=0.5)))


SENALES = {"testigo": testigo, "inversa": inversa, "lisura": lisura, "tiron": tiron, "novedad": novedad}


class _Parte:
    """Subconjunto de regiones de entrenamiento con la interfaz que necesita B.fit."""

    def __init__(self, ent, regiones):
        self.regions, self.image, self.label, self.extra = regiones, ent.image, ent.label, None


def crear(nombre):
    senal = SENALES[nombre]

    class Metodo:
        def fit(self, ent):
            self.b = b.Metodo()
            self.b.fit(ent)
            fotos = {r["roi"]: Foto(ent.image(r["roi"], b.VISTA), ent.label(r["roi"])) for r in ent.regions}
            self.patrones = [fotos[r["roi"]] for r in ent.regions]
            fuera = []                                    # umbral: la misma señal dejando una región fuera
            for r in ent.regions:
                resto = [x for x in ent.regions if x["roi"] != r["roi"]]
                parcial = b.Metodo()
                parcial.fit(_Parte(ent, resto))
                fuera.append(senal(parcial, fotos[r["roi"]], [fotos[x["roi"]] for x in resto]))
            self.fuera, self.T = fuera, max(fuera)

        def decidir(self, replay):
            out = self.b.decidir(replay)
            foto = Foto(replay.request(b.VISTA).image)
            riesgo = senal(self.b, foto, self.patrones)
            return {"fraction": out["fraction"], "accept": bool(riesgo <= self.T), "risk": riesgo}

    return Metodo
