# -*- coding: utf-8 -*-
"""v4: entrena el NPE del reparto koff / kdig con las simulaciones y lo valida en simulaciones apartadas.

  python3 -I v4_hmm/entrenar.py [--sims salidas/npe/sims] [--modelo v4_hmm/modelo] [--val 0.12]

Dos piezas (la posterior de f = kdig / (koff + kdig) tiene una masa puntual en f = 0):
  1. clasificador  P(kdig = 0 | x)            (gradient boosting calibrado, scikit-learn)
  2. NPE (sbi)     p(theta | x, kdig > 0),    theta = (log kon, log suma, logit f, log D_anchor)
x = resumen.vector(...) (parametros v2 + estadisticos por ventana de tiempo).
Guarda en --modelo: npe.pkl (posterior de sbi), clasificador.pkl, norma.json y validacion.json.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
BASE = AQUI.parents[1]
sys.path.insert(0, str(AQUI))
import resumen as R  # noqa: E402

EPS = 1e-4
REJ_F = np.linspace(0, 1, 201)
QUITAR = ()                         # nombres de componentes de x a excluir (ver comprobar.py)


def cargar_sims(carpeta):
    X, T, meta = [], [], []
    for fj in sorted(Path(carpeta).glob("*.json")):
        r = json.loads(fj.read_text())
        if r.get("vacia"):
            continue
        x = R.vector(r, r["label_fraction"], r["rel_lps"])
        if not np.isfinite(x).all():
            continue
        p = r["p"]
        X.append(x); T.append([np.log(p["kon"]), np.log(p["koff"] + p["kdig"]), p["frac"], np.log(p["D_anchor"])])
        meta.append(dict(semilla=r["semilla"], cond=r["condition_id"], c_final=r["info"]["c_final"],
                         L_ref=p["L_ref"], N=r["N"], dt=r["dt_original"]))
    return np.array(X), np.array(T), meta


def cargar_npz(ruta):
    """Lee las simulaciones ya resumidas (sims_v4_30000.npz) con el mismo formato que `cargar_sims`."""
    z = np.load(ruta, allow_pickle=False)
    assert list(z["nombres"]) == list(R.NOMBRES), "el orden de componentes del .npz no coincide con resumen.NOMBRES"
    meta = [dict(semilla=int(a), cond=str(b), c_final=float(c), L_ref=np.nan, N=int(d), dt=float(e))
            for a, b, c, d, e in zip(z["semilla"], z["cond"], z["c_final"], z["N"], z["dt"])]
    return z["X"].astype(np.float64), z["T"].astype(np.float64), meta


def columnas():
    return [i for i, n in enumerate(R.NOMBRES) if n not in QUITAR]


def logit(f):
    f = np.clip(f, 1e-3, 1 - 1e-3)
    return np.log(f / (1 - f))


def decidir(p0, f_muestras, suma):
    """f* que minimiza la perdida esperada de la metrica oficial (|log10| con EPS) en koff y kdig a la vez."""
    f = np.r_[f_muestras]
    pk = np.abs(np.log10((REJ_F[:, None] * suma + EPS) / (f[None, :] * suma + EPS)))
    po = np.abs(np.log10(((1 - REJ_F[:, None]) * suma + EPS) / ((1 - f[None, :]) * suma + EPS)))
    con = (pk + po).mean(1)                                   # perdida si kdig > 0
    sin = (np.abs(np.log10((REJ_F * suma + EPS) / EPS)) + np.abs(np.log10(((1 - REJ_F) * suma + EPS) / (suma + EPS))))
    return float(REJ_F[np.argmin(p0 * sin + (1 - p0) * con)])


def perdida(f_est, f_ver, suma):
    return (abs(np.log10(((1 - f_est) * suma + EPS) / ((1 - f_ver) * suma + EPS))),
            abs(np.log10((f_est * suma + EPS) / (f_ver * suma + EPS))))


class Modelo:
    """Clasificador de kdig = 0 + posterior NPE. `predecir(x, suma)` devuelve el reparto por pelicula."""

    def __init__(self, carpeta):
        carpeta = Path(carpeta)
        self.clf = pickle.loads((carpeta / "clasificador.pkl").read_bytes())
        self.npe = pickle.loads((carpeta / "npe.pkl").read_bytes())
        n = json.loads((carpeta / "norma.json").read_text())
        self.cols, self.mu, self.sd = n["cols"], np.array(n["mu"]), np.array(n["sd"])

    def muestras(self, x, n=400):
        import torch
        xs = ((x[self.cols] - self.mu) / self.sd).astype(np.float32)
        p0 = float(self.clf.predict_proba(xs[None])[0, 1])
        th = self.npe.sample((n,), x=torch.tensor(xs), show_progress_bars=False).numpy()
        return p0, th                                          # th: log kon, log suma, logit f, log D

    def predecir(self, x, suma, n=400):
        p0, th = self.muestras(x, n)
        f = 1 / (1 + np.exp(-th[:, 2]))
        fd = decidir(p0, f, suma)
        return dict(P_kdig0=p0, f_mediana=float(np.median(f)), f_q05=float(np.quantile(f, 0.05)),
                    f_q95=float(np.quantile(f, 0.95)), f_decision=fd,
                    kon_npe=float(np.exp(np.median(th[:, 0]))), suma_npe=float(np.exp(np.median(th[:, 1]))),
                    D_npe=float(np.exp(np.median(th[:, 3]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=Path, default=BASE / "salidas" / "npe" / "sims")
    ap.add_argument("--npz", type=Path, default=None, help="simulaciones ya resumidas (en vez de --sims)")
    ap.add_argument("--modelo", type=Path, default=AQUI / "modelo")
    ap.add_argument("--val", type=float, default=0.12)
    ap.add_argument("--semilla", type=int, default=0)
    a = ap.parse_args()
    import torch
    from sbi.inference import NPE
    from sbi.neural_nets import posterior_nn
    from sbi.utils import BoxUniform
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import HistGradientBoostingClassifier

    torch.manual_seed(a.semilla)
    X, T, meta = cargar_npz(a.npz) if a.npz else cargar_sims(a.sims)
    cols = columnas()
    X = X[:, cols]
    n = len(X)
    g = np.random.default_rng(a.semilla)
    perm = g.permutation(n)
    nv = int(a.val * n)
    iv, it = perm[:nv], perm[nv:]
    mu, sd = X[it].mean(0), X[it].std(0) + 1e-9
    Xs = ((X - mu) / sd).astype(np.float32)
    cero = T[:, 2] == 0
    print(f"{n} simulaciones ({cero.mean():.2f} con kdig = 0), {len(it)} de entrenamiento, {nv} de validacion, "
          f"{X.shape[1]} componentes")

    clf = CalibratedClassifierCV(HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=4,
                                                                l2_regularization=1.0), cv=5, method="isotonic")
    clf.fit(Xs[it], cero[it])

    pos = it[~cero[it]]
    th = np.c_[T[pos, 0], T[pos, 1], logit(T[pos, 2]), T[pos, 3]].astype(np.float32)
    lo, hi = th.min(0) - 1.0, th.max(0) + 1.0
    prior = BoxUniform(torch.tensor(lo), torch.tensor(hi))
    inf = NPE(prior=prior, density_estimator=posterior_nn(model="nsf", hidden_features=64, num_transforms=4))
    inf.append_simulations(torch.tensor(th), torch.tensor(Xs[pos]))
    inf.train(training_batch_size=100, stop_after_epochs=30, show_train_summary=False)
    npe = inf.build_posterior()

    a.modelo.mkdir(parents=True, exist_ok=True)
    (a.modelo / "clasificador.pkl").write_bytes(pickle.dumps(clf))
    (a.modelo / "npe.pkl").write_bytes(pickle.dumps(npe))
    (a.modelo / "norma.json").write_text(json.dumps(dict(cols=cols, nombres=[R.NOMBRES[i] for i in cols],
                                                         mu=mu.tolist(), sd=sd.tolist())))

    # ---------------- validacion en simulaciones apartadas
    M = Modelo(a.modelo)
    Xv = np.zeros((nv, len(R.NOMBRES))); Xv[:, cols] = X[iv]
    filas = []
    f_fijo = 0.64                                              # regla de la v1 (sin saber la condicion)
    for j, i in enumerate(iv):
        suma, fv = float(np.exp(T[i, 1])), float(T[i, 2])
        r = M.predecir(Xv[j], suma)
        eo, ek = perdida(r["f_decision"], fv, suma)
        bo, bk = perdida(f_fijo, fv, suma)
        zo, zk = perdida(0.0 if fv == 0 else f_fijo, fv, suma)      # v1 con el cero adivinado siempre bien
        m = meta[i]
        filas.append(dict(f=fv, **r, koff=eo, kdig=ek, koff_fijo=bo, kdig_fijo=bk, koff_v1ideal=zo,
                          kdig_v1ideal=zk, cubre=bool(fv == 0 or r["f_q05"] <= fv <= r["f_q95"]),
                          agot=1 - m["c_final"], cond=m["cond"], lkon=abs(np.log10(r["kon_npe"]) - T[i, 0] / np.log(10)),
                          lsuma=abs(np.log10(r["suma_npe"]) - T[i, 1] / np.log(10)),
                          lD=abs(np.log10(r["D_npe"]) - T[i, 3] / np.log(10))))
    import pandas as pd
    V = pd.DataFrame(filas)
    V["cero"] = V.f == 0
    V["grupo"] = np.where(V.cero, "kdig = 0", np.where(V.agot > 0.2, "agotamiento > 20 %",
                                                    np.where(V.agot > 0.08, "8 a 20 %", "< 8 %")))
    res = dict(n=n, n_val=nv,
               acierto_cero=float(((V.P_kdig0 > 0.5) == V.cero).mean()),
               cobertura_90=float(V[~V.cero].cubre.mean()),
               error=V[["koff", "kdig", "koff_fijo", "kdig_fijo", "koff_v1ideal", "kdig_v1ideal", "lkon", "lsuma",
                        "lD"]].mean().round(4).to_dict())
    print("\nVALIDACION EN SIMULACIONES APARTADAS (error medio |log10|, metrica oficial)")
    print(f"  acierto de kdig = 0: {res['acierto_cero']:.3f}   cobertura del intervalo 90 % de f: {res['cobertura_90']:.3f}")
    print(f"  NPE              koff {res['error']['koff']:.3f}  kdig {res['error']['kdig']:.3f}")
    print(f"  f = 0,64 fijo    koff {res['error']['koff_fijo']:.3f}  kdig {res['error']['kdig_fijo']:.3f}")
    print(f"  v1 ideal (cero siempre acertado + 0,64)  koff {res['error']['koff_v1ideal']:.3f}  kdig {res['error']['kdig_v1ideal']:.3f}")
    print(f"  de paso: kon {res['error']['lkon']:.3f}  suma {res['error']['lsuma']:.3f}  D {res['error']['lD']:.3f}")
    t = V.groupby("grupo").agg(n=("f", "size"), koff=("koff", "mean"), kdig=("kdig", "mean"),
                               koff_fijo=("koff_fijo", "mean"), kdig_fijo=("kdig_fijo", "mean"),
                               koff_v1ideal=("koff_v1ideal", "mean"), kdig_v1ideal=("kdig_v1ideal", "mean"),
                               P_kdig0=("P_kdig0", "mean"), ancho_f=("f_q95", "mean")).round(3)
    print("\npor grupo de agotamiento verdadero (1 - c final):\n" + t.to_string())
    tc = V.groupby("cond").agg(n=("f", "size"), koff=("koff", "mean"), kdig=("kdig", "mean"),
                               kdig_fijo=("kdig_fijo", "mean"), agot=("agot", "mean")).round(3)
    print("\npor condicion de la plantilla:\n" + tc.to_string())
    res["por_grupo"] = t.reset_index().to_dict("records"); res["por_condicion"] = tc.reset_index().to_dict("records")
    (a.modelo / "validacion.json").write_text(json.dumps(res, indent=1, default=float))
    V.to_csv(a.modelo / "validacion_filas.csv", index=False)


if __name__ == "__main__":
    main()
