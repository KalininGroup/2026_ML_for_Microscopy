# -*- coding: utf-8 -*-
"""v1, paso 1: reconoce la condicion de cada pelicula de test (sin condition_id).

  python3 clasificar.py [--v0 ../salidas/v0] [--v0n6 ../salidas/v0_N6] [--n18 ../salidas/v1_N18]

Salen dos decisiones por pelicula de test:
  * kdig0: si viene de C04 o C12 (las condiciones sin digestion)  -> kdig = 0
  * N:     6 o 18 (C01 y C03 tienen N = 18)

1. Rasgos por pelicula: 14 medidos directamente en las trayectorias y 7 del HMM con N = 6.
2. Bosque aleatorio (random forest) entrenado con las 75 peliculas de data/ y su condition_id.
3. Probabilidades de test reescaladas para que cada condicion sume 5 peliculas
   (test calca a data/: mismas cuentas de dt = 0,2 y 5 s).
4. N = 18: combina la probabilidad del clasificador con la ganancia de verosimilitud
   del HMM con N = 18 frente a N = 6; se eligen las 10 mas probables.
Validacion honesta: dejando una pelicula fuera en data/, y los 6 ejemplos (no vistos).
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict

AQUI = Path(__file__).resolve().parent
DATOS = Path(os.environ.get("P1_DATOS", str(AQUI / "datos")))
CONJUNTOS = ["data", "test", "examples_bonds", "examples_kinetics"]
KDIG0 = ("C04", "C12")
N18 = ("C01", "C03")
SEMILLAS = 5
N18_EN_TEST = 10          # 2 condiciones x 5 peliculas

BASE = ["log_aterr", "log_ntr", "log_dur_med", "frac_vivas", "log_vini", "ratio_tar",
        "q10", "q50", "q90", "cov1", "log_nvis_fin", "aterr_ratio", "lf"]
HMM = ["h_kon", "h_suma", "h_D", "h_off", "h_pi1", "h_k6", "h_kmed"]


def rasgos_sin_modelo(args):
    """Rasgos de una pelicula calculados solo con track_id, frame, x, y."""
    conj, m, dt, nf, lf = args
    d = pd.read_parquet(DATOS / conj / "tracks" / f"{m}.parquet",
                        columns=["track_id", "frame", "x_um", "y_um"]).sort_values(["track_id", "frame"])
    tid = d.track_id.to_numpy(); fr = d.frame.to_numpy()
    x = d.x_um.to_numpy(float); y = d.y_um.to_numpy(float)
    mismo = tid[1:] == tid[:-1]
    ok = mismo & (np.diff(fr) == 1)                      # pasos de 1 fotograma
    dx = np.diff(x)[ok]; dy = np.diff(y)[ok]; r2 = dx ** 2 + dy ** 2
    idx = np.flatnonzero(ok); a = idx[np.isin(idx + 1, idx)]
    cov = np.mean(np.diff(x)[a] * np.diff(x)[a + 1] + np.diff(y)[a] * np.diff(y)[a + 1]) / 2
    T = nf * dt
    prim = np.r_[True, ~mismo]; ult = np.r_[~mismo, True]
    dur = (fr[ult] - fr[prim]) * dt                      # duracion de cada traza
    tl = fr[prim] * dt                                   # tiempo de aterrizaje
    corte = np.flatnonzero(prim)
    pos = np.arange(len(d)) - np.repeat(corte, np.diff(np.r_[corte, len(d)]))
    p_ok = pos[:-1][ok]
    v_ini = np.mean(r2[p_ok <= 3]) / 2                   # primeros pasos (k ~ 1)
    tarde = p_ok >= int(120 / dt)
    v_tar = np.mean(r2[tarde]) / 2 if tarde.any() else np.nan
    n_vis = pd.Series(1, index=fr).groupby(level=0).sum()
    return dict(
        movie_id=m, dt=dt, lf=lf,
        log_aterr=np.log(len(tl) / T / lf), log_ntr=np.log(len(tl) / lf),
        log_dur_med=np.log(np.median(dur) + dt), frac_vivas=np.mean(fr[ult] >= nf - 10),
        log_vini=np.log(v_ini / dt), ratio_tar=v_tar / v_ini,
        q10=np.log(np.quantile(r2, 0.1) / dt), q50=np.log(np.quantile(r2, 0.5) / dt),
        q90=np.log(np.quantile(r2, 0.9) / dt), cov1=cov,
        log_nvis_fin=np.log(n_vis.iloc[-int(300 / dt):].mean() / lf + 1),
        aterr_ratio=((tl >= 2400).sum() + 1) / (((tl >= 600) & (tl < 1800)).sum() + 1))


def ajuste_N6(a, conj, m):
    """Carpeta del ajuste con N = 6 de la pelicula (las N = 18 de data se reajustaron con N = 6)."""
    alt = a.v0n6 / conj / "params" / f"{m}.json"
    return (a.v0n6 if alt.exists() else a.v0) / conj


def rasgos_hmm(a, conj, m):
    base = ajuste_N6(a, conj, m)
    r = json.loads((base / "params" / f"{m}.json").read_text())
    assert r["N"] == 6, (conj, m)
    b = pd.read_parquet(base / "bonds" / f"{m}.parquet", columns=["mediana"]).mediana
    return dict(movie_id=m, h_kon=np.log(r["kon_c"]), h_suma=np.log(r["koff_kdig"]),
                h_D=np.log(r["D_anchor"]), h_off=np.log(r["off"] + 1e-4), h_pi1=r["pi"][0],
                h_k6=(b == 6).mean(), h_kmed=b.mean(), ll6=r["loglik"], filas=r["filas"])


def X_(d):
    X = d[BASE + HMM].copy()
    X["ldt"] = np.log(d.dt)
    return X


def sinkhorn(M, por_clase=5, vueltas=500):
    """Reescala las probabilidades: cada fila suma 1 y cada condicion suma por_clase."""
    M = M + 1e-4
    for _ in range(vueltas):
        M = M / M.sum(axis=1, keepdims=True)
        M = M * (por_clase / M.sum(axis=0, keepdims=True))
    return M / M.sum(axis=1, keepdims=True)


def logit(p):
    return np.log((p + 0.02) / (1.02 - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v0", default=str(AQUI.parent / "salidas" / "v0"))
    ap.add_argument("--v0n6", default=str(AQUI.parent / "salidas" / "v0_N6"))
    ap.add_argument("--n18", default=str(AQUI.parent / "salidas" / "v1_N18"))
    ap.add_argument("--salida", default=str(AQUI.parent / "salidas" / "v1"))
    ap.add_argument("--procs", type=int, default=14)
    a = ap.parse_args()
    a.v0, a.v0n6, a.n18, sal = Path(a.v0), Path(a.v0n6), Path(a.n18), Path(a.salida)
    sal.mkdir(parents=True, exist_ok=True)

    # ---- 1. rasgos
    cache = sal / "rasgos.csv"
    if cache.exists():
        f = pd.read_csv(cache)
    else:
        tareas = []
        for conj in CONJUNTOS:
            mv = pd.read_csv(DATOS / conj / "movies.csv")
            tareas += [(conj, r.movie_id, r.dt_s, r.n_frames, r.label_fraction) for r in mv.itertuples()]
        with ProcessPoolExecutor(a.procs) as ex:
            f = pd.DataFrame(list(ex.map(rasgos_sin_modelo, tareas)))
        f.insert(0, "conj", [t[0] for t in tareas])
        f = f.merge(pd.DataFrame([rasgos_hmm(a, c, m) for c, m in zip(f.conj, f.movie_id)]), on="movie_id")
        f.to_csv(cache, index=False)
    cond = pd.concat([pd.read_csv(DATOS / c / "movies.csv")[["movie_id", "condition_id"]]
                      for c in CONJUNTOS if c != "test"])
    f = f.merge(cond, on="movie_id", how="left")
    # ganancia de verosimilitud con N = 18 (por 1000 filas)
    f["dLL"] = [(json.loads((a.n18 / c / "params" / f"{m}.json").read_text())["loglik"] - l6) / n * 1000
                if (a.n18 / c / "params" / f"{m}.json").exists() else np.nan
                for c, m, l6, n in zip(f.conj, f.movie_id, f.ll6, f.filas)]

    d = f[f.conj == "data"].reset_index(drop=True)
    t = f[f.conj == "test"].reset_index(drop=True)
    ej = f[f.conj.str.startswith("examples")].reset_index(drop=True)
    val = {}

    # ---- 2. validacion dejando una fuera en data/
    rf = RandomForestClassifier(n_estimators=1000, random_state=0)
    pr = pd.DataFrame(cross_val_predict(rf, X_(d), d.condition_id, cv=LeaveOneOut(), method="predict_proba"),
                      columns=sorted(d.condition_id.unique()))
    d["cond_loo"] = pr.idxmax(axis=1).values
    d["P_N18_loo"] = pr[list(N18)].sum(axis=1).values
    d["P_kdig0_loo"] = pr[list(KDIG0)].sum(axis=1).values
    y18 = d.condition_id.isin(N18).astype(int)
    yk0 = d.condition_id.isin(KDIG0)
    val["data_condicion_exacta"] = float((d.cond_loo == d.condition_id).mean())
    val["data_kdig0_acierto"] = float(((d.P_kdig0_loo > 0.5) == yk0).mean())
    val["data_kdig0_fallos"] = list(d.movie_id[(d.P_kdig0_loo > 0.5) != yk0] + "/" + d.condition_id[(d.P_kdig0_loo > 0.5) != yk0])
    val["matriz_confusion"] = pd.crosstab(d.condition_id, d.cond_loo).to_dict()

    # N: regresion logistica sobre (ganancia de verosimilitud, logit de la prob. del clasificador)
    Z = np.c_[d.dLL, logit(d.P_N18_loo)]
    for nombre, cols in (("solo_verosimilitud", [0]), ("solo_clasificador", [1]), ("ambos", [0, 1])):
        p = cross_val_predict(LogisticRegression(C=10), Z[:, cols], y18, cv=LeaveOneOut(),
                              method="predict_proba")[:, 1]
        top = np.zeros(len(d), int); top[np.argsort(-p)[:10]] = 1
        val[f"data_N18_{nombre}"] = dict(acierto_top10=float((top == y18).mean()),
                                         fallos=list(d.movie_id[top != y18] + "/" + d.condition_id[top != y18]))
    val["dLL_data"] = d.groupby(y18.map({0: "N6", 1: "N18"})).dLL.describe().round(3).to_dict("index")
    logr = LogisticRegression(C=10).fit(Z, y18)

    # ---- 3. modelo final: 5 semillas, test con 5 peliculas por condicion
    Pk, Pn, Pe = [], [], []
    for s in range(SEMILLAS):
        rf = RandomForestClassifier(n_estimators=2000, random_state=s).fit(X_(d), d.condition_id)
        M = pd.DataFrame(sinkhorn(rf.predict_proba(X_(t))), columns=rf.classes_)
        Pk.append(M[list(KDIG0)].sum(axis=1)); Pn.append(M[list(N18)].sum(axis=1))
        Pe.append(pd.DataFrame(rf.predict_proba(X_(ej)), columns=rf.classes_))
    t["P_kdig0"] = np.mean(Pk, axis=0)
    t["P_N18"] = np.mean(Pn, axis=0)
    t["post_N18"] = logr.predict_proba(np.c_[t.dLL, logit(t.P_N18)])[:, 1]
    t["N"] = 6
    t.loc[t.post_N18.nlargest(N18_EN_TEST).index, "N"] = 18
    t["kdig0"] = t.P_kdig0 > 0.5

    pe = sum(Pe) / SEMILLAS
    ej["P_kdig0"] = pe[list(KDIG0)].sum(axis=1).values
    ej["P_N18"] = pe[list(N18)].sum(axis=1).values
    ej["cond_pred"] = pe.idxmax(axis=1).values
    val["ejemplos"] = ej[["movie_id", "condition_id", "cond_pred", "P_kdig0", "P_N18"]].round(3).to_dict("records")

    cols = ["movie_id", "dt", "P_kdig0", "kdig0", "P_N18", "dLL", "post_N18", "N"]
    t[cols].round(4).to_csv(sal / "clasificacion_test.csv", index=False)
    ej[["movie_id", "condition_id", "cond_pred", "P_kdig0", "P_N18"]].round(4).to_csv(
        sal / "clasificacion_ejemplos.csv", index=False)
    (sal / "validacion_clasificador.json").write_text(json.dumps(val, indent=1, default=float))

    print(f"data/ dejando una fuera: condicion exacta {val['data_condicion_exacta']:.3f}, "
          f"kdig0 {val['data_kdig0_acierto']:.3f} (fallos {val['data_kdig0_fallos']})")
    for k in ("solo_verosimilitud", "solo_clasificador", "ambos"):
        print(f"  N=18 [{k}]: top10 {val['data_N18_' + k]['acierto_top10']:.3f}  fallos {val['data_N18_' + k]['fallos']}")
    print("ejemplos:", [(r["movie_id"], r["condition_id"], r["cond_pred"], r["P_kdig0"]) for r in val["ejemplos"]])
    print(f"test: kdig0 = {int(t.kdig0.sum())}, N = 18 = {int((t.N == 18).sum())}")
    print(t.sort_values("post_N18", ascending=False)[cols].head(13).round(3).to_string(index=False))
    print(t.sort_values("P_kdig0", ascending=False)[cols].head(10).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
