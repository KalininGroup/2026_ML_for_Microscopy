# -*- coding: utf-8 -*-
"""v6: probability of each condition for the test movies (and the examples).

  python3 -I v6_hmm/clasificar_v6.py [--salida v6_hmm/resultados]

Same random forest and same 21 features as v1 (`v1_hmm/resultados/rasgos.csv`), but
it saves the full matrix P(condition | movie) instead of only P(kdig = 0) and P(N = 18).
v6 uses it to carry to test what is measured per condition in data/ (the split of
koff / kdig). Test has 5 movies per condition, like data/, so the
probabilities are rescaled (Sinkhorn) so that each condition sums to 5.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneOut, cross_val_predict

AQUI = Path(__file__).resolve().parent
BASE = AQUI.parent
RASGOS = ["log_aterr", "log_ntr", "log_dur_med", "frac_vivas", "log_vini", "ratio_tar",
          "q10", "q50", "q90", "cov1", "log_nvis_fin", "aterr_ratio", "lf",
          "h_kon", "h_suma", "h_D", "h_off", "h_pi1", "h_k6", "h_kmed"]
COND = {"8PXAOX": "C09", "BWPU3Z": "C12", "9HV39E": "C06", "SAUJ7P": "C09", "FZKVZK": "C12", "X6BIQ3": "C06"}


def X_(d):
    X = d[RASGOS].copy()
    X["ldt"] = np.log(d.dt)
    return X


def sinkhorn(M, por_clase=5, vueltas=500):
    M = M + 1e-4
    for _ in range(vueltas):
        M = M / M.sum(axis=1, keepdims=True)
        M = M * (por_clase / M.sum(axis=0, keepdims=True))
    return M / M.sum(axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, default=AQUI / "resultados")
    ap.add_argument("--semillas", type=int, default=5)
    a = ap.parse_args()
    a.salida.mkdir(parents=True, exist_ok=True)
    f = pd.read_csv(BASE / "v1_hmm" / "resultados" / "rasgos.csv")
    f["condition_id"] = f.movie_id.map(COND)
    d = f[f.conj == "data"].copy()
    from os import environ
    datos = Path(environ.get("P1_DATOS", str(BASE / "datos")))
    mv = pd.read_csv(datos / "data" / "movies.csv").set_index("movie_id").condition_id
    d["condition_id"] = d.movie_id.map(mv)
    t = f[f.conj == "test"].reset_index(drop=True)
    ej = f[f.conj.str.startswith("examples")].reset_index(drop=True)

    rf = RandomForestClassifier(n_estimators=1000, random_state=0)
    pr = cross_val_predict(rf, X_(d), d.condition_id, cv=LeaveOneOut(), method="predict_proba")
    clases = sorted(d.condition_id.unique())
    acierto = float((np.array(clases)[pr.argmax(1)] == d.condition_id.values).mean())

    Pt, Pe = 0, 0
    for s in range(a.semillas):
        rf = RandomForestClassifier(n_estimators=2000, random_state=s).fit(X_(d), d.condition_id)
        Pt = Pt + sinkhorn(rf.predict_proba(X_(t)))
        Pe = Pe + rf.predict_proba(X_(ej))
    Pt = pd.DataFrame(Pt / a.semillas, columns=rf.classes_, index=t.movie_id)
    Pe = pd.DataFrame(Pe / a.semillas, columns=rf.classes_, index=ej.movie_id)
    Pt.round(4).to_csv(a.salida / "prob_condicion_test.csv")
    Pe.round(4).to_csv(a.salida / "prob_condicion_ejemplos.csv")
    print(f"data/ leave-one-out: exact condition {acierto:.3f}")
    print("examples:", {m: (COND[m], Pe.loc[m].idxmax(), round(Pe.loc[m].max(), 2)) for m in Pe.index})
    print("test, most likely condition:", Pt.idxmax(axis=1).value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
