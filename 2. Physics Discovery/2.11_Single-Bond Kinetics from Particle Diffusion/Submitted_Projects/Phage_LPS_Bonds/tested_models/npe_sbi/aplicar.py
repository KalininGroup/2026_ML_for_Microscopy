# -*- coding: utf-8 -*-
"""v4: aplica el NPE a las peliculas reales, lo valida con los ejemplos y escribe la entrega.

  python3 -I v4_hmm/aplicar.py [--modelo v4_hmm/modelo] [--sin-entrega]

kon, koff + kdig, D_anchor, n_binders y los bonds son los de la v2 (v2_hmm/resultados). Solo cambia el
REPARTO de koff + kdig:  kdig = f * suma,  koff = (1 - f) * suma,  con f de la decision del NPE.
rel_lps_conc en test (desconocido) se asigna con una regla comprobada en data/ (ver `rel_lps_test`).
Escribe v4_hmm/resultados/: reparto_npe.csv, params_data.csv, params_test.csv, resumen_v4.json.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
BASE = AQUI.parents[1]
sys.path.insert(0, str(AQUI))
import entrenar as E  # noqa: E402
import resumen as R  # noqa: E402

DATOS = Path(os.environ.get("P1_DATOS", str(BASE / "data" / "Phage_tracking_kinetics_hackaton" / "public")))
SAL = BASE / "salidas" / "npe"
F_V1 = 0.640
FACT_SUMA = 1.111


def rel_lps_test(r):
    """Regla para test: 6 si kon_c > 0,04 (C08); 1/6 si todo esta marcado y hay > 600 trazas (C15); si no, 1."""
    if r["kon_c"] > 0.04:
        return 6.0
    if r["label_fraction"] > 0.999 and r["n_tracks"] > 600:
        return 0.167
    return 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", type=Path, default=AQUI / "modelo")
    ap.add_argument("--sin-entrega", action="store_true")
    a = ap.parse_args()
    import torch
    torch.manual_seed(0)
    M = E.Modelo(a.modelo)
    reales = [json.loads(f.read_text()) for f in sorted((SAL / "reales").glob("*.json"))]
    ok = [rel_lps_test(r) == r["rel_lps"] for r in reales if r["conjunto"] == "data"]
    print(f"regla de rel_lps en data/: {np.mean(ok):.3f} de acierto ({len(ok)} peliculas)")
    v2 = pd.concat([pd.read_csv(BASE / "v2_hmm" / "resultados" / f"params_{c}.csv").assign(conjunto=c)
                    for c in ("data", "test")]).set_index("movie_id")
    filas = []
    for r in reales:
        rel = r["rel_lps"] if r["conjunto"] != "test" else rel_lps_test(r)
        x = R.vector(r, r["label_fraction"], rel)
        mid = r["movie_id"]
        suma = float(v2.koff[mid] + v2.kdig[mid]) if mid in v2.index else r["koff_kdig"] * FACT_SUMA
        p = M.predecir(x, suma, n=1000)
        filas.append(dict(movie_id=mid, conjunto=r["conjunto"], condicion=r["condition_id"], rel_lps=rel, suma=suma,
                          pend_sub=x[R.NOMBRES.index("pend_sub")], **p,
                          f_v2=(float(v2.kdig[mid]) / suma if mid in v2.index else np.nan)))
    T = pd.DataFrame(filas)
    T["koff"] = (1 - T.f_decision) * T.suma
    T["kdig"] = T.f_decision * T.suma
    (AQUI / "resultados").mkdir(exist_ok=True)
    T.round(6).to_csv(AQUI / "resultados" / "reparto_npe.csv", index=False)

    print("\n=== EJEMPLOS CON CONSTANTES CONOCIDAS ===")
    ver = pd.read_csv(DATOS / "examples_kinetics" / "kinetics.csv").set_index("movie_id")
    ej = T[T.conjunto == "examples_kinetics"].set_index("movie_id")
    filas, res = [], {}
    for m in ver.index:
        v, e = ver.loc[m], ej.loc[m]
        fv = v.kdig / (v.koff + v.kdig)
        f1 = 0.0 if m == "FZKVZK" else F_V1                    # regla de la v1 (optimista: C12 -> 0)
        S = e.suma
        en, e1 = E.perdida(e.f_decision, fv, S), E.perdida(f1, fv, S)
        filas.append(dict(pelicula=m, f_verdad=fv, P_kdig0=e.P_kdig0, f_mediana=e.f_mediana, f_q05=e.f_q05,
                          f_q95=e.f_q95, f_decision=e.f_decision, koff_npe=en[0], kdig_npe=en[1], koff_v1=e1[0],
                          kdig_v1=e1[1], kon_verdad=v.kon, kon_npe=e.kon_npe, D_verdad=v.D_anchor, D_npe=e.D_npe,
                          suma_verdad=v.koff + v.kdig, suma_npe=e.suma_npe))
    Ej = pd.DataFrame(filas)
    print(Ej.round(4).T.to_string())
    res["ejemplos"] = Ej.to_dict("records")
    res["error_ejemplos"] = {k: float(Ej[k].mean()) for k in ("koff_npe", "kdig_npe", "koff_v1", "kdig_v1")}
    print("error medio |log10| (solo reparto; suma de la v2):", {k: round(v, 3) for k, v in res["error_ejemplos"].items()})

    print("\n=== data/ y ejemplos POR CONDICION (mediana de las peliculas) ===")
    d = T[T.conjunto != "test"]
    tc = d.groupby("condicion").agg(n=("f_decision", "size"), rel_lps=("rel_lps", "first"), pend_sub=("pend_sub", "median"),
                                    P_kdig0=("P_kdig0", "median"), f_mediana=("f_mediana", "median"),
                                    f_q05=("f_q05", "median"), f_q95=("f_q95", "median"),
                                    f_decision=("f_decision", "median"), f_dec_min=("f_decision", "min"),
                                    f_dec_max=("f_decision", "max"), f_v2=("f_v2", "median")).round(3)
    print(tc.to_string())
    res["por_condicion"] = tc.reset_index().to_dict("records")
    t = T[T.conjunto == "test"]
    print(f"\ntest: {len(t)} peliculas; kdig = 0 en {(t.f_decision == 0).sum()} (v2: {(t.f_v2 == 0).sum()}); "
          f"rel_lps asignado: {t.rel_lps.value_counts().to_dict()}")
    if not a.sin_entrega:
        for c in ("data", "test"):
            o = pd.read_csv(BASE / "v2_hmm" / "resultados" / f"params_{c}.csv")
            n = T.set_index("movie_id").loc[o.movie_id]
            o["koff"], o["kdig"] = n.koff.to_numpy(), n.kdig.to_numpy()
            o.to_csv(AQUI / "resultados" / f"params_{c}.csv", index=False, float_format="%.6g")
        print("entrega escrita en", AQUI / "resultados", "(bonds: los de results_data/v2_hmm/bonds_*.zip)")
    (AQUI / "resultados" / "resumen_v4.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
