# -*- coding: utf-8 -*-
"""v2, paso final: puntua los ejemplos y arma submission_v2/. Correr en el portatil.

  python3 -I v2/armar_v2.py [--v2 salidas/v2] [--entrega submission_v2] [--solo-evaluar]
                            [--calibrar-fino]

Bonds y constantes salen de la v2. De la v1 se conservan N en test y kdig = 0
(salidas/v1/clasificacion_*.csv). La calibracion se recalcula con los ejemplos v2.
--calibrar-fino: aplica tambien los factores de las tasas a dt = 0,2 s (la v0 y la v1
no lo hacian). Decidirlo con la tabla C09 / C10 / C11 que imprime este script.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

AQUI = Path(__file__).resolve().parent
BASE = AQUI.parent
sys.path[:0] = [str(BASE / "v1"), str(BASE / "v1_hmm")]
import armar_v1 as V1  # noqa: E402

V0, DATOS = V1.V0, V1.DATOS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", type=Path, default=BASE / "salidas" / "v2")
    ap.add_argument("--v1", type=Path, default=BASE / "salidas" / "v1")
    ap.add_argument("--entrega", type=Path, default=BASE / "submission_v2")
    ap.add_argument("--solo-evaluar", action="store_true")
    ap.add_argument("--calibrar-fino", action="store_true")
    ap.add_argument("--sin-calibrar", action="store_true",
                    help="no aplicar los factores verdad/estimado (ponerlos a 1)")
    a = ap.parse_args()

    tmp = a.v2 / "_eval_bonds"
    rb = V0.puntuar_bonds(a.v2, tmp)
    shutil.rmtree(tmp, ignore_errors=True)
    for k, r in rb.items():
        print(f"bonds [{k}] exacto {r['share_exact']:.4f}  MAE {r['mean_abs_err']:.4f}", r["por_pelicula"])
    cal = V0.calibrar(a.v2)
    ver = pd.read_csv(DATOS / "examples_kinetics" / "kinetics.csv").set_index("movie_id")
    frac, _ = V1.fraccion_kdig(ver)
    sp = V1.evaluar_params(a.v2, pd.read_csv(a.v1 / "clasificacion_ejemplos.csv"),
                           sin_calibrar=a.sin_calibrar)
    if a.sin_calibrar:
        cal = dict(cal, factores={k: 1.0 for k in cal["factores"]})
    print("factores verdad/estimado:", {k: round(v, 3) for k, v in cal["factores"].items()})
    for k, v in sp.items():
        print(f"params v2 {k}:", {x[:-19]: y for x, y in v.items() if x.endswith("log10_err")})
    res = dict(bonds={k: {x: y for x, y in r.items() if x != "texto"} for k, r in rb.items()},
               factores=cal["factores"], cocientes=cal["cocientes"], frac_kdig=frac, score_params_v2=sp,
               calibrar_fino=a.calibrar_fino, sin_calibrar=a.sin_calibrar)

    if not a.solo_evaluar:
        p = V0.params(a.v2, "data")
        mv = pd.read_csv(DATOS / "data" / "movies.csv").set_index("movie_id")
        p["cond"] = mv.condition_id
        t = p[p.cond.isin(["C09", "C10", "C11"])].groupby("cond")[
            ["dt", "kon_c", "koff_kdig", "D_anchor", "sigma_D"]].median().round(5)
        print("\nSin calibrar, condiciones con los mismos ajustes salvo dt "
              "(si coinciden, calibrar igual las tres):\n" + t.to_string())
        for c in ("data", "test"):
            q = V0.params(a.v2, c)
            print(f"{c}: {len(q)} peliculas, sin converger: {q.index[~q.convergio].tolist()}")
        if a.entrega.exists():
            shutil.rmtree(a.entrega)                       # nada de otra corrida
        ns = SimpleNamespace(v0=a.v2, n18=a.v2, v1=a.v1, entrega=a.entrega)
        res["entrega"] = V1.escribir(ns, cal, frac, pd.read_csv(a.v1 / "clasificacion_test.csv"), "mediana")
        if a.calibrar_fino:
            f = cal["factores"]
            for c in ("data", "test"):
                dt = pd.read_csv(DATOS / c / "movies.csv").set_index("movie_id").dt_s
                fp = a.entrega / f"params_{c}.csv"
                o = pd.read_csv(fp)
                fino = o.movie_id.map(dt) < 0.5
                o.loc[fino, "kon"] *= f["kon"]
                o.loc[fino, ["koff", "kdig"]] *= f["suma"]
                o.to_csv(fp, index=False, float_format="%.6g")
                res["entrega"][c]["sin_calibrar_tasas"] = 0
        print("entrega:", a.entrega, res["entrega"])
    (a.v2 / "resumen_v2.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
