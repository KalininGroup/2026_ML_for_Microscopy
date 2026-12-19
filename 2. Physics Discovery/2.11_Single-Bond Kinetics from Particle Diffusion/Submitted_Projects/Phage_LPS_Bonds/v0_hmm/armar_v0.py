# -*- coding: utf-8 -*-
"""Arma la entrega v0 y la evalua con score.py sobre los ejemplos.

  python3 armar_v0.py [--salida salidas/v0] [--entrega submission_v0]

1. bonds de examples_bonds: puntua moda y mediana con score.py y elige.
2. calibracion de kon, koff+kdig y D_anchor con examples_kinetics
   (factor = media geometrica verdad/estimado). Error honesto: dejando uno fuera.
   Con dt = 0,2 s las tasas NO se calibran (D_anchor si).
3. reparto de koff+kdig: fraccion de kdig = mediana de los ejemplos (v0).
4. escribe submission/: params_data.csv, params_test.csv (+ n_binders),
   bonds/<movie_id>.csv con TODAS las filas de cada pelicula.
"""
import argparse
import contextlib
import importlib.util
import io
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
# carpeta public/ del problema: variable P1_DATOS o ./datos junto a este script
DATOS = Path(os.environ.get("P1_DATOS", str(AQUI / "datos")))

_spec = importlib.util.spec_from_file_location("score", DATOS / "score.py")
score = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(score)


def params(sal, conjunto):
    fs = sorted((sal / conjunto / "params").glob("*.json"))
    return pd.DataFrame([json.loads(f.read_text()) for f in fs]).set_index("movie_id")


def puntuar_bonds(sal, tmp):
    """Puntua moda y mediana de examples_bonds con el score.py oficial."""
    res = {}
    for dec in ("moda", "mediana"):
        d = tmp / dec
        d.mkdir(parents=True, exist_ok=True)
        for f in (sal / "examples_bonds" / "bonds").glob("*.parquet"):
            b = pd.read_parquet(f)
            b[["track_id", "frame"]].assign(bonds=b[dec]).to_parquet(d / f.name, index=False)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            per = score.score_bonds(DATOS / "examples_bonds" / "tracks", d)
        w = per.answered
        res[dec] = dict(
            share_exact=float((per.share_exact * w).sum() / per.positions.sum()),
            mean_abs_err=float(np.average(per.mean_abs_err, weights=w)),
            por_pelicula=per[["movie_id", "share_exact", "mean_abs_err"]].round(4).to_dict("records"),
            texto=buf.getvalue())
    return res


def calibrar(sal):
    est = params(sal, "examples_kinetics")
    ver = pd.read_csv(DATOS / "examples_kinetics" / "kinetics.csv").set_index("movie_id")
    df = pd.DataFrame({
        "kon": ver.kon / est.kon_c,
        "suma": (ver.koff + ver.kdig) / est.koff_kdig,
        "D": ver.D_anchor / est.D_anchor}).loc[ver.index]
    frac = (ver.kdig / (ver.koff + ver.kdig))
    fac = np.exp(np.log(df).mean())
    # dejando uno fuera: factor y fraccion con las otras dos peliculas
    loo = []
    for m in ver.index:
        resto = df.drop(m)
        f = np.exp(np.log(resto).mean())
        fr = float(frac.drop(m).median())
        S = est.loc[m, "koff_kdig"] * f["suma"]
        loo.append(dict(movie_id=m, kon=est.loc[m, "kon_c"] * f["kon"], koff=(1 - fr) * S,
                        kdig=fr * S, D_anchor=est.loc[m, "D_anchor"] * f["D"]))
    loo = pd.DataFrame(loo)
    crudo = pd.DataFrame(dict(movie_id=ver.index, kon=est.loc[ver.index, "kon_c"].values,
                              koff=(1 - frac.median()) * est.loc[ver.index, "koff_kdig"].values,
                              kdig=frac.median() * est.loc[ver.index, "koff_kdig"].values,
                              D_anchor=est.loc[ver.index, "D_anchor"].values))
    ans = ver.reset_index()
    s_crudo = score.score_params(ans, crudo)
    s_loo = score.score_params(ans, loo)
    return dict(factores=fac.to_dict(), cocientes=df.round(4).to_dict("index"),
                frac_kdig=float(frac.median()), fracciones=frac.round(4).to_dict(),
                score_crudo=s_crudo.round(4).to_dict("records")[0],
                score_loo=s_loo.round(4).to_dict("records")[0])


def escribir(sal, ent, cal, dec):
    ent.mkdir(parents=True, exist_ok=True)
    (ent / "bonds").mkdir(exist_ok=True)
    f, fr = cal["factores"], cal["frac_kdig"]
    resumen = {}
    for conj, plantilla in (("data", "submission_template_data.csv"),
                            ("test", "submission_template_test.csv")):
        p = params(sal, conj)
        tpl = pd.read_csv(DATOS / plantilla)
        falta = sorted(set(tpl.movie_id) - set(p.index))
        assert not falta, f"{conj}: faltan {falta}"
        p = p.loc[tpl.movie_id]
        # dt = 0,2 s: las tasas crudas ya coinciden con las de dt = 1 s calibradas
        # (C10 frente a C09 en data/), asi que no se calibran. D_anchor si.
        fino = (p.dt < 0.5).to_numpy()
        f_kon = np.where(fino, 1.0, f["kon"])
        f_suma = np.where(fino, 1.0, f["suma"])
        S = p.koff_kdig * f_suma
        out = pd.DataFrame(dict(movie_id=tpl.movie_id.values,
                                kon=(p.kon_c * f_kon).values,
                                koff=((1 - fr) * S).values,
                                kdig=(fr * S).values,
                                D_anchor=(p.D_anchor * f["D"]).values,
                                n_binders=p.N.values))
        out.to_csv(ent / f"params_{conj}.csv", index=False, float_format="%.6g")
        filas = 0
        for mid in tpl.movie_id:
            b = pd.read_parquet(sal / conj / "bonds" / f"{mid}.parquet")
            n_orig = pd.read_parquet(DATOS / conj / "tracks" / f"{mid}.parquet",
                                     columns=["frame"]).shape[0]
            assert len(b) == n_orig, f"{mid}: {len(b)} filas vs {n_orig}"
            b[["track_id", "frame"]].assign(bonds=b[dec]).to_csv(
                ent / "bonds" / f"{mid}.csv", index=False)
            filas += len(b)
        resumen[conj] = dict(peliculas=len(tpl), filas_bonds=filas,
                             sin_calibrar_tasas=int(fino.sum()))
    return resumen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default=str(AQUI / "salidas" / "v0"))
    ap.add_argument("--entrega", default=str(AQUI / "submission_v0"))
    ap.add_argument("--solo-evaluar", action="store_true")
    a = ap.parse_args()
    sal, ent = Path(a.salida), Path(a.entrega)
    tmp = sal / "_eval_bonds"
    shutil.rmtree(tmp, ignore_errors=True)

    rb = puntuar_bonds(sal, tmp)
    for dec in ("moda", "mediana"):
        print(f"bonds ejemplos [{dec:7s}] share exact {rb[dec]['share_exact']:.4f}  "
              f"MAE {rb[dec]['mean_abs_err']:.4f}")
        for r in rb[dec]["por_pelicula"]:
            print(f"    {r['movie_id']}  {r['share_exact']:.4f}  {r['mean_abs_err']:.4f}")
    dec = max(("mediana", "moda"), key=lambda k: (round(rb[k]["share_exact"], 3), -rb[k]["mean_abs_err"]))
    print("decodificador elegido:", dec)

    cal = calibrar(sal)
    print("factores verdad/estimado:", {k: round(v, 4) for k, v in cal["factores"].items()})
    print("cocientes por pelicula:", cal["cocientes"])
    print("fraccion kdig (mediana ejemplos):", round(cal["frac_kdig"], 4), cal["fracciones"])
    print("score params SIN calibrar:", cal["score_crudo"])
    print("score params calibrado (dejando uno fuera):", cal["score_loo"])

    res = dict(bonds={k: {kk: vv for kk, vv in v.items() if kk != "texto"} for k, v in rb.items()},
               decodificador=dec, calibracion=cal)
    if not a.solo_evaluar:
        res["entrega"] = escribir(sal, ent, cal, dec)
        print("entrega escrita en", ent, res["entrega"])
    (sal / "resumen_v0.json").write_text(json.dumps(res, indent=1, default=float))
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
