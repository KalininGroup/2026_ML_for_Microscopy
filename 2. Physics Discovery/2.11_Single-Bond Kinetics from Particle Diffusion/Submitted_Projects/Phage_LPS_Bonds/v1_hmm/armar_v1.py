# -*- coding: utf-8 -*-
"""v1, paso 2: arma la entrega a partir de la v0 y de clasificar.py.

  python3 armar_v1.py [--v0 ../salidas/v0] [--n18 ../salidas/v1_N18] [--v1 ../salidas/v1]
                      [--entrega ../submission_v1]

Cambios respecto a la v0 (el HMM y la calibracion no cambian):
  * reparto de koff + kdig:
      - condiciones sin digestion (C04, C12) -> kdig = 0, koff = toda la suma.
        En data/ se sabe por condition_id; en test lo decide clasificar.py.
      - el resto -> kdig = fraccion media de los ejemplos con kdig > 0.
  * N en test: 18 en las 10 peliculas que elige clasificar.py (bonds y constantes
    salen del ajuste con N = 18); 6 en las demas.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
for p in (AQUI.parent / "v0_hmm", AQUI.parent):          # repo / carpeta local
    if (p / "armar_v0.py").exists():
        sys.path.insert(0, str(p))
        break
import armar_v0 as V0  # noqa: E402

DATOS, score = V0.DATOS, V0.score
KDIG0 = ("C04", "C12")


def fraccion_kdig(ver):
    fr = ver.kdig / (ver.koff + ver.kdig)
    return float(fr[fr > 0].mean()), fr


def evaluar_params(v0, ej_clas, sin_calibrar=False):
    """score.py en examples_kinetics con el reparto v1 (calibracion dejando una fuera).

    sin_calibrar: no aplica factores (f = 1). Entonces los ejemplos no se usan para nada,
    asi que medir el error en ellos es honesto sin dejar una fuera.
    """
    est = V0.params(v0, "examples_kinetics")
    ver = pd.read_csv(DATOS / "examples_kinetics" / "kinetics.csv").set_index("movie_id")
    r = pd.DataFrame({"kon": ver.kon / est.kon_c, "suma": (ver.koff + ver.kdig) / est.koff_kdig,
                      "D": ver.D_anchor / est.D_anchor}).loc[ver.index]
    _, fr = fraccion_kdig(ver)
    k0 = ej_clas.set_index("movie_id").P_kdig0 > 0.5
    filas = {"optimista": [], "estricto": []}
    for m in ver.index:
        f = pd.Series(1.0, index=["kon", "suma", "D"]) if sin_calibrar \
            else np.exp(np.log(r.drop(m)).mean())
        S = est.loc[m, "koff_kdig"] * f["suma"]
        com = dict(movie_id=m, kon=est.loc[m, "kon_c"] * f["kon"], D_anchor=est.loc[m, "D_anchor"] * f["D"])
        # optimista: la regla "C04/C12 -> kdig = 0" y la fraccion salen de los 3 ejemplos
        fo = float(fr[fr > 0].mean())
        kd = 0.0 if k0[m] else fo * S
        filas["optimista"].append({**com, "koff": S - kd, "kdig": kd})
        # estricto: todo con las otras dos peliculas; sin ejemplo con kdig = 0 no hay regla
        resto = fr.drop(m)
        fe = float(resto[resto > 0].mean())
        kd = 0.0 if (k0[m] and (resto == 0).any()) else fe * S
        filas["estricto"].append({**com, "koff": S - kd, "kdig": kd})
    ans = ver.reset_index()
    return {k: score.score_params(ans, pd.DataFrame(v)).round(4).to_dict("records")[0] for k, v in filas.items()}


def escribir(a, cal, frac, clas, dec):
    ent = a.entrega
    (ent / "bonds").mkdir(parents=True, exist_ok=True)
    f = cal["factores"]
    resumen = {}
    for conj, plantilla in (("data", "submission_template_data.csv"), ("test", "submission_template_test.csv")):
        tpl = pd.read_csv(DATOS / plantilla)
        mv = pd.read_csv(DATOS / conj / "movies.csv").set_index("movie_id")
        p6 = V0.params(a.v0, conj)
        if conj == "data":
            cond = pd.read_csv(DATOS / "conditions.csv").set_index("condition_id")
            N = mv.condition_id.map(cond.max_multivalency).astype(int)
            k0 = mv.condition_id.isin(KDIG0)
            p = p6                                     # data/ ya se ajusto con su N verdadero
            origen = {m: a.v0 for m in p.index}
        else:
            c = clas.set_index("movie_id")
            N, k0 = c.N.astype(int), c.kdig0.astype(bool)
            p18 = V0.params(a.n18, conj)
            p = pd.concat([p6.loc[N.index[N == 6]], p18.loc[N.index[N == 18]]])
            origen = {m: (a.n18 if N[m] == 18 else a.v0) for m in p.index}
        falta = sorted(set(tpl.movie_id) - set(p.index))
        assert not falta, f"{conj}: faltan {falta}"
        p = p.loc[tpl.movie_id]
        assert (p.N.values == N.loc[tpl.movie_id].values).all(), f"{conj}: N no coincide con el ajuste"
        fino = (p.dt < 0.5).to_numpy()                # dt = 0,2 s: tasas sin calibrar (como v0)
        S = p.koff_kdig.values * np.where(fino, 1.0, f["suma"])
        cero = k0.loc[tpl.movie_id].to_numpy()
        kdig = np.where(cero, 0.0, frac * S)
        out = pd.DataFrame(dict(movie_id=tpl.movie_id.values,
                                kon=p.kon_c.values * np.where(fino, 1.0, f["kon"]),
                                koff=S - kdig, kdig=kdig,
                                D_anchor=p.D_anchor.values * f["D"], n_binders=p.N.values))
        assert out.drop(columns="movie_id").notna().all().all()
        out.to_csv(ent / f"params_{conj}.csv", index=False, float_format="%.6g")
        filas, bmax = 0, 0
        for mid in tpl.movie_id:
            b = pd.read_parquet(origen[mid] / conj / "bonds" / f"{mid}.parquet")
            n_orig = pd.read_parquet(DATOS / conj / "tracks" / f"{mid}.parquet", columns=["frame"]).shape[0]
            assert len(b) == n_orig, f"{mid}: {len(b)} filas vs {n_orig}"
            assert b[dec].between(1, int(N[mid])).all(), mid
            b[["track_id", "frame"]].assign(bonds=b[dec]).to_csv(ent / "bonds" / f"{mid}.csv", index=False)
            filas += len(b); bmax = max(bmax, int(b[dec].max()))
        resumen[conj] = dict(peliculas=len(tpl), filas_bonds=filas, bonds_max=bmax,
                             N18=int((out.n_binders == 18).sum()), kdig0=int(cero.sum()),
                             sin_calibrar_tasas=int(fino.sum()))
    return resumen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v0", default=str(AQUI.parent / "salidas" / "v0"))
    ap.add_argument("--n18", default=str(AQUI.parent / "salidas" / "v1_N18"))
    ap.add_argument("--v1", default=str(AQUI.parent / "salidas" / "v1"))
    ap.add_argument("--entrega", default=str(AQUI.parent / "submission_v1"))
    a = ap.parse_args()
    a.v0, a.n18, a.v1, a.entrega = map(Path, (a.v0, a.n18, a.v1, a.entrega))

    tmp = a.v1 / "_eval_bonds"
    rb = V0.puntuar_bonds(a.v0, tmp)                   # los bonds de los ejemplos no cambian
    dec = "mediana"
    print(f"bonds ejemplos [{dec}]: exacto {rb[dec]['share_exact']:.4f}  MAE {rb[dec]['mean_abs_err']:.4f}")

    cal = V0.calibrar(a.v0)
    ver = pd.read_csv(DATOS / "examples_kinetics" / "kinetics.csv").set_index("movie_id")
    frac, fr = fraccion_kdig(ver)
    print("factores:", {k: round(v, 4) for k, v in cal["factores"].items()},
          f"| fraccion kdig (ejemplos con kdig > 0): {frac:.4f}", fr.round(4).to_dict())
    clas = pd.read_csv(a.v1 / "clasificacion_test.csv")
    ej = pd.read_csv(a.v1 / "clasificacion_ejemplos.csv")
    sp = evaluar_params(a.v0, ej)
    print("params v0 (dejando una fuera):", cal["score_loo"])
    for k, v in sp.items():
        print(f"params v1 {k}:", v)

    res = dict(bonds={dec: {kk: vv for kk, vv in rb[dec].items() if kk != "texto"}},
               factores=cal["factores"], frac_kdig=frac, fracciones=fr.to_dict(),
               score_params_v0_loo=cal["score_loo"], score_params_v1=sp)
    res["entrega"] = escribir(a, cal, frac, clas, dec)
    print("entrega:", res["entrega"])
    (a.v1 / "resumen_v1.json").write_text(json.dumps(res, indent=1, default=float))
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
