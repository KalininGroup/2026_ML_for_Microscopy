# -*- coding: utf-8 -*-
"""v6, final step: splits koff / kdig with the measured LPS depletion, scores the examples and builds the submission.

  P1_DATOS=/path/public python3 -I v6_hmm/armar_v6.py --v6 salidas/v6 --clas v6_hmm/resultados \
        [--entrega submission_v6] [--solo-evaluar]

One hmm_v6.py fit per movie gives everything (run_v6.sh: --het --escalas-d 9, read here with --v6):
  * the BONDS, with 9 diffusion scales per track and per-particle rate heterogeneity;
  * the CONSTANTS: kon and koff + kdig from the depletion model (M1), kon asked at the start (c = 1);
    D_anchor from the model chosen by BIC (M0 and M1 give practically the same value).
  --v6het is optional and kept for the earlier two-fit variant (column "v6, two fits" of the README), where the
  constants came from a second folder fitted with --het and the bonds from --v6. Without it, --v6 gives both.

Split of koff / kdig (the new part):
  * Digestion is the only thing that consumes LPS:  dc/dt = -kdig * B(t) / L0,  L0 = L_ref * rel_lps_conc.
    Each movie measures kappa = (1 - c_fin) / A(T)  (depletion model, M1), so
        kdig = kappa * L_ref * rel_lps_conc.
  * A single movie measures kappa with noise (in the reference conditions LPS drops by 5-25 %),
    so the fraction  f = kdig / (koff + kdig)  is pooled per condition (median over the
    movies of data/ and the examples of that condition) and applied to the sum of each movie.
  * It is only used where BIC detects depletion in most movies of the condition,
    shrunk towards the reference fraction (0.64) on the logit scale; elsewhere, 0.64.
    In test, without condition_id, f = sum_c P(c | movie) f_c with the v6 classifier.
  * L_ref is a GLOBAL physical constant (the reference LPS inventory in the field). It is the
    only thing taken from the answers: from the examples with kdig > 0. It is also reported
    leave-one-out.
  * C04 and C12 (no digestion, as in v1): kdig = 0. In test, P(C04) + P(C12) > 0.5.
"""
import argparse
import contextlib
import importlib.util
import io
import json
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
BASE = AQUI.parent
DATOS = Path(os.environ.get("P1_DATOS", str(BASE / "datos")))
KDIG0 = ("C04", "C12")
F_MIN, F_MAX = 0.10, 0.95
F_PRIOR = 0.64          # mean fraction of the examples with kdig > 0 (the one of v1 / v5)
PESO_MEDIDA = 0.5
CONJ = ["examples_bonds", "examples_kinetics", "data", "test"]

_spec = importlib.util.spec_from_file_location("score", DATOS / "score.py")
score = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(score)


def cargar_params(v6):
    filas = []
    for conj in CONJ:
        for f in sorted((v6 / conj / "params").glob("*.json")):
            r = json.loads(f.read_text())
            r.pop("modelos", None); r.pop("pi", None)
            r["conj"] = conj
            filas.append(r)
    p = pd.DataFrame(filas).set_index("movie_id")
    cond = pd.concat([pd.read_csv(DATOS / c / "movies.csv")[["movie_id", "condition_id"]]
                      for c in CONJ if c != "test"]).set_index("movie_id").condition_id
    p["cond"] = cond
    cc = pd.read_csv(DATOS / "conditions.csv").set_index("condition_id")
    p["rel_lps"] = p.cond.map(cc.rel_lps_conc)
    p["kappa"] = (1.0 - p.c_fin_M1) / p.A_T
    # submitted constants: kon and koff + kdig from the depletion model (M1), because what is
    # asked is kon at the start (c = 1); M0 gives an average over the movie
    p["kon_bic"], p["S_bic"] = p.kon, p.S
    p["kon"], p["S"] = p.kon_M1, p.S_M1
    return p, cc


def _logit(x):
    return np.log(x / (1 - x))


def fracciones_por_condicion(p, L_ref, f_prior=F_PRIOR):
    """kdig fraction per condition.

    f_medida = median of kappa * L_ref * rel_lps / S over the movies of the condition.
    It is only used where BIC detects depletion (model M1) in most movies of the
    condition; without detection, kappa is noise (it is nonzero even in C04 / C12, which do not
    digest) and f_prior is used. With detection it is shrunk towards f_prior on the logit scale
    (weight 1/2), because L_ref comes from two movies."""
    q = p[p.cond.notna()].copy()
    q["f"] = q.kappa * L_ref * q.rel_lps / q.S
    g = q.groupby("cond")
    med = g.f.median().clip(F_MIN, F_MAX)
    detect = g.elegido.apply(lambda s: (s == "M1").mean() > 0.5)
    f = pd.Series(f_prior, index=med.index)
    z = PESO_MEDIDA * _logit(med[detect]) + (1 - PESO_MEDIDA) * _logit(f_prior)
    f[detect] = 1 / (1 + np.exp(-z))
    f[f.index.isin(KDIG0)] = 0.0
    q["detectado"] = q.cond.map(detect)
    return f, q, med, detect


def calibrar_L_ref(p, ver, excluir=None):
    """L_ref such that the condition fraction reproduces the truth of the examples with kdig > 0.

    Unit: with L_ref = 1, f_c(1) = median(kappa * rel_lps / S). L_ref = median(f_true / f_c(1))."""
    q = p[p.cond.notna()].copy()
    if excluir is not None:
        q = q.drop(index=excluir)
    unidad = (q.kappa * q.rel_lps / q.S).groupby(q.cond).median()
    r = []
    for m in ver.index:
        if m == excluir or ver.loc[m, "kdig"] <= 0:
            continue
        f_v = ver.loc[m, "kdig"] / (ver.loc[m, "koff"] + ver.loc[m, "kdig"])
        u = unidad.get(p.loc[m, "cond"], 0.0)
        if u > 0:
            r.append(f_v / u)
    return float(np.median(r))


def puntuar_bonds(v6, tmp, dec="mediana"):
    d = tmp / dec
    d.mkdir(parents=True, exist_ok=True)
    for f in (v6 / "examples_bonds" / "bonds").glob("*.parquet"):
        b = pd.read_parquet(f)
        b[["track_id", "frame"]].assign(bonds=b[dec]).to_parquet(d / f.name, index=False)
    with contextlib.redirect_stdout(io.StringIO()):
        per = score.score_bonds(DATOS / "examples_bonds" / "tracks", d)
    return dict(share_exact=float((per.share_exact * per.answered).sum() / per.positions.sum()),
                mean_abs_err=float(np.average(per.mean_abs_err, weights=per.answered)),
                por_pelicula=per[["movie_id", "share_exact", "mean_abs_err"]].round(4).to_dict("records"))


def tabla_params(p, idx, f_mov, kdig0):
    S = p.loc[idx, "S"].values
    kd = np.where(kdig0, 0.0, f_mov * S)
    return pd.DataFrame(dict(movie_id=list(idx), kon=p.loc[idx, "kon"].values, koff=S - kd, kdig=kd,
                             D_anchor=p.loc[idx, "D_anchor"].values, n_binders=p.loc[idx, "N"].values))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v6", type=Path, default=BASE / "salidas" / "v6",
                    help="folder of the fits (run_v6.sh: --het --escalas-d 9): the bonds and the constants come from here")
    ap.add_argument("--v6het", type=Path, default=None,
                    help="optional, the earlier two-fit variant: a second folder of fits, for the constants only")
    ap.add_argument("--clas", type=Path, default=AQUI / "resultados")
    ap.add_argument("--entrega", type=Path, default=BASE / "submission_v6")
    ap.add_argument("--resultados", type=Path, default=AQUI / "resultados")
    ap.add_argument("--solo-evaluar", action="store_true")
    a = ap.parse_args()
    a.resultados.mkdir(parents=True, exist_ok=True)

    p, cc = cargar_params(a.v6het or a.v6)
    pb, _ = cargar_params(a.v6)                       # the bonds fit (to check N)
    assert (pb.N == p.N.reindex(pb.index)).all()
    ver = pd.read_csv(DATOS / "examples_kinetics" / "kinetics.csv").set_index("movie_id")
    res = {}

    # ---- bonds
    tmp = a.v6 / "_eval"
    shutil.rmtree(tmp, ignore_errors=True)
    res["bonds"] = {dec: puntuar_bonds(a.v6, tmp, dec) for dec in ("mediana", "moda")}
    shutil.rmtree(tmp, ignore_errors=True)
    for k, r in res["bonds"].items():
        print(f"bonds [{k}] exact {r['share_exact']:.4f}  MAE {r['mean_abs_err']:.4f}", r["por_pelicula"])

    # ---- koff / kdig split
    L_ref = calibrar_L_ref(p, ver)
    f_cond, q, f_med, detect = fracciones_por_condicion(p, L_ref)
    print(f"L_ref = {L_ref:.4g}")
    print("measured kdig fraction:", f_med.round(3).to_dict())
    print("depletion detected:", sorted(detect.index[detect]))
    print("kdig fraction used:", f_cond.round(3).to_dict())
    res["L_ref"] = L_ref
    res["f_cond"] = f_cond.to_dict()
    res["f_medida"] = f_med.to_dict()
    res["detectado"] = sorted(detect.index[detect])

    # ---- score of the constants on the examples: v6 (all), v6 leave-one-out, v6 with fixed 0.64
    ej = ver.index
    filas = {"v6": [], "v6_loo": [], "v6_frac_fija": []}
    k0 = p.loc[ej, "cond"].isin(KDIG0).values
    for i, m in enumerate(ej):
        S = p.loc[m, "S"]
        base = dict(movie_id=m, kon=p.loc[m, "kon"], D_anchor=p.loc[m, "D_anchor"])
        fm = f_cond[p.loc[m, "cond"]]
        filas["v6"].append({**base, "kdig": 0 if k0[i] else fm * S, "koff": S - (0 if k0[i] else fm * S)})
        Lx = calibrar_L_ref(p, ver, excluir=m)
        fx = fracciones_por_condicion(p.drop(index=m), Lx)[0]
        fl = fx.get(p.loc[m, "cond"], 0.64)
        filas["v6_loo"].append({**base, "kdig": 0 if k0[i] else fl * S, "koff": S - (0 if k0[i] else fl * S)})
        filas["v6_frac_fija"].append({**base, "kdig": 0 if k0[i] else 0.64 * S, "koff": S - (0 if k0[i] else 0.64 * S)})
    res["params_ejemplos"] = {}
    for k, v in filas.items():
        s = score.score_params(ver.reset_index(), pd.DataFrame(v)).round(4).to_dict("records")[0]
        res["params_ejemplos"][k] = s
        print(f"params {k}:", {x[:-19]: y for x, y in s.items() if x.endswith("log10_err")})

    # ---- cross-condition checks (no answers). C08_C09 and C15_C13 are ratios of the MEDIANS over the replicas of
    # data/. The tables of the README and of summary/ use the geometric mean of the replicas instead (6.4 for
    # C08/C09 in v6, against 6.7 with the medians), so that all the versions are compared with one statistic.
    d = p[p.conj == "data"]
    med = d.groupby("cond")[["kon", "S", "D_anchor"]].median()
    sd = d.groupby("cond")[["kon", "S", "D_anchor"]].agg(lambda s: np.log10(s).std())
    res["control"] = dict(C08_C09=float(med.kon["C08"] / med.kon["C09"]),
                          C15_C13=float(med.kon["C15"] / med.kon["C13"]),
                          dispersion_kon_mediana=float(sd.kon.median()),
                          dispersion_kon_C08=float(sd.kon["C08"]),
                          elegido_M1=int((p.elegido == "M1").sum()))
    print("checks:", {k: round(v, 3) for k, v in res["control"].items()})
    pd.concat([med.add_suffix("_med"), sd.add_suffix("_sd"), f_med.rename("f_kdig_medida"),
               detect.rename("agotamiento_detectado"), f_cond.rename("f_kdig_usada")], axis=1).round(5).to_csv(
        a.resultados / "por_condicion_v6.csv")
    cols = ["conj", "cond", "N", "dt", "elegido", "kon", "kon_bic", "kon_M0", "S", "S_bic", "S_M0", "D_anchor",
            "c", "off", "sigma_D", "c_fin_M1", "A_T", "kappa", "trazas", "filas", "segundos"]
    p[cols].to_csv(a.resultados / "estimaciones_crudas_v6.csv", float_format="%.6g")

    if a.solo_evaluar:
        (a.resultados / "resumen_v6.json").write_text(json.dumps(res, indent=1, default=float))
        return

    # ---- submission
    if a.entrega.exists():
        shutil.rmtree(a.entrega)
    (a.entrega / "bonds").mkdir(parents=True)
    clas_v1 = pd.read_csv(BASE / "v1_hmm" / "resultados" / "clasificacion_test.csv").set_index("movie_id")
    Pt = pd.read_csv(a.clas / "prob_condicion_test.csv").set_index("movie_id")
    res["entrega"] = {}
    for conj, plantilla in (("data", "submission_template_data.csv"), ("test", "submission_template_test.csv")):
        tpl = pd.read_csv(DATOS / plantilla)
        idx = tpl.movie_id
        falta = sorted(set(idx) - set(p.index))
        assert not falta, f"{conj}: missing {falta}"
        if conj == "data":
            kdig0 = p.loc[idx, "cond"].isin(KDIG0).values
            f_mov = p.loc[idx, "cond"].map(f_cond).values
        else:
            kdig0 = clas_v1.loc[idx, "kdig0"].astype(bool).values
            P = Pt.loc[idx, f_cond.index]
            # expected f without the no-digestion conditions (decided separately)
            Pn = P.drop(columns=list(KDIG0))
            f_mov = (Pn.values @ f_cond.drop(list(KDIG0)).values) / Pn.sum(axis=1).values
        out = tabla_params(p, idx, f_mov, kdig0)
        assert out.drop(columns="movie_id").notna().all().all()
        out.to_csv(a.entrega / f"params_{conj}.csv", index=False, float_format="%.6g")
        filas_b = 0
        for mid in idx:
            b = pd.read_parquet(a.v6 / conj / "bonds" / f"{mid}.parquet")
            n_orig = pd.read_parquet(DATOS / conj / "tracks" / f"{mid}.parquet", columns=["frame"]).shape[0]
            assert len(b) == n_orig, f"{mid}: {len(b)} rows vs {n_orig}"
            assert b.mediana.between(1, int(p.loc[mid, "N"])).all(), mid
            b[["track_id", "frame"]].assign(bonds=b.mediana).to_csv(a.entrega / "bonds" / f"{mid}.csv", index=False)
            filas_b += len(b)
        res["entrega"][conj] = dict(peliculas=len(idx), filas_bonds=filas_b, kdig0=int(kdig0.sum()),
                                    N18=int((out.n_binders == 18).sum()))
        shutil.copy(a.entrega / f"params_{conj}.csv", a.resultados / f"params_{conj}.csv")
        with zipfile.ZipFile(a.resultados / f"bonds_{conj}.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for mid in idx:
                z.write(a.entrega / "bonds" / f"{mid}.csv", f"bonds/{mid}.csv")
    print("submission:", a.entrega, res["entrega"])
    (a.resultados / "resumen_v6.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
