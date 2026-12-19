# -*- coding: utf-8 -*-
"""Tablas y figuras de la estrategia para los casos difíciles.

Lee los resultados de correr_plus.py (<tmp>/*.pkl) y de casos_dificiles.py (<casos>/*.pkl) y escribe:
  resultados/plus/ablacion.csv          métricas globales por película y variante (+ base)
  resultados/plus/casos_comparados.csv  exactitud por caso difícil, base frente a la mejor variante
  resultados/plus/escala_recuperada.csv correlación de la escala de D por traza estimada con la verdadera
  figuras/fig4_ablacion.png, figuras/fig5_casos_dificiles.png
"""
import argparse
import glob
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from casos_dificiles import tabla_casos  # noqa: E402

GEM = ["gemelo_8PXAOX", "gemelo_BWPU3Z", "gemelo_9HV39E"]
REAL = ["8PXAOX", "BWPU3Z", "9HV39E"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", default="/tmp/plus")
    ap.add_argument("--casos", default="/tmp/casos")
    ap.add_argument("--mejor-dt1", default="V3d")
    ap.add_argument("--mejor-dt5", default="V3db2")
    a = ap.parse_args()
    out = AQUI / "resultados" / "plus"; out.mkdir(parents=True, exist_ok=True)
    fig = AQUI / "figuras"
    pk = {Path(f).stem: pickle.load(open(f, "rb")) for f in glob.glob(f"{a.tmp}/*.pkl")}
    A = pd.DataFrame([v["fila"] for v in pk.values()])
    # base: HMM libre del repo, K = 6, vecinas, marginales (casos_dificiles.py) y K de BIC (evaluación anterior)
    base = []
    for g in GEM:
        d = pd.read_pickle(f"{a.casos}/{g}.pkl"); e = d.pred_base - d.k_verdadero
        base.append(dict(pelicula=g, variante="base K=6", exacto_mediana=(e == 0).mean(), pm1_mediana=(e.abs() <= 1).mean(),
                         mae_mediana=e.abs().mean()))
    ev = pd.read_csv(AQUI / "resultados" / "sim" / "eval_sim.csv")
    for g in GEM:
        q = ev[(ev.movie_id == g) & (ev.dt_ajuste == 1.0) & (ev.trans == "bd") & ev.elegido_BIC & (ev.decod == "post_avg")].iloc[0]
        base.append(dict(pelicula=g, variante="base K de BIC", exacto_mediana=q.exacto_ordinal, pm1_mediana=q.pm1_ordinal))
    er = pd.read_csv(AQUI / "resultados" / "real_dt5" / "eval.csv")
    for m in REAL:
        q = er[(er.movie_id == m) & (er.K == 6) & (er.decod == "post_avg")]
        mejor = q.loc[q[["exacto_ordinal", "exacto_ley"]].max(1).idxmax()]
        ex = max(mejor.exacto_ordinal, mejor.exacto_ley)
        base.append(dict(pelicula=m, variante="base K=6 (mejor de 4)", exacto_mediana=ex,
                         pm1_mediana=mejor.pm1_ordinal if ex == mejor.exacto_ordinal else mejor.pm1_ley))
    A = pd.concat([pd.DataFrame(base), A], ignore_index=True)
    for c, v in (("kon_c", "kon_verdad"), ("koff_kdig", "koff_kdig_verdad"), ("D_anchor", "D_anchor_verdad")):
        if v in A:
            A[f"err_{c}"] = np.abs(np.log10(A[c] / A[v]))
    A.to_csv(out / "ablacion.csv", index=False)
    piv = A[A.pelicula.isin(GEM + REAL)].pivot_table(index="variante", columns="pelicula", values="exacto_mediana")
    print(piv.round(3).to_string())

    # ---- casos difíciles: base frente a la mejor variante (gemelos dt = 1 s)
    filas, esc_rows = [], []
    for g in GEM:
        d = pd.read_pickle(f"{a.casos}/{g}.pkl")
        r = pk[f"{g}_{a.mejor_dt1}"]
        assert (r["track_id"] == d.track_id.to_numpy()).all() and (r["frame"] == d.frame.to_numpy()).all()
        for nom, pred in (("base", d.pred_base.to_numpy()), (a.mejor_dt1, r["mediana"])):
            t = tabla_casos(d, pred, nom); t.insert(0, "pelicula", g); filas.append(t)
        tr = pd.DataFrame(dict(track_id=d.track_id, verdad=d.escala_D, estimada=r["escala"])).groupby("track_id").first()
        esc_rows.append(dict(pelicula=g, trazas=len(tr), corr_log=np.corrcoef(np.log(tr.verdad), np.log(tr.estimada))[0, 1],
                             pendiente=np.polyfit(np.log(tr.verdad), np.log(tr.estimada), 1)[0]))
    C = pd.concat(filas)
    C.to_csv(out / "casos_comparados.csv", index=False)
    pd.DataFrame(esc_rows).to_csv(out / "escala_recuperada.csv", index=False)
    print(pd.DataFrame(esc_rows).round(3))
    agg = (C.assign(ok=C.exacto * C.n).groupby(["modelo", "rasgo", "categoria"], sort=False)
           .agg(n=("n", "sum"), ok=("ok", "sum"), frac_err=("frac_errores", "mean")).reset_index())
    agg["exacto"] = agg.ok / agg.n
    print(agg.pivot_table(index=["rasgo", "categoria"], columns="modelo", values="exacto", sort=False).round(3).to_string())

    # ---- figura 4: ablación
    orden = ["base K de BIC", "base K=6", "V1", "V2", "V3", "V3d"]
    etiquetas = ["base\n(K de BIC)", "base\n(K = 6)", "V1\nhuecos+salida", "V2\n+escala por traza",
                 "V3\n+ley (δ libre)", "V3d\n+ley (δ = 0,24)"]
    fg, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[3, 2]))
    for i, g in enumerate(GEM):
        y = [A[(A.pelicula == g) & (A.variante == v)].exacto_mediana.mean() for v in orden]
        ax[0].plot(range(len(orden)), y, "-o", label=g.replace("gemelo_", "gemelo "))
    ax[0].axhline(0.55, color="gray", ls="-.", lw=1); ax[0].text(0, 0.553, "HMM físico v2 (repo, datos reales)", fontsize=7, color="gray")
    ax[0].set_xticks(range(len(orden))); ax[0].set_xticklabels(etiquetas, fontsize=7.5)
    ax[0].set_ylabel("acierto exacto"); ax[0].set_title("dt = 1 s (gemelos simulados)", fontsize=10); ax[0].legend(fontsize=8)
    orden5 = ["base K=6 (mejor de 4)", "V1", "V3", "V3d", "V3b2", "V3db2"]
    et5 = ["base K=6\n(mejor de 4)", "V1", "V3", "V3d", "V3b2\n(saltos ±2)", "V3db2\n(δ fijo, ±2)"]
    for m in REAL:
        y = [A[(A.pelicula == m) & (A.variante == v)].exacto_mediana.mean() for v in orden5]
        ax[1].plot(range(len(orden5)), y, "-o", label=m)
    ax[1].set_xticks(range(len(orden5))); ax[1].set_xticklabels(et5, fontsize=7.5)
    ax[1].set_title("dt = 5 s (películas reales)", fontsize=10); ax[1].legend(fontsize=8)
    fg.tight_layout(); fg.savefig(fig / "fig4_ablacion.png", dpi=130); plt.close(fg)

    # ---- figura 5: casos difíciles
    fg, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for a_, (rasgo, titulo) in zip(ax, [("k_verdadero", "k verdadero"), ("escala_D", "escala de D de la traza"),
                                        ("dist_transicion", "distancia a la transición (fotogramas)")]):
        q = agg[agg.rasgo == rasgo]
        cats = list(dict.fromkeys(q.categoria))
        if rasgo == "dist_transicion":
            cats = sorted(cats, key=lambda c: float(c.strip("(]").split(",")[0]))
        if rasgo == "escala_D":
            cats = sorted(cats, key=lambda c: float(c.strip("(]").split(",")[0]))
        xb = np.arange(len(cats))
        for j, (mod, col) in enumerate((("base", "C7"), (a.mejor_dt1, "C0"))):
            yv = [q[(q.modelo == mod) & (q.categoria == c)].exacto.iloc[0] for c in cats]
            a_.bar(xb + (j - 0.5) * 0.38, yv, 0.38, color=col, label="base (repo)" if mod == "base" else f"{mod} (estrategia)")
        bonitos = {"(-1.0, 0.0]": "0", "(0.0, 1.0]": "1", "(1.0, 3.0]": "2–3", "(3.0, 7.0]": "4–7",
                   "(7.0, 15.0]": "8–15", "(15.0, 1000000000.0]": "> 15", "(0.0, 0.8]": "< 0,8",
                   "(0.8, 0.9]": "0,8–0,9", "(0.9, 1.1]": "0,9–1,1", "(1.1, 1.25]": "1,1–1,25", "(1.25, 9.0]": "> 1,25"}
        a_.set_xticks(xb); a_.set_xticklabels([bonitos.get(c, c) for c in cats], fontsize=8)
        a_.set_title(titulo, fontsize=9); a_.set_ylim(0, 0.8)
    ax[0].set_ylabel("acierto exacto"); ax[0].legend(fontsize=7)
    fg.suptitle("Casos difíciles en los gemelos dt = 1 s: base frente a la estrategia", fontsize=10)
    fg.tight_layout(); fg.savefig(fig / "fig5_casos_dificiles.png", dpi=130); plt.close(fg)
    print("listo")


if __name__ == "__main__":
    main()
