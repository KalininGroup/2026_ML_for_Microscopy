# -*- coding: utf-8 -*-
"""Junta los resultados (reales dt=1 del repositorio, reales dt=5 y simulados) en tablas y figuras.

    python resumen_y_figuras.py
Escribe resultados/tabla_comparacion.csv, resultados/tabla_bic.csv y figuras/*.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

AQUI = Path(__file__).resolve().parent
RES = AQUI / "resultados"; FIG = AQUI / "figuras"; FIG.mkdir(exist_ok=True)
REPO = AQUI.parent / "hmm_libre"
PELIS = ["8PXAOX", "BWPU3Z", "9HV39E"]

# ---------------------------------------------------------------- cargar
r1_bic = pd.read_csv(REPO / "resultados_bic_vecinas.csv")
r1_eval = pd.read_csv(REPO / "resultados_eval_vecinas.csv")
r5_bic = pd.read_csv(RES / "real_dt5" / "bic.csv")
r5_eval = pd.read_csv(RES / "real_dt5" / "eval.csv")
s_bic = pd.read_csv(RES / "sim" / "bic_sim.csv")
s_eval = pd.read_csv(RES / "sim" / "eval_sim.csv")
s_bic["dt_ajuste"] = s_bic.dt_s

# ---------------------------------------------------------------- tabla de comparación (K de BIC, vecinas)
filas = []
for m in PELIS:
    r = r1_eval[(r1_eval.movie_id == m) & r1_eval.elegido_por_BIC].iloc[0]
    filas.append(dict(pelicula=m, datos="real dt=1 (repo, 1 arranque, Viterbi)", K=int(r.K),
                      exacto=r.exacto_ordinal, pm1=r.pm1_ordinal))
    for dt in (1.0, 5.0):
        for dec, nom in (("viterbi", "Viterbi"), ("post_avg", "marginales")):
            q = s_eval[(s_eval.movie_id == f"gemelo_{m}") & (s_eval.dt_ajuste == dt) & (s_eval.trans == "bd")
                       & s_eval.elegido_BIC & (s_eval.decod == dec)]
            if len(q):
                q = q.iloc[0]
                filas.append(dict(pelicula=m, datos=f"gemelo simulado dt={dt:g} (3 arranques, {nom})", K=int(q.K),
                                  exacto=q.exacto_ordinal, pm1=q.pm1_ordinal))
                if dec == "post_avg":
                    filas.append(dict(pelicula=m, datos=f"gemelo simulado dt={dt:g} (3 arranques, marginales, nombres por ley)",
                                      K=int(q.K), exacto=q.exacto_ley, pm1=q.pm1_ley))
    q = r5_eval[(r5_eval.movie_id == m) & (r5_eval.trans == "bd") & r5_eval.elegido_BIC & (r5_eval.decod == "post_avg")].iloc[0]
    filas.append(dict(pelicula=m, datos="real dt=5 (4 arranques, marginales)", K=int(q.K), exacto=q.exacto_ordinal, pm1=q.pm1_ordinal))
    filas.append(dict(pelicula=m, datos="real dt=5 (4 arranques, marginales, nombres por ley)", K=int(q.K),
                      exacto=q.exacto_ley, pm1=q.pm1_ley))
T = pd.DataFrame(filas)
T.to_csv(RES / "tabla_comparacion.csv", index=False)
print(T.pivot_table(index="datos", columns="pelicula", values=["K", "exacto", "pm1"]).round(3).to_string())

# ---------------------------------------------------------------- tabla BIC
def kbic(df, extra):
    g = df.loc[df.groupby(["movie_id", "trans"] + extra).BIC.idxmin()]
    return g[["movie_id", "trans"] + extra + ["K"]].rename(columns={"K": "K_BIC"})


tb = pd.concat([
    kbic(r1_bic, []).assign(datos="real dt=1 (repo)"),
    kbic(r5_bic, []).assign(datos="real dt=5"),
    kbic(s_bic, ["dt_ajuste"]).assign(datos=lambda x: "sim dt=" + x.dt_ajuste.map("{:g}".format)),
])
tb.to_csv(RES / "tabla_bic.csv", index=False)

# ---------------------------------------------------------------- figura 1: ley de movilidad
k = np.arange(1, 7)
tab = {"8PXAOX": [0.455, 0.253, 0.178, 0.135, 0.11, 0.092], "BWPU3Z": [0.394, 0.219, 0.151, 0.115, 0.093, 0.079],
       "9HV39E": [0.566, 0.31, 0.212, 0.161, 0.131, 0.108]}
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), sharey=False)
for a, (m, D) in zip(ax, tab.items()):
    D = np.array(D); y = D * k
    best = min(((np.mean((np.log(np.exp(np.mean(np.log(D) + np.log(k + dl))) / (k + dl)) - np.log(D)) ** 2), dl)
                for dl in np.linspace(0, 1, 1001)))
    dl = best[1]; Da = np.exp(np.mean(np.log(D) + np.log(k + dl)))
    c = np.polyfit(np.log(k), np.log(D), 1)
    kk = np.linspace(1, 6, 100)
    a.plot(k, y, "ko", label="medido (bonds reales)")
    a.plot(kk, Da / (kk + dl) * kk, "C0-", label=f"D_a/(k+δ), δ={dl:.2f}")
    a.plot(kk, np.exp(c[1]) * kk ** c[0] * kk, "C1--", label=f"D₁·k^-α, α={-c[0]:.2f}")
    a.plot(kk, np.full_like(kk, D[0]), "C3:", label="D_a/k (README literal)")
    a.set_title(m); a.set_xlabel("k (enlaces)"); a.set_ylabel("k · D(k)  [µm²/s]")
ax[0].legend(fontsize=7, loc="lower right")
fig.suptitle("Ley de movilidad: k·D(k) debería ser plano si D = D_a/k", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig1_ley_movilidad.png", dpi=130); plt.close(fig)

# ---------------------------------------------------------------- figura 2: curvas de BIC
def dbic(df, sel):
    q = df[sel].copy(); q["d"] = q.BIC - q.BIC.min(); return q.sort_values("K")


fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for m, col in zip(PELIS, ["C0", "C1", "C2"]):
    q = dbic(r1_bic, (r1_bic.movie_id == m) & (r1_bic.trans == "bd")); ax[0].plot(q.K, q.d / q.n_pasos.iloc[0] * 1e3, "-o", color=col, label=f"{m} real")
    q = dbic(s_bic, (s_bic.movie_id == f"gemelo_{m}") & (s_bic.trans == "bd") & (s_bic.dt_ajuste == 1.0))
    ax[0].plot(q.K, q.d / q.n_pasos.iloc[0] * 1e3, "--s", color=col, alpha=0.7, label=f"{m} gemelo sim")
    q = dbic(r5_bic, (r5_bic.movie_id == m) & (r5_bic.trans == "bd")); ax[1].plot(q.K, q.d / q.n_pasos.iloc[0] * 1e3, "-o", color=col, label=f"{m} real")
    q = dbic(s_bic, (s_bic.movie_id == f"gemelo_{m}") & (s_bic.trans == "bd") & (s_bic.dt_ajuste == 5.0))
    ax[1].plot(q.K, q.d / q.n_pasos.iloc[0] * 1e3, "--s", color=col, alpha=0.7, label=f"{m} gemelo sim")
for e, col in zip(["ideal", "ideal_hetD", "N18", "pocos_datos"], ["k", "C4", "C5", "C7"]):
    q = dbic(s_bic, (s_bic.movie_id == e) & (s_bic.dt_ajuste == 1.0)); ax[2].plot(q.K, q.d / q.n_pasos.iloc[0] * 1e3, "-o", color=col, label=e)
for a, t in zip(ax, ["dt = 1 s: real (repo) vs gemelo", "dt = 5 s: real (git sub5) vs gemelo", "escenarios simulados (dt = 1 s)"]):
    a.set_ylim(-0.05, 1.2); a.axhline(0, color="gray", lw=0.5); a.set_xlabel("K (estados)"); a.set_title(t, fontsize=9)
    a.set_ylabel("ΔBIC / nº pasos  (×10³)"); a.legend(fontsize=6.5)
fig.tight_layout(); fig.savefig(FIG / "fig2_curvas_bic.png", dpi=130); plt.close(fig)

# ---------------------------------------------------------------- figura 3: exactitud vs referencias
fig, ax = plt.subplots(figsize=(10, 4))
grupos = ["real dt=1 (repo, 1 arranque, Viterbi)", "gemelo simulado dt=1 (3 arranques, Viterbi)",
          "gemelo simulado dt=1 (3 arranques, marginales)", "real dt=5 (4 arranques, marginales, nombres por ley)",
          "gemelo simulado dt=5 (3 arranques, marginales, nombres por ley)"]
w = 0.16
for i, gname in enumerate(grupos):
    q = T[T.datos == gname].set_index("pelicula").reindex(PELIS)
    ax.bar(np.arange(3) + (i - 2) * w, q.exacto, w, label=gname)
for y, lab, st in ((0.167, "azar (1/6)", ":"), (0.481, "HMM físico v0 (repo)", "--"), (0.550, "HMM físico v2 (repo)", "-."),
                   (0.589, "techo medido (repo)", "-")):
    ax.axhline(y, color="gray", ls=st, lw=1); ax.text(2.55, y + 0.005, lab, fontsize=7, color="gray")
ax.set_xticks(np.arange(3)); ax.set_xticklabels(PELIS); ax.set_ylabel("acierto exacto de k por posición")
ax.set_xlim(-0.5, 3.3); ax.set_ylim(0, 0.68)
ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=2, frameon=False)
fig.set_size_inches(10, 5)
ax.set_title("HMM libre con el K que elige BIC (transiciones vecinas)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig3_exactitud.png", dpi=130); plt.close(fig)
print("figuras listas")
