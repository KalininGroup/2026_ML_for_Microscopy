# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Test 1, comparison of the policy against chance, and error-coverage curve. Internal only. See PROTOCOL-DECISION.md."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI), str(AQUI / "candidates"), str(AQUI.parent / "repos/michack3-reliable-sem/src")]
import claude_code_decide as dec
import harness
import stop_signal

RES = AQUI / "results"
ds = harness.Dataset(harness.RAIZ / "repos/michack3-reliable-sem/data/processed")
baja = list(csv.DictReader((RES / "figura/interno_base.csv").open()))
alta = list(csv.DictReader((RES / "claude_code_r2_alta/filas.csv").open()))
assert [f["roi"] for f in baja] == [f["roi"] for f in alta]
eta = {(r["roi"], v): dec.dos_tonos(ds.image(r["roi"], v)) for r in ds.regions for v in ("bse_low", "bse_high")}

print("== Test 1: the 'two tones' signal on method B (cheap BSE view)")
filas = [dict(f, risk=1 - eta[f["roi"], "bse_low"]) for f in baja]
print(stop_signal.informe(filas))
print("== Reference: forest ambiguity (the risk B already computed)")
print(stop_signal.informe(baja))

# error-coverage curve (ordered by risk within each training run) against random abstention
grupos = [list(range(i, i + 4)) for i in range(0, 24, 4)]
especimenes = {f["specimen"] for f in baja}
# the bench yields groups (0,1), (2,3), (4,5): in each pair, one group was trained on the specimen the other one tests
entrena_grupo = [baja[grupos[g ^ 1][0]]["specimen"] for g in range(6)]
pliegues = [sum((grupos[g] for g in range(6) if entrena_grupo[g] == e), []) for e in sorted(set(entrena_grupo))]
err_b = np.array([float(f["error_pp"]) for f in baja]); err_a = np.array([float(f["error_pp"]) for f in alta])
senales = {"dos tonos": np.array([1 - eta[f["roi"], "bse_low"] for f in baja]),
           "ambigüedad del bosque": np.array([float(f["risk"]) for f in baja])}
ks = range(2, 9)
curvas = {n: [np.mean([err_b[p][np.argsort(np.array(r)[p], kind="stable")[:k]].mean() for p in map(np.array, pliegues)])
              for k in ks] for n, r in senales.items()}
fig, ax = plt.subplots(figsize=(7.2, 4.6))
x = [100 * k / 8 for k in ks]
for (n, y), c, m in zip(curvas.items(), ("#2a78d6", "#1baf7a"), ("o", "s")):
    ax.plot(x, y, marker=m, color=c, lw=2, label=n)
ax.axhline(err_b.mean(), color="0.5", ls="--", lw=1.5, label="al azar (valor esperado)")

# three-decision policy: training indices per row
def entrenamiento(i):
    return entrena_grupo[i // 4]

subir, abst = np.zeros(24, bool), np.zeros(24, bool)
for i, f in enumerate(baja):
    propias = [r["roi"] for r in ds.regions if r["specimen"] == entrenamiento(i)]
    t_b = np.median([eta[r, "bse_low"] for r in propias]); t_a = np.median([eta[r, "bse_high"] for r in propias])
    subir[i] = eta[f["roi"], "bse_low"] < t_b
    abst[i] = subir[i] and eta[f["roi"], "bse_high"] < t_a
final = np.where(subir, err_a, err_b)
obs = final[~abst].mean()
coste_b = np.array([float(f["cost"]) for f in baja]); coste_a = np.array([float(f["cost"]) for f in alta])
coste = (coste_b + np.where(subir, coste_a, 0)).mean()

rng = np.random.default_rng(0)
azar = np.empty(20000)
for s in range(len(azar)):
    su, ab = np.zeros(24, bool), np.zeros(24, bool)
    for g in grupos:
        u = rng.choice(g, size=subir[g].sum(), replace=False); su[u] = True
        ab[rng.choice(u, size=abst[g].sum(), replace=False)] = True
    azar[s] = np.where(su, err_a, err_b)[~ab].mean()
p = np.mean(azar <= obs + 1e-9)
print(f"\n== Policy: accept directly {24 - subir.sum()}/24 · request another view {subir.sum()}/24 · abstain {abst.sum()}/24")
print(f"coverage {np.mean(~abst):.2f} · accepted error {obs:.2f} pp (B accepting everything {err_b.mean():.2f}) · random {azar.mean():.2f} (p={p:.3f})")
print(f"wrong stops (>5 pp) among accepted {np.mean(final[~abst] > 5):.2f} · mean cost {coste:,.0f} ({coste / coste_b.mean():.1f}x the cheap view)")
for s in sorted(especimenes):
    g = np.array([f["specimen"] == s for f in baja])
    print(f"  {s:12s} extra views {subir[g].sum()}/8 · abstentions {abst[g].sum()}/8 · accepted error "
          + (f"{final[g & ~abst].mean():.2f}" if (g & ~abst).any() else "none accepted"))
with (RES / "decision_interno.csv").open("w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["roi", "trained_on", "eta_low", "decision", "error_pp"])
    for i, f in enumerate(baja):
        w.writerow([f["roi"], entrenamiento(i), round(eta[f["roi"], "bse_low"], 4),
                    "abstain" if abst[i] else "accept after extra view" if subir[i] else "accept", round(final[i], 3)])
ax.scatter([100 * np.mean(~abst)], [obs], s=130, marker="*", color="#eda100", zorder=4, label="programa: 3 decisiones")
ax.set_xlabel("respuestas aceptadas (%)"); ax.set_ylabel("error de las aceptadas (pp)")
ax.set_title("Error frente a cobertura (pruebas internas)", fontsize=11)
ax.grid(color="0.92", lw=0.6); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8.5)
for l in ("top", "right"): ax.spines[l].set_visible(False)
fig.tight_layout(); fig.savefig(RES / "error_vs_cobertura.png", dpi=140)
ax.set_title("Error against coverage (internal tests)", fontsize=11)
ax.set_xlabel("accepted answers (%)"); ax.set_ylabel("error of accepted answers (pp)")
ax.legend(ax.get_legend_handles_labels()[0], ["two tones", "forest ambiguity", "random (expected)", "program: 3 decisions"], frameon=False, fontsize=8.5)
(AQUI.parent / "submission").mkdir(exist_ok=True); fig.savefig(AQUI.parent / "submission/error_vs_coverage.png", dpi=140)
