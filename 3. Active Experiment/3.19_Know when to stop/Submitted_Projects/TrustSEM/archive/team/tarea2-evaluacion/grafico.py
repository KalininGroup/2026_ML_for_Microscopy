"""Tarea 2: gráfico error–coste con controles y mejoras al azar (20 semillas).
Uso:  python grafico.py --resultados results --salida salida_t2
Necesita: numpy, matplotlib. Lee los CSV de `results/` (ya generados por nosotros, banco INTERNO).
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def leer(p):
    """En el banco interno cada región aparece 2 veces (se evalúa con 2 pliegues de entrenamiento distintos).
    La clave es roi#n (n-ésima aparición), el mismo orden en todos los archivos."""
    vistos, out = {}, {}
    with open(p) as f:
        for r in csv.DictReader(f):
            vistos[r["roi"]] = vistos.get(r["roi"], 0) + 1
            out[f'{r["roi"]}#{vistos[r["roi"]]}'] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultados", default="results")
    ap.add_argument("--salida", default="salida_t2")
    a = ap.parse_args()
    R, out = Path(a.resultados), Path(a.salida)
    out.mkdir(exist_ok=True, parents=True)
    ctrl = json.loads((R / "controles.json").read_text())
    cands = {p.stem: leer(p) for p in sorted(R.glob("*.csv"))}
    baja, alta = cands["B_vista_baja"], cands["B_vista_alta"]
    rois = sorted(baja)
    e_b = np.array([float(baja[r]["error_pp"]) for r in rois]); c_b = np.array([float(baja[r]["cost"]) for r in rois])
    e_a = np.array([float(alta[r]["error_pp"]) for r in rois]); c_a = np.array([float(alta[r]["cost"]) for r in rois])
    n = len(rois)
    # Curva al azar: mejorar k regiones elegidas al azar (semillas 0-19)
    ks = np.arange(0, n + 1); medias, sds, costes = [], [], []
    for k in ks:
        maes, cs = [], []
        for s in range(20):
            rng = np.random.default_rng(s); sel = rng.permutation(n)[:k]
            e = e_b.copy(); c = c_b.copy(); e[sel] = e_a[sel]; c[sel] = c_a[sel]
            maes.append(e.mean()); cs.append(c.mean())
        medias.append(np.mean(maes)); sds.append(np.std(maes))
        costes.append(np.mean(cs))  # coste real de las regiones sorteadas (no todas cuestan igual)
    medias, sds = np.array(medias), np.array(sds)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(costes, medias, "-", color="gray", label="mejoras al azar (media de 20 semillas)")
    ax.fill_between(costes, medias - sds, medias + sds, color="gray", alpha=0.25)
    for nombre, c in cands.items():
        m = np.mean([float(x["error_pp"]) for x in c.values()]); cm = np.mean([float(x["cost"]) for x in c.values()])
        ax.scatter(cm, m, s=70, zorder=3); ax.annotate(nombre, (cm, m), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.axhline(ctrl["training_mean"], ls="--", color="r", label=f"media de entrenamiento ({ctrl['training_mean']:.1f})")
    ax.set_xscale("log"); ax.set_xlabel("coste medio por región (proxy dwell × píxeles)"); ax.set_ylabel("error medio de la fracción (pp)")
    ax.set_title("Error vs coste — banco INTERNO (entrena con 1 espécimen)"); ax.legend(); fig.tight_layout()
    fig.savefig(out / "error_vs_coste.png", dpi=120); plt.close(fig)
    # Tabla por espécimen
    esp = sorted({r["specimen"] for r in baja.values()})
    with open(out / "tabla_por_especimen.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["candidato"] + esp + ["macro_promedio"])
        for nombre, c in cands.items():
            v = [np.mean([float(x["error_pp"]) for x in c.values() if x["specimen"] == s]) for s in esp]
            w.writerow([nombre] + [round(x, 2) for x in v] + [round(float(np.mean(v)), 2)])
    # Casos: vista cara ayudó / error con "confianza" (riesgo bajo)
    mejora = sorted(rois, key=lambda r: float(baja[r]["error_pp"]) - float(alta[r]["error_pp"]), reverse=True)
    with open(out / "casos.md", "w") as f:
        f.write("## Regiones donde la vista cara ayudó más (error_baja - error_alta, pp)\n")
        for r in mejora[:3]: f.write(f"- {r}: {float(baja[r]['error_pp']):.1f} -> {float(alta[r]['error_pp']):.1f}\n")
        f.write("\n## Regiones donde la vista cara EMPEORÓ\n")
        for r in mejora[::-1][:3]: f.write(f"- {r}: {float(baja[r]['error_pp']):.1f} -> {float(alta[r]['error_pp']):.1f}\n")
        f.write("\n## Errores 'con confianza' (riesgo más bajo y error grande) de B vista baja\n")
        for r in sorted(rois, key=lambda r: float(baja[r]["risk"]))[:3]:
            f.write(f"- {r}: riesgo {float(baja[r]['risk']):.2f}, error {float(baja[r]['error_pp']):.1f} pp\n")
    print("listo:", out)


if __name__ == "__main__":
    main()
