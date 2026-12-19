"""Figuras para la demo del estado actual del proyecto.

SCRIPT DE INVESTIGACIÓN — genera PNGs en ``outputs/demo/`` a partir de los
artefactos y runs ya existentes.  No modifica el pipeline de producción.

    source activate.sh
    python research/make_demo_figures.py

Salidas:
    outputs/demo/fig1_adquisicion.png   imagen real de la muestra de calibración
    outputs/demo/fig2_observables.png   observables frente al diseño experimental
    outputs/demo/fig3_objetivo.png      coste del objetivo en los tres puntos
    outputs/demo/fig4_identificabilidad.png  CRB del diseño oficial
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUTDIR = ROOT / "outputs" / "demo"
RUN = ROOT / "outputs" / "run_L1_seed3"


def figure_acquisition(outdir: Path) -> Path:
    manifest = json.loads((RUN / "manifest.json").read_text())
    record = manifest["images"][0]
    image = np.load(RUN / record["path"]).astype(float)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Imagen real de la cámara (muestra de calibración)\n"
                      f"{record['shot_id']}  ·  {record['binning']}×  ·  "
                      f"{record['exposure_s'] * 1e3:.0f} ms")
    axes[0].set_axis_off()
    zoom = image[image.shape[0] // 2 - 220:image.shape[0] // 2 + 220,
                 image.shape[1] // 2 - 220:image.shape[1] // 2 + 220]
    axes[1].imshow(np.log1p(zoom), cmap="magma")
    axes[1].set_title("Zoom 440×440 px (log): la rejilla de 463 nm")
    axes[1].set_axis_off()
    fig.suptitle("Adquisición: sólo llamadas públicas del oráculo (37 imágenes, "
                 "37 adquisiciones del presupuesto de 3000)", fontsize=10)
    fig.tight_layout()
    path = outdir / "fig1_adquisicion.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def figure_observables(outdir: Path) -> Path:
    obs_path = ROOT / "outputs" / "observables_L1_seed3.json"
    if not obs_path.exists():
        obs_path = ROOT / "artifacts" / "observables_L1_seed3.json"
    document = json.loads(obs_path.read_text())
    shots = [s for s in document["shots"] if s.get("magnification")]
    x = np.arange(len(shots))
    mag = np.array([s["magnification"] for s in shots])
    angle = np.array([s.get("angle_deg") or np.nan for s in shots])
    labels = [s["label"] for s in shots]
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    axes[0].plot(x, mag, "o-", color="#1f77b4", ms=4)
    axes[0].set_ylabel("magnificación medida")
    axes[0].set_yscale("log")
    axes[0].grid(alpha=0.3)
    axes[0].set_title("Observables extraídos de las 37 imágenes (sin usar la verdad)")
    axes[1].plot(x, angle, "o-", color="#d62728", ms=4)
    axes[1].set_ylabel("rotación de la rejilla [°]")
    axes[1].set_xlabel("índice del ajuste experimental (orden del diseño oficial)")
    axes[1].grid(alpha=0.3)
    axes[1].set_xticks(x[::3])
    axes[1].set_xticklabels([labels[i] for i in x[::3]], rotation=60, ha="right", fontsize=7)
    fig.tight_layout()
    path = outdir / "fig2_observables.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def figure_objective(outdir: Path, costs_path: Path) -> Path:
    if not costs_path.exists():
        return None
    costs = json.loads(costs_path.read_text())
    labels, data = [], []
    for key, value in costs.items():
        labels.append(key.replace(" (", "\n("))
        data.append(value["data_cost"])
    fig, ax = plt.subplots(figsize=(9, 4.4))
    bars = ax.bar(labels, data, color=["#999999", "#2ca02c", "#d62728"])
    ax.set_yscale("log")
    ax.set_ylabel("coste de datos del objetivo (log)")
    ax.set_title("El mismo objetivo, los mismos datos, tres puntos de partida\n"
                 "el θ archivado (0.538) domina: el fallo está en el solver")
    for bar, value in zip(bars, data):
        ax.text(bar.get_x() + bar.get_width() / 2, value * 1.6, f"{value:.4g}",
                ha="center", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = outdir / "fig3_objetivo.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def figure_identifiability(outdir: Path) -> Path:
    path_json = ROOT / "artifacts" / "fisher_L1.json"
    if not path_json.exists():
        return None
    document = json.loads(path_json.read_text())
    analysis = document.get("analyses", {}).get("rich") or document.get("analysis") or document
    rows = analysis.get("rows") or []
    if not rows:
        return None
    names = [r["parameter"] for r in rows]
    ratios = [float(r["ratio"]) for r in rows]
    order = np.argsort(ratios)[::-1]
    names = [names[i] for i in order]
    ratios = [ratios[i] for i in order]
    colors = ["#2ca02c" if r < 0.1 else "#ff7f0e" for r in ratios]
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.barh(range(len(ratios)), ratios, color=colors)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xscale("log")
    ax.axvline(0.1, color="k", ls="--", lw=1)
    ax.text(0.105, len(names) - 1, "  umbral 'well' (10 % del prior)", va="top", fontsize=8)
    ax.set_xlabel("CRB / sigma del prior  (log)")
    ax.set_title("Identificabilidad del diseño oficial de 37 ajustes\n"
                 "los 18 parámetros son 'well' (máx. 1,97 % del prior)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    path = outdir / "fig4_identificabilidad.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    parser.add_argument("--costs", type=Path,
                        default=OUTDIR / "objective_costs.json")
    args = parser.parse_args(argv)
    args.outdir = args.outdir.resolve()
    args.outdir.mkdir(parents=True, exist_ok=True)

    made = []
    for builder in (figure_acquisition, figure_observables):
        try:
            made.append(builder(args.outdir))
        except Exception as error:                       # pragma: no cover
            print(f"  (figura omitida: {error})")
    for builder, source in ((figure_objective, args.costs),
                            (figure_identifiability, None)):
        try:
            path = builder(args.outdir, source) if source else builder(args.outdir)
            if path:
                made.append(path)
        except Exception as error:                       # pragma: no cover
            print(f"  (figura omitida: {error})")

    for path in made:
        print(f"  {path.relative_to(ROOT)}")
    if not made:
        print("  no se pudo generar ninguna figura")


if __name__ == "__main__":
    main()
