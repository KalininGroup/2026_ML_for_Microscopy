"""Figuras para el informe: curva riesgo-cobertura y ranking de confianza."""

import json
from pathlib import Path

import numpy as np


def plot_risk_coverage(report, out):
    """Curva riesgo-cobertura del modelo vs confianza baseline por split."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    splits = [s for s in ("test", "official_test", "val", "calibration") if s in report["splits"]]
    if not splits:
        splits = list(report["splits"])
    fig, axes = plt.subplots(1, len(splits), figsize=(4.2 * len(splits), 3.6), squeeze=False)
    for ax, split in zip(axes[0], splits):
        m = report["splits"][split]
        for key, label, color in (
            ("conformal_score", "confstem (conformal)", "#1f77b4"),
            ("baseline_confidence", "baseline (prominencia)", "#d62728"),
        ):
            # Reconstruimos la curva aproximada desde los puntos reportados.
            cov = sorted(int(k) / 100 for k in m[key]["risk_at_coverage"])
            risk = [m[key]["risk_at_coverage"][str(int(c * 100))] for c in cov]
            ax.plot([c * 100 for c in cov], [r * 100 for r in risk], "o-", label=label, color=color)
        ax.set_title(f"{split} (n={m['conformal_score']['n']}, fallos={m['conformal_score']['n_failed']})")
        ax.set_xlabel("cobertura aceptada (%)")
        ax.set_ylabel("riesgo: % imágenes con F1 < 0.8 (%)")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_score_distribution(features_csv, out):
    """Distribucion del score conformal: fallidas vs fiables."""
    import csv as _csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(_csv.DictReader(Path(features_csv).open()))
    for split in ("test", "official_test"):
        sel = [r for r in rows if r["split"] == split]
        if len(sel) < 10:
            continue
        fail = [float(r["score"]) for r in sel if r["failed"] == "1"]
        ok = [float(r["score"]) for r in sel if r["failed"] == "0"]
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        ax.hist(ok, bins=30, alpha=0.65, label=f"fiables (F1≥0.8), n={len(ok)}", color="#2ca02c")
        ax.hist(fail, bins=30, alpha=0.65, label=f"fallidas, n={len(fail)}", color="#d62728")
        ax.set_xlabel("score conformal = P(no fallar)")
        ax.set_ylabel("nº de imágenes")
        ax.set_title(f"Separación del score en {split}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        p = Path(out).with_name(Path(out).stem + f"_{split}.png")
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=150)
        plt.close(fig)
    return out


def main_report(report_path, features_csv, out_dir):
    report = json.loads(Path(report_path).read_text())
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p1 = plot_risk_coverage(report, out_dir / "riesgo_cobertura.png")
    p2 = plot_score_distribution(features_csv, out_dir / "score_distribucion.png")
    return [str(p1), str(p2)]


if __name__ == "__main__":
    import sys

    print(main_report(sys.argv[1], sys.argv[2], sys.argv[3]))
