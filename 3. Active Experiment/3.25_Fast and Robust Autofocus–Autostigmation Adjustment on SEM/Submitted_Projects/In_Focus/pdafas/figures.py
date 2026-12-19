"""The astigmatism figure for the video and the summary.

    python -m pdafas.figures --results results_cv5 --out final

physics.png - the probe log-ratio across angle for negative / zero / positive stigX and stigY
error: astigmatism shows up as a cos(2 theta) pattern whose sign flips with the stigmator error,
which is what the jump model reads. The fit of each mean curve and its per-volume sign
consistency go to physics_astigmatism.json. (The results figures are made by pdafas.summarize.)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .features import DEFAULT
from .model import load_table

INK, MUTED = "#191919", "#666666"
SIGN_COLORS = {-2: "#257de0", 0: "#8a8a8a", 2: "#ec4647"}     # blue / neutral / red: opposite errors, opposite hues


def astig_curves(tables: Path, axis: int, probe=2, bands=slice(2, 6)):
    """Per-volume angular profile of log P(focus+probe) - log P(current), mean removed,
    at stigmator error -2, 0, +2 on ``axis`` (1 = stigX, 2 = stigY); focus and the other
    stigmator at the expert optimum. Returns {error: array (n_volumes, n_angles)}."""
    na, nb = DEFAULT.n_angles, DEFAULT.n_bands
    out = {}
    for v in (-2, 0, 2):
        acc = []
        for f in sorted(tables.glob("vol_*.npz")):
            lut, F, half = load_table(tables, f.stem)
            if half[axis] < abs(v):
                continue
            p = [0, 0, 0]
            p[axis] = v
            q = (p[0] + probe, p[1], p[2])
            if tuple(p) in lut and q in lut:
                r = (F[lut[q]] - F[lut[tuple(p)]]).reshape(na, nb)[:, bands].mean(axis=1)
                acc.append(r - r.mean())
        if acc:
            out[v] = np.array(acc)
    return out


def physics_figure(tables: Path, out: Path):
    """Mean over volumes of the probe log-ratio across angle, for stigX and stigY errors."""
    na = DEFAULT.n_angles
    ang = (np.arange(na) + 0.5) * 180 / na
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.7), sharey=True)
    report = {}
    for ax, axis in zip(axes, (1, 2)):
        name = f"stig{'XY'[axis - 1]}"
        curves = astig_curves(tables, axis)
        for v, A in curves.items():
            c = A.mean(axis=0)
            ax.plot(ang, c, marker="o", ms=5.5, lw=2, color=SIGN_COLORS[v], label="no error" if v == 0 else f"error {v:+d} steps")
            # least-squares cos/sin(2 theta) fit of the mean curve, and how many volumes share its sign
            X = np.c_[np.cos(2 * np.deg2rad(ang)), np.sin(2 * np.deg2rad(ang))]
            coef, *_ = np.linalg.lstsq(X, c, rcond=None)
            fit = X @ coef
            report[f"{name} {v:+d}"] = {
                "amplitude": float(np.hypot(*coef)),
                "peak_direction_deg": float(np.rad2deg(np.arctan2(coef[1], coef[0])) / 2 % 180),
                "r2_of_2theta_fit": float(1 - ((c - fit) ** 2).sum() / max((c ** 2).sum(), 1e-12)),
                "volumes_with_same_sign": int(((A @ fit) > 0).sum()), "n_volumes": int(len(A)),
            }
        ax.axhline(0, color="0.8", lw=0.8, zorder=0)
        ax.set_title(f"{name} error", fontsize=10, color=INK)
        ax.set_xlabel("spatial-frequency direction (degrees)", color=INK)
        ax.set_xticks(range(0, 181, 45))
        ax.tick_params(colors=MUTED)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("log P(focus+2) \u2212 log P(current)\n(mean over angle removed)", color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8.5, loc="lower center", ncol=3, labelcolor=INK)
    fig.suptitle("Astigmatism leaves a cos 2\u03b8 pattern: its sign follows the error, its axis follows the stigmator",
                 fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(out / "physics.png", dpi=170)
    plt.close(fig)
    (out / "physics_astigmatism.json").write_text(json.dumps(report, indent=2))
    for k, r in report.items():
        print(f"  {k}: amplitude {r['amplitude']:.2f}, peak direction {r['peak_direction_deg']:.0f} deg, "
              f"R2 of 2-theta fit {r['r2_of_2theta_fit']:.2f}, same sign in {r['volumes_with_same_sign']}/{r['n_volumes']} volumes")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_cv5", help="folder holding tables_v2/")
    ap.add_argument("--out", default="final")
    a = ap.parse_args(argv)
    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    physics_figure(res / "tables_v2" if (res / "tables_v2").is_dir() else res / "tables", out)
    print(f"wrote {out / 'physics.png'} and {out / 'physics_astigmatism.json'}")


if __name__ == "__main__":
    main()
