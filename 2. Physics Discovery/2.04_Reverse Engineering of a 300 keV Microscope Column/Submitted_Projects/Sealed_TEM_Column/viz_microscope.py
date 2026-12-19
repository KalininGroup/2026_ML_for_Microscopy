"""Render microscope_digital_twin.png from L1_3.json (+ Seed 3 truth for offline viz only)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "titan_column_L1"), str(ROOT),
                str(ROOT.parent / "EDMORE" / "vendor" / "talos-twin")]

import solve
solve._find_packages()


def load_submission(path: Path):
    sub = json.loads(path.read_text(encoding="utf-8"))
    est = sub["estimates"]
    rows = []
    for el, params in est.items():
        for key, (val, sig) in params.items():
            rows.append((f"{el}.{key}", float(val), float(sig)))
    return sub, rows


def panel_column(ax, rows):
    """Schematic 300 keV column with L1-fitted z shifts called out."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 22)
    ax.axis("off")
    ax.set_title("300 keV TEM column (L1 fitted)", fontsize=11)

    # (name, y_mm schematic, L1-hidden?)
    stack = [
        ("Gun / C1–C3\n(L2/L3)", 20.0, False),
        ("Mini condenser\n(L2/L3)", 17.5, False),
        ("Objective\n(L2/L3)", 15.0, False),
        ("Diffraction", 12.5, True),
        ("Intermediate", 10.0, True),
        ("Projector 1", 7.5, True),
        ("Projector 2", 5.0, True),
        ("Image deflectors", 3.0, True),
        ("Camera", 1.0, False),
    ]
    z_by = {k.split(".")[0]: v for k, v, _ in rows if k.endswith(".z_mm")}
    for name, y, is_l1 in stack:
        color = "#4C78A8" if is_l1 else "#B8B8B8"
        ax.add_patch(FancyBboxPatch((2.2, y - 0.7), 5.6, 1.4,
                                    boxstyle="round,pad=0.05", facecolor=color,
                                    edgecolor="#222", alpha=0.85))
        ax.text(5, y, name, ha="center", va="center", fontsize=8, color="white" if is_l1 else "#222")
        el = name.split("\n")[0].lower().replace(" ", "_")
        # map display names to element keys
        key_map = {
            "diffraction": "diffraction_lens",
            "intermediate": "intermediate_lens",
            "projector_1": "projector_lens_1",
            "projector_2": "projector_lens_2",
            "image_deflectors": "image_deflector_upper",
        }
        ek = key_map.get(el)
        if ek and ek in z_by:
            ax.text(8.2, y, f"ẑ={z_by[ek]:.2f} mm", fontsize=7, va="center", color="#333")

    # ray
    ax.plot([5, 5], [21.2, 1.6], color="#E45756", lw=2.0, alpha=0.8)
    ax.annotate("", xy=(5, 1.5), xytext=(5, 2.2),
                arrowprops=dict(arrowstyle="->", color="#E45756", lw=2))
    ax.text(0.3, 21.5, "e⁻ 300 keV", fontsize=8, color="#E45756")
    ax.text(0.3, 0.3, "Blue = L1-hidden elements recovered in solve.py", fontsize=7, color="#555")


def panel_grating(ax):
    """Acquire one Seed-3 grating frame and overlay NCC / angle."""
    from mlm3.column_oracle import ColumnOracle
    from tem_twin3.column_oracle.identifiability import default_design

    col = ColumnOracle("L1", 3)
    cmd = default_design("L1")[0]
    col.reset()
    col.set_specimen(True)
    shot = col.acquire(exposure_s=0.1, binning=2)
    img = shot["image"].astype(float)
    px = float(shot["pixel_size_m"])
    log_mag, rot, ncc = solve.measure_log_mag_and_rot(img, px)

    # show central crop
    c = img.shape[0] // 2
    crop = img[c - 256:c + 256, c - 256:c + 256]
    lo, hi = np.percentile(crop, [5, 99.5])
    ax.imshow(np.clip(crop, lo, hi), cmap="gray", origin="upper")
    ax.set_title("Seed 3 cross-grating (setting 0)", fontsize=11)
    ax.axis("off")
    label = f"NCC={ncc:.2f}"
    if np.isfinite(rot):
        label += f"  rot={math.degrees(rot):+.1f}°"
    if np.isfinite(log_mag):
        label += f"  logM={log_mag:.2f}"
    ax.text(0.02, 0.98, label, transform=ax.transAxes, va="top", ha="left",
            fontsize=8, color="white",
            bbox=dict(boxstyle="round", facecolor="#222", alpha=0.7))


def panel_forest(ax, rows, truth):
    """Forest plot: truth vs estimate ± 2σ for 18 L1 params."""
    labels, vals, sigs = zip(*rows)
    y = np.arange(len(labels))
    truth_v = []
    for lab in labels:
        el, key = lab.split(".", 1)
        truth_v.append(float(truth[el][key]))
    truth_v = np.asarray(truth_v)
    vals = np.asarray(vals)
    sigs = np.asarray(sigs)

    ax.errorbar(vals, y, xerr=2 * sigs, fmt="o", color="#4C78A8",
                ecolor="#72B7B2", elinewidth=1.5, capsize=2, label="fit ± 2σ", markersize=4)
    ax.scatter(truth_v, y, marker="x", color="#E45756", s=28, label="truth (offline)", zorder=3)
    ax.axvline(0, color="#ccc", lw=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("parameter value")
    ax.set_title("L1_3.json vs truth (Seed 3)", fontsize=11)
    ax.legend(fontsize=7, frameon=False, loc="lower right")


def main():
    sub_path = ROOT / "L1_3.json"
    if not sub_path.is_file():
        raise SystemExit(f"missing {sub_path}")
    _, rows = load_submission(sub_path)

    from mlm3.column_oracle import ColumnOracle
    truth = ColumnOracle("L1", 3).truth()

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2), dpi=160,
                             gridspec_kw={"width_ratios": [1.0, 1.1, 1.3]})
    panel_column(axes[0], rows)
    panel_grating(axes[1])
    panel_forest(axes[2], rows, truth)
    fig.suptitle("Challenge 2.4 digital twin — SahanaDil  |  L1 Seed 3 score 0.415",
                 fontsize=12, y=1.02)
    plt.tight_layout()
    out = ROOT / "microscope_digital_twin.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close()
    print("wrote", out)


if __name__ == "__main__":
    main()
