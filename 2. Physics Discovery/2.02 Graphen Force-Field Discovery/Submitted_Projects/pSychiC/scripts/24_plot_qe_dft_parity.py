"""Step 24: Fresh Quantum ESPRESSO PBE+D3 DFT Parity & Error-Reduction Benchmark Plot.

Evaluates Zero-Shot MACE-MP-0, Fine-Tuned GPU MACE-FT (Epoch 48), and
MatterSim-1M on all converged QE PBE+D3 SCF outputs in qe_roar_dft/outputs/.

Outputs:
  - logs/qe_dft_parity_validation.json
  - figs/fig30_qe_dft_parity_validation.png
  - presentation/figs/fig30_qe_dft_parity_validation.png
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

import matplotlib.pyplot as plt
import numpy as np
from ase.io import read as ase_read
from mace.calculators import MACECalculator, mace_mp
from mattersim.forcefield import MatterSimCalculator

from utils import SEED, configure_mpl, ensure_dirs, save_fig, save_json, set_seed, setup_logger


def collect_converged_qe_outputs(out_dir: Path) -> list[tuple[str, str, object, float, np.ndarray]]:
    records = []
    for p in sorted(out_dir.glob("*.out")):
        if p.name.startswith("slurm_") or p.name.startswith("atom_"):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if ("JOB DONE." not in txt) or ("convergence has been achieved" not in txt):
            continue
        at = ase_read(p, format="espresso-out")
        e_dft = float(at.get_potential_energy())
        f_dft = np.asarray(at.get_forces(), dtype=np.float64)
        stem = p.stem
        if stem.startswith("si5775"):
            group = "si5775"
        elif stem.startswith("sic2_pore"):
            group = "sic2_pore"
        elif stem.startswith("sic3"):
            group = "sic3"
        elif stem.startswith("sic4"):
            group = "sic4"
        elif stem.startswith("sisi_dimer"):
            group = "sisi_dimer"
        else:
            group = "pristine"
        records.append((stem, group, at, e_dft, f_dft))
    return records


def eval_calculator(calc, records: list) -> dict:
    per_group: dict[str, dict] = {}
    f_c_dft, f_c_ml = [], []
    f_si_dft, f_si_ml = [], []
    e_dft_all, e_ml_all = [], []

    group_buckets: dict[str, dict] = {}
    t_start = time.time()
    for stem, grp, at, e_d, f_d in records:
        a = at.copy()
        a.calc = calc
        e_m = float(a.get_potential_energy())
        f_m = np.asarray(a.get_forces(), dtype=np.float64)

        n_at = len(a)
        e_dft_all.append(e_d / n_at)
        e_ml_all.append(e_m / n_at)

        syms = np.array(a.get_chemical_symbols())
        is_si = syms == "Si"
        f_c_dft.append(f_d[~is_si].ravel())
        f_c_ml.append(f_m[~is_si].ravel())
        if np.any(is_si):
            f_si_dft.append(f_d[is_si].ravel())
            f_si_ml.append(f_m[is_si].ravel())

        b = group_buckets.setdefault(grp, {"ed": [], "em": [], "fd": [], "fm": [], "fsd": [], "fsm": [], "n": 0})
        b["n"] += 1
        b["ed"].append(e_d / n_at)
        b["em"].append(e_m / n_at)
        b["fd"].append(f_d.ravel())
        b["fm"].append(f_m.ravel())
        if np.any(is_si):
            b["fsd"].append(f_d[is_si].ravel())
            b["fsm"].append(f_m[is_si].ravel())

    elapsed_ms = (time.time() - t_start) / max(len(records), 1) * 1000.0

    def _stats(fd_list, fm_list, ed_list, em_list, fsd_list, fsm_list):
        fd = np.concatenate(fd_list)
        fm = np.concatenate(fm_list)
        ed = np.asarray(ed_list)
        em = np.asarray(em_list)
        e_rmse = float(np.sqrt(np.mean(((em - em.mean()) - (ed - ed.mean())) ** 2)) * 1000.0)
        f_rmse = float(np.sqrt(np.mean((fm - fd) ** 2)) * 1000.0)
        f_mae = float(np.mean(np.abs(fm - fd)) * 1000.0)
        r2 = float(1.0 - np.sum((fm - fd) ** 2) / max(np.sum((fd - fd.mean()) ** 2), 1e-12))
        si_rmse = float(np.sqrt(np.mean((np.concatenate(fsm_list) - np.concatenate(fsd_list)) ** 2)) * 1000.0) if fsd_list else 0.0
        return {
            "shifted_e_rmse_mev_at": e_rmse,
            "f_rmse_mev_a": f_rmse,
            "f_mae_mev_a": f_mae,
            "f_r2": r2,
            "si_f_rmse_mev_a": si_rmse,
        }

    overall = _stats(
        f_c_dft + f_si_dft, f_c_ml + f_si_ml, e_dft_all, e_ml_all, f_si_dft, f_si_ml
    )
    within_ed_diffs, within_em_diffs = [], []
    for grp, b in group_buckets.items():
        st = _stats(b["fd"], b["fm"], b["ed"], b["em"], b["fsd"], b["fsm"])
        st["n_configs"] = b["n"]
        per_group[grp] = st
        ed_arr = np.asarray(b["ed"])
        em_arr = np.asarray(b["em"])
        within_ed_diffs.append(ed_arr - ed_arr.mean())
        within_em_diffs.append(em_arr - em_arr.mean())
    overall["within_motif_e_rmse_mev_at"] = float(
        np.sqrt(np.mean((np.concatenate(within_em_diffs) - np.concatenate(within_ed_diffs)) ** 2)) * 1000.0
    )

    return {
        "overall": overall,
        "per_group": per_group,
        "ms_per_struct": float(elapsed_ms),
        "arrays": {
            "f_c_dft": np.concatenate(f_c_dft),
            "f_c_ml": np.concatenate(f_c_ml),
            "f_si_dft": np.concatenate(f_si_dft) if f_si_dft else np.array([]),
            "f_si_ml": np.concatenate(f_si_ml) if f_si_ml else np.array([]),
        },
    }


def plot_parity_panel(ax, res: dict, title: str, lim: float) -> None:
    arr = res["arrays"]
    ov = res["overall"]
    ms_s = res["ms_per_struct"]
    ax.plot([-lim, lim], [-lim, lim], "--", color="#1C1917", lw=1.3, zorder=1, label="Ideal $y = x$")
    ax.scatter(
        arr["f_c_dft"], arr["f_c_ml"],
        s=14, alpha=0.45, color="#64748B", edgecolors="none", zorder=2, label="Carbon $F_{x,y,z}$",
    )
    if len(arr["f_si_dft"]) > 0:
        ax.scatter(
            arr["f_si_dft"], arr["f_si_ml"],
            s=52, alpha=0.92, color="#C25E2A", edgecolors="white", linewidths=0.7, zorder=4, label="Silicon $F_{x,y,z}$",
        )

    txt = (
        f"All-Atom F RMSE = {ov['f_rmse_mev_a']:.0f} meV/Å  (MAE {ov['f_mae_mev_a']:.0f})\n"
        f"Si-Atom F RMSE = {ov['si_f_rmse_mev_a']:.0f} meV/Å  |  $R^2$ = {ov['f_r2']:.3f}\n"
        f"Within-Motif E RMSE = {ov['within_motif_e_rmse_mev_at']:.1f} meV/at  |  CPU = {ms_s:.0f} ms"
    )
    ax.text(
        0.04, 0.96, txt, transform=ax.transAxes, va="top", ha="left", fontsize=8.4, fontweight="bold",
        color="#1C1917", bbox=dict(boxstyle="round,pad=0.30", facecolor="#F5F4F2", edgecolor="#E7E5E4", alpha=0.95), zorder=5,
    )
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Fresh QE PBE+D3 Force (eV/Å)", fontsize=10.0)
    ax.set_ylabel("MLIP Predicted Force (eV/Å)", fontsize=10.0)
    ax.set_title(title, fontsize=11.0, fontweight="bold", color="#1C1917", pad=8)
    ax.legend(loc="lower right", fontsize=8.4, frameon=True, facecolor="white", framealpha=0.9)


def main() -> None:
    dirs = ensure_dirs(ROOT_DIR)
    set_seed(SEED)
    configure_mpl()
    logger = setup_logger("24_plot_qe_dft_parity", dirs["logs"] / "24_plot_qe_dft_parity.log")

    pres_figs = ROOT_DIR / "presentation" / "figs"
    pres_figs.mkdir(parents=True, exist_ok=True)

    records = collect_converged_qe_outputs(ROOT_DIR / "qe_roar_dft" / "outputs")
    logger.info("Found %d converged QE DFT slab outputs.", len(records))
    if not records:
        raise SystemExit("No converged QE DFT slab outputs found.")

    t0 = time.time()
    calcs = [
        ("MACE-MP-0 (Zero-Shot)", mace_mp(model="medium", device="cpu", default_dtype="float32")),
        ("GPU MACE-FT (Ep 48)", MACECalculator(model_paths=str(dirs["logs"] / "mace_ckpt" / "si_graphene_multihead_run-42.model"), device="cpu", default_dtype="float32", head="Default")),
        ("MatterSim-1M", MatterSimCalculator(load_path="MatterSim-v1.0.0-1M", device="cpu")),
    ]

    results = {}
    for name, calc in calcs:
        res = eval_calculator(calc, records)
        results[name] = res
        logger.info("%s overall (%.1f ms/struct): %s", name, res["ms_per_struct"], res["overall"])
        for grp, st in res["per_group"].items():
            logger.info("  [%s] %s", grp, st)
    logger.info("Finished evaluation in %.1fs", time.time() - t0)

    # Determine unified parity axis limit across Panels A & B
    all_f = np.concatenate([
        results["MACE-MP-0 (Zero-Shot)"]["arrays"]["f_c_dft"],
        results["MACE-MP-0 (Zero-Shot)"]["arrays"]["f_c_ml"],
        results["MACE-MP-0 (Zero-Shot)"]["arrays"]["f_si_dft"],
        results["MACE-MP-0 (Zero-Shot)"]["arrays"]["f_si_ml"],
        results["GPU MACE-FT (Ep 48)"]["arrays"]["f_c_ml"],
        results["GPU MACE-FT (Ep 48)"]["arrays"]["f_si_ml"],
    ])
    lim = float(np.ceil(np.max(np.abs(all_f)) * 1.08))

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.3))
    plot_parity_panel(axes[0], results["MACE-MP-0 (Zero-Shot)"], "A. Zero-Shot MACE-MP-0 vs. QE DFT", lim)
    plot_parity_panel(axes[1], results["GPU MACE-FT (Ep 48)"], "B. Fine-Tuned GPU MACE-FT vs. QE DFT", lim)

    # Panel C: All-Atom Force RMSE comparison across all 6 motif groups
    ax_c = axes[2]
    motifs_plot = [
        m for m in ("si5775", "sic2_pore", "sic3", "sic4", "sisi_dimer", "pristine")
        if m in results["GPU MACE-FT (Ep 48)"]["per_group"]
    ]
    pretty_m = {
        "si5775": "Si–5775",
        "sic2_pore": "Si–C₂",
        "sic3": "Si–C₃",
        "sic4": "Si–C₄",
        "sisi_dimer": "Si–Si",
        "pristine": "Pristine",
    }

    categories = []
    for m in motifs_plot:
        n_c = results["GPU MACE-FT (Ep 48)"]["per_group"][m]["n_configs"]
        categories.append((m, "f_rmse_mev_a", f"{pretty_m[m]}\n(n={n_c})"))

    x = np.arange(len(categories))
    w = 0.25
    model_styles = [
        ("MACE-MP-0 (Zero-Shot)", "#94A3B8"),
        ("GPU MACE-FT (Ep 48)", "#C25E2A"),
        ("MatterSim-1M", "#0D9488"),
    ]
    max_val = 0.0
    for mi, (mname, col) in enumerate(model_styles):
        vals = [results[mname]["per_group"][m][metric] / 1000.0 for m, metric, _ in categories]
        max_val = max(max_val, max(vals))
        bars = ax_c.bar(x + (mi - 1) * w, vals, width=w, color=col, edgecolor="white", linewidth=0.7, label=mname)
        for bar, v in zip(bars, vals):
            ax_c.text(
                bar.get_x() + bar.get_width() / 2.0, v + 0.04, f"{v:.2f}",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1C1917", rotation=90,
            )

    ax_c.set_xticks(x)
    ax_c.set_xticklabels([lbl for _, _, lbl in categories], fontsize=8.3)
    ax_c.set_ylabel("All-Atom Force RMSE vs. QE DFT (eV/Å)", fontsize=10.0)
    ax_c.set_ylim(0.0, max_val * 1.28)
    ax_c.set_title("C. All-Atom Force Error Across All 6 Motifs", fontsize=11.0, fontweight="bold", color="#1C1917", pad=8)
    ax_c.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    fig.suptitle(
        f"Independent Ab-Initio Validation: MLIPs vs. Fresh Roar Collab QE PBE+D3 DFT ({len(records)} Configs Across 6 Motifs)",
        fontsize=13.0, fontweight="bold", color="#1C1917", y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])

    out_fig = dirs["figs"] / "fig30_qe_dft_parity_validation.png"
    save_fig(fig, out_fig)
    shutil.copy2(out_fig, pres_figs / "fig30_qe_dft_parity_validation.png")

    json_out = {
        "n_converged_configs": len(records),
        "converged_jobs": [r[0] for r in records],
        "models": {
            k: {
                "overall": v["overall"],
                "ms_per_struct": v["ms_per_struct"],
                "per_group": v["per_group"],
            }
            for k, v in results.items()
        },
    }
    save_json(json_out, dirs["logs"] / "qe_dft_parity_validation.json")
    logger.info("Saved %s and logs/qe_dft_parity_validation.json.", out_fig)


if __name__ == "__main__":
    main()
