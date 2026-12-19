"""Task 3 (J1) Strained vs. Unstrained QMC feature-ablation across real STM panels.

Compares Crippa QMC cascade_plot_2 (0% strain, 11.6 K, theta=1.05, eps=6, w0/w1=0.8)
and cascade_plot_3 (0.15% strained + relaxed, 11.6 K) against blind real panels
using true-exclusion 2D pixel masks, both at fixed full-map pinned IPT axes and
under independent D-024 refitted QMC axes.

    ./.venv/bin/python scripts/c_qmc_strain_j1.py
"""
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import cascade_hunters as ch

os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ch.io.data_dir()))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import matplotlib.pyplot as plt
import numpy as np
from cascade_hunters.io import TheoryCascade, data_dir

from ch_team.inference import (
    CascadeMatcher,
    NoFitError,
    _preprocess_didv,
    canonical_grid,
)

ROOT = Path(__file__).resolve().parents[1]
CSV_OUT = ROOT / "docs" / "c_qmc_strain_j1.csv"
FIG_OUT = ROOT / "figures" / "c_qmc_strain_j1.png"

PANELS = (
    ("wong2020", "fig1c_low_res"),
    ("wong2020", "fig3a"),
    ("oh2021", "fig1c"),
    ("choi2021natphys", "fig4a"),
    ("zhang2026", "fig1b"),
)

FIXED_MASKS = (
    "full",
    "common_40mV",
    "only_E_le_10",
    "only_E_gt_10",
    "hide_phonon_22",
    "hide_pinned_5",
    "hide_resets",
)
REFIT_MASKS = (
    "full",
    "common_40mV",
    "only_E_le_10",
    "only_E_gt_10",
    "hide_phonon_22",
)


def load_qmc_cascade(rel_path, name, strain_label):
    """Load a three-column (occ=nu+12, w_meV, A) QMC aw_tot.dat into TheoryCascade."""
    arr = np.loadtxt(Path(data_dir()) / rel_path, dtype=float)
    order = np.lexsort((arr[:, 1], arr[:, 0]))
    arr = arr[order]
    n_nu = len(np.unique(arr[:, 0]))
    n_w = len(np.unique(arr[:, 1]))
    if n_nu * n_w != len(arr):
        raise ValueError(f"{rel_path}: non-rectangular grid ({n_nu} x {n_w} != {len(arr)})")
    nu = arr[::n_w, 0] - 12.0
    w = arr[:n_w, 1]
    if not (np.all(np.diff(nu) > 0) and np.all(np.diff(w) > 0)):
        raise ValueError(f"{rel_path}: non-monotonic axes after sort")
    A = np.nan_to_num(arr[:, 2].reshape(n_nu, n_w), nan=0.0)
    meta = dict(name=name, solver="qmc", T=11.6, strain=strain_label)
    cas = TheoryCascade(w=w, nu=nu, Af=A, Ac=np.zeros_like(A), meta=meta)
    meta_row = {"name": name, "theta": 1.05, "eps": 6.0, "w0w1": 0.8}
    return meta_row, cas


def build_masks():
    E_grid, nu_grid = canonical_grid()
    E2 = np.abs(E_grid)[:, None]
    nu2 = nu_grid[None, :]
    reset_dist = np.min(np.abs(nu2 - np.arange(-3, 4)[:, None, None]), axis=0)
    full = np.ones((len(E_grid), len(nu_grid)), dtype=bool)
    return {
        "full": full,
        "common_40mV": np.broadcast_to(E2 <= 40.0, full.shape).copy(),
        "only_E_le_10": np.broadcast_to(E2 <= 10.0, full.shape).copy(),
        "only_E_gt_10": np.broadcast_to(E2 > 10.0, full.shape).copy(),
        "hide_phonon_22": np.broadcast_to(E2 > 22.0, full.shape).copy(),
        "hide_pinned_5": np.broadcast_to(E2 > 5.0, full.shape).copy(),
        "hide_resets": np.broadcast_to(reset_dist > 0.25, full.shape).copy(),
    }


def _blind_real_pe(ds, pan):
    e = ch.load_experiment(ds, pan)
    cal = dict(e["panel_meta"]["gate_to_filling"])
    dv_nom = float(cal["V_per_nu"])
    pe = dict(bias=e["bias"], gate=e["gate"], didv=e["didv"], panel_meta={"gate_to_filling": cal})
    pin_kw = dict(dv_rel_tol=0.01, vcnp_tol=0.05 * dv_nom)
    return pe, pin_kw


def run():
    qmc_un = load_qmc_cascade("theory/qmc/cascade_plot_2/aw_tot.dat", "qmc_unstrained", "0%")
    qmc_st = load_qmc_cascade("theory/qmc/cascade_plot_3/aw_tot.dat", "qmc_strained_015", "0.15%_relaxed")

    m_ipt = CascadeMatcher()
    m_qmc_pair = CascadeMatcher(extra_cascades=[qmc_un, qmc_st], base_library=False)
    m_qmc_un = CascadeMatcher(extra_cascades=[qmc_un], base_library=False)
    m_qmc_st = CascadeMatcher(extra_cascades=[qmc_st], base_library=False)
    masks = build_masks()

    rows = []
    for ds, pan in PANELS:
        pid = f"{ds}/{pan}"
        pe, pin_kw = _blind_real_pe(ds, pan)
        _, ipt_ax, _ = m_ipt.infer_diagnostics(pe, **pin_kw)
        ipt_alpha = np.array([ipt_ax.v_cnp, ipt_ax.dv_per_nu, ipt_ax.c_nl, ipt_ax.de0, ipt_ax.gamma_tip])

        X, bias = _preprocess_didv(pe["didv"], pe["bias"])
        gate = np.asarray(pe["gate"], dtype=float)
        if gate[1] < gate[0]:
            gate = gate[::-1]
            X = X[:, ::-1]
        min_cols = m_ipt._nominal_axis_config(pe, gate, **pin_kw)[6]

        # Arm 1: fixed full-map pinned IPT axes (apples-to-apples pixel & axis comparison)
        for mname in FIXED_MASKS:
            pm = None if mname == "full" else masks[mname]
            kept = 1.0 if pm is None else float(pm.mean())
            try:
                corrs_qmc, _, _ = m_qmc_pair._eval_alpha(X, bias, gate, ipt_alpha, min_cols=min_cols, pixel_mask=pm)
                ipt_pred, _, ipt_diag = m_ipt.infer_diagnostics(pe, **pin_kw, pixel_mask=pm, fixed_axes=ipt_ax)
                if corrs_qmc is None:
                    raise NoFitError("qmc eval returned None")
                r_un = float(corrs_qmc[:, 0].max())
                r_st = float(corrs_qmc[:, 1].max())
                r_ipt = float(ipt_diag["r_star"])
                rows.append({
                    "panel": pid, "arm": "fixed_ipt_axes", "mask": mname, "status": "ok",
                    "kept_frac": f"{kept:.3f}",
                    "r_unstrained": f"{r_un:.4f}", "r_strained": f"{r_st:.4f}",
                    "delta_r_strain": f"{r_st - r_un:+.4f}",
                    "r_best_ipt": f"{r_ipt:.4f}",
                    "best_ipt_cascade": ipt_pred.cascade,
                })
            except NoFitError:
                rows.append({
                    "panel": pid, "arm": "fixed_ipt_axes", "mask": mname, "status": "no_fit",
                    "kept_frac": f"{kept:.3f}",
                    "r_unstrained": "", "r_strained": "", "delta_r_strain": "",
                    "r_best_ipt": "", "best_ipt_cascade": "",
                })

        # Arm 2: independent D-024 pinned refit for unstrained QMC vs strained QMC separately
        for mname in REFIT_MASKS:
            pm = None if mname == "full" else masks[mname]
            kept = 1.0 if pm is None else float(pm.mean())
            try:
                _, _, d_un = m_qmc_un.infer_diagnostics(pe, **pin_kw, pixel_mask=pm)
                _, _, d_st = m_qmc_st.infer_diagnostics(pe, **pin_kw, pixel_mask=pm)
                ipt_pred_r, _, d_ipt_r = m_ipt.infer_diagnostics(pe, **pin_kw, pixel_mask=pm)
                r_un = float(d_un["r_star"])
                r_st = float(d_st["r_star"])
                rows.append({
                    "panel": pid, "arm": "refit_qmc_axes", "mask": mname, "status": "ok",
                    "kept_frac": f"{kept:.3f}",
                    "r_unstrained": f"{r_un:.4f}", "r_strained": f"{r_st:.4f}",
                    "delta_r_strain": f"{r_st - r_un:+.4f}",
                    "r_best_ipt": f"{float(d_ipt_r['r_star']):.4f}",
                    "best_ipt_cascade": ipt_pred_r.cascade,
                })
            except NoFitError:
                rows.append({
                    "panel": pid, "arm": "refit_qmc_axes", "mask": mname, "status": "no_fit",
                    "kept_frac": f"{kept:.3f}",
                    "r_unstrained": "", "r_strained": "", "delta_r_strain": "",
                    "r_best_ipt": "", "best_ipt_cascade": "",
                })

    CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with open(CSV_OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {CSV_OUT}")

    for arm in ("fixed_ipt_axes", "refit_qmc_axes"):
        print(f"\n=== Strained (0.15%) vs Unstrained QMC [{arm}] ===")
        print("  panel                 | mask            | r_unstr | r_strain | d_r_stn | r_ipt")
        for r in rows:
            if r["arm"] != arm:
                continue
            print(
                f"  {r['panel']:21s} | {r['mask']:15s} | {r['r_unstrained']:7s} | "
                f"{r['r_strained']:8s} | {r['delta_r_strain']:7s} | {r['r_best_ipt']}"
            )

    make_figure(rows)
    print(f"\nSaved figure to {FIG_OUT}")


def make_figure(rows):
    """Plot 2-panel QMC strain J1 summary: r* comparison (fixed_ipt_axes) & delta_r* across masks."""
    panel_short = {
        "wong2020/fig1c_low_res": "Wong1c",
        "wong2020/fig3a": "Wong3a",
        "oh2021/fig1c": "Oh1c",
        "choi2021natphys/fig4a": "Choi4a",
        "zhang2026/fig1b": "Zhang1b",
    }
    panels = list(panel_short.keys())
    idx = {(r["panel"], r["arm"], r["mask"]): r for r in rows}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1), constrained_layout=True)

    # Panel A: full vs only_E_gt_10 correlation (r_unstrained, r_strained, r_best_ipt) under fixed_ipt_axes
    x = np.arange(len(panels))
    w = 0.25
    r_un_full = [float(idx[(p, "fixed_ipt_axes", "full")]["r_unstrained"]) for p in panels]
    r_st_full = [float(idx[(p, "fixed_ipt_axes", "full")]["r_strained"]) for p in panels]
    r_ip_full = [float(idx[(p, "fixed_ipt_axes", "full")]["r_best_ipt"]) for p in panels]
    r_un_gt10 = [float(idx[(p, "fixed_ipt_axes", "only_E_gt_10")]["r_unstrained"]) for p in panels]
    r_st_gt10 = [float(idx[(p, "fixed_ipt_axes", "only_E_gt_10")]["r_strained"]) for p in panels]

    ax1.bar(x - w, r_un_full, width=w * 0.9, label="QMC unstrained (full)", color="#7f7f7f", alpha=0.85)
    ax1.bar(x, r_st_full, width=w * 0.9, label="QMC 0.15% strain (full)", color="#d62728", alpha=0.88)
    ax1.bar(x + w, r_ip_full, width=w * 0.9, label="Best IPT grid (full)", color="#1f77b4", alpha=0.85)
    ax1.scatter(x - w, r_un_gt10, marker="o", s=34, color="black", zorder=5, label="|E| > 10 meV (unstr.)")
    ax1.scatter(x, r_st_gt10, marker="^", s=40, color="#6b0000", zorder=5, label="|E| > 10 meV (strained)")
    ax1.axhline(0.0, color="black", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([panel_short[p] for p in panels], fontsize=9.5)
    ax1.set_ylabel("Template correlation r* (fixed pinned IPT axes)")
    ax1.set_title("QMC (0% vs 0.15% Strain) vs Best IPT Grid")
    ax1.legend(fontsize=7.8, loc="upper left", ncol=2, framealpha=0.92)
    ax1.set_ylim(-0.08, 0.72)

    # Panel B: Strain advantage (r_strained - r_unstrained) across masks (fixed_ipt_axes bars, refit_qmc diamonds)
    show_masks = ("full", "common_40mV", "only_E_le_10", "only_E_gt_10", "hide_phonon_22", "hide_resets")
    xb = np.arange(len(show_masks))
    wb = 0.14
    for i, p in enumerate(panels):
        d_fix = [float(idx[(p, "fixed_ipt_axes", m)]["delta_r_strain"]) for m in show_masks]
        off = (i - 2.0) * wb
        ax2.bar(xb + off, d_fix, width=wb * 0.9, label=f"{panel_short[p]} (fixed IPT ax)", alpha=0.88)
        ref_x, ref_y = [], []
        for j, m in enumerate(show_masks):
            rr = idx.get((p, "refit_qmc_axes", m))
            if rr and rr["status"] == "ok":
                ref_x.append(xb[j] + off)
                ref_y.append(float(rr["delta_r_strain"]))
        if ref_x:
            ax2.scatter(ref_x, ref_y, marker="D", s=24, color="black", zorder=5,
                        label="refit QMC axes (D-024)" if i == 0 else None)
    ax2.axhline(0.0, color="black", lw=0.9)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(show_masks, rotation=22, ha="right", fontsize=9)
    ax2.set_ylabel("delta_r* = r*(0.15% strain) - r*(0% strain)")
    ax2.set_title("Where Strain Advantage Lives Across Spectral Regions")
    ax2.legend(fontsize=7.5, ncol=2, loc="lower left", framealpha=0.92)

    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    run()
