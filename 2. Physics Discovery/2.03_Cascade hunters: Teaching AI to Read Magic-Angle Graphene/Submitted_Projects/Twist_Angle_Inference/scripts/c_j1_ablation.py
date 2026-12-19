"""Task 3 (J1) 2D true-exclusion feature-ablation study for Role C.

Runs D's exact task3_explore.md S5.1(b) masks plus extras across blind real STM
panels (fixed full-map axes vs. refitted axes under D-024 pins) and synthetic
on-grid / off-grid controls. Reports delta_theta, delta_eps, delta_w0w1,
top1_flip, r_star, at_bound, and kept_frac (no max_p across masks).

    ./.venv/bin/python scripts/c_j1_ablation.py
"""
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import cascade_hunters as ch

os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ch.io.data_dir()))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import matplotlib.pyplot as plt
import numpy as np
from cascade_hunters.forward import Grid, LEVELS, PROFILES, make_pseudo, params_for
from cascade_hunters.io import load_theory, theory_index

from ch_team.harness import make_synth_split
from ch_team.inference import CascadeMatcher, NoFitError, canonical_grid


def is_near_hit(pred, truth):
    """Near-hit rule: |dtheta| <= 0.02 deg, |deps| <= 1, exact w0w1."""
    return (
        abs(pred.theta - truth["theta"]) <= 0.02 + 1e-9
        and abs(pred.eps - truth["eps"]) <= 1.0 + 1e-9
        and abs(pred.w0w1 - truth["w0w1"]) < 1e-6
    )

ROOT = Path(__file__).resolve().parents[1]
CSV_OUT = ROOT / "docs" / "c_j1_ablation.csv"
FIG_OUT = ROOT / "figures" / "c_j1_ablation.png"

PANELS = (
    ("wong2020", "fig1c_low_res"),
    ("wong2020", "fig3a"),
    ("oh2021", "fig1c"),
    ("choi2021natphys", "fig4a"),
    ("zhang2026", "fig1b"),
)

# D-024 real-panel refit excludes single-sided filling masks (no particle-hole symmetry anchor).
TWO_SIDED_MASKS = (
    "full",
    "only_E_le_10",
    "only_E_gt_10",
    "hide_phonon_22",
    "hide_pinned_5",
    "hide_resets",
    "hide_far_15",
)
ALL_MASKS = TWO_SIDED_MASKS + ("hole_only", "elec_only")

CSV_FIELDS = (
    "panel",
    "arm",
    "mask",
    "status",
    "kept_frac",
    "theta",
    "eps",
    "w0w1",
    "cascade",
    "delta_theta",
    "delta_eps",
    "delta_w0w1",
    "top1_flip",
    "r_star",
    "at_bound",
    "v_cnp",
    "dv_per_nu",
    "c_nl",
    "de0",
    "gamma_tip",
)


def build_masks():
    """Return {mask_name: (117, 75) bool array} matching D's S5.1(b) + extras."""
    E_grid, nu_grid = canonical_grid()
    E2 = np.abs(E_grid)[:, None]
    nu2 = nu_grid[None, :]
    reset_dist = np.min(np.abs(nu2 - np.arange(-3, 4)[:, None, None]), axis=0)
    full = np.ones((len(E_grid), len(nu_grid)), dtype=bool)
    return {
        "full": full,
        "only_E_le_10": np.broadcast_to(E2 <= 10.0, full.shape).copy(),
        "only_E_gt_10": np.broadcast_to(E2 > 10.0, full.shape).copy(),
        "hide_phonon_22": np.broadcast_to(E2 > 22.0, full.shape).copy(),
        "hide_pinned_5": np.broadcast_to(E2 > 5.0, full.shape).copy(),
        "hide_resets": np.broadcast_to(reset_dist > 0.25, full.shape).copy(),
        "hide_far_15": np.broadcast_to(E2 <= 15.0, full.shape).copy(),
        "hole_only": np.broadcast_to(nu2 <= 0.0, full.shape).copy(),
        "elec_only": np.broadcast_to(nu2 >= 0.0, full.shape).copy(),
    }


def make_truncated_matcher(theta_max=1.06):
    """Return a CascadeMatcher restricted to theta <= theta_max for off-grid controls."""
    m = CascadeMatcher()
    keep_cas = m.thetas <= float(theta_max) + 1e-6
    keep_rows = np.tile(keep_cas, m.n_banks)
    m.index = [r for r, k in zip(m.index, keep_cas) if k]
    m.n_cas = int(keep_cas.sum())
    m.names = [n for n, k in zip(m.names, keep_cas) if k]
    m.thetas = m.thetas[keep_cas]
    m.epsilons = m.epsilons[keep_cas]
    m.w0w1s = m.w0w1s[keep_cas]
    m.T_flat = np.ascontiguousarray(m.T_flat[keep_rows])
    m.T_col_sum = m.T_col_sum[keep_rows]
    m.T_col_sumsq = m.T_col_sumsq[keep_rows]
    return m


def _blind_real_pe(ds, pan):
    e = ch.load_experiment(ds, pan)
    cal = dict(e["panel_meta"]["gate_to_filling"])
    dv_nom = float(cal["V_per_nu"])
    pe = dict(bias=e["bias"], gate=e["gate"], didv=e["didv"], panel_meta={"gate_to_filling": cal})
    pin_kw = dict(dv_rel_tol=0.01, vcnp_tol=0.05 * dv_nom)
    return pe, pin_kw


def run_real_panels(matcher, masks):
    """Run all 9 masks (fixed) and 7 two-sided masks (refit) across 5 blind real panels."""
    rows = []
    for ds, pan in PANELS:
        pid = f"{ds}/{pan}"
        pe, pin_kw = _blind_real_pe(ds, pan)
        refit_pred, base_ax, refit_diag = matcher.infer_diagnostics(pe, **pin_kw)
        fix_pred, _, fix_diag = matcher.infer_diagnostics(pe, **pin_kw, pixel_mask=None, fixed_axes=base_ax)

        for arm in ("fixed", "refit"):
            mask_names = ALL_MASKS if arm == "fixed" else TWO_SIDED_MASKS
            arm_base_pred = fix_pred if arm == "fixed" else refit_pred
            for mname in mask_names:
                pm = None if mname == "full" else masks[mname]
                if mname == "full":
                    pred = arm_base_pred
                    ax = base_ax
                    diag = fix_diag if arm == "fixed" else refit_diag
                    status = "ok"
                else:
                    try:
                        kw = dict(pin_kw, pixel_mask=pm)
                        if arm == "fixed":
                            kw["fixed_axes"] = base_ax
                        pred, ax, diag = matcher.infer_diagnostics(pe, **kw)
                        status = "ok"
                    except NoFitError:
                        rows.append({
                            "panel": pid, "arm": arm, "mask": mname, "status": "no_fit",
                            "kept_frac": f"{float(pm.mean()):.3f}",
                            "theta": "", "eps": "", "w0w1": "", "cascade": "",
                            "delta_theta": "", "delta_eps": "", "delta_w0w1": "",
                            "top1_flip": "", "r_star": "", "at_bound": "",
                            "v_cnp": "", "dv_per_nu": "", "c_nl": "", "de0": "", "gamma_tip": "",
                        })
                        continue

                dth = pred.theta - arm_base_pred.theta
                dep = pred.eps - arm_base_pred.eps
                dw = pred.w0w1 - arm_base_pred.w0w1
                flip = int(pred.cascade != arm_base_pred.cascade)
                at_b = ";".join(diag["at_bound"]) if diag["at_bound"] else "none"
                rows.append({
                    "panel": pid, "arm": arm, "mask": mname, "status": status,
                    "kept_frac": f"{diag['kept_frac']:.3f}",
                    "theta": f"{pred.theta:.2f}", "eps": f"{pred.eps:.0f}",
                    "w0w1": f"{pred.w0w1:.1f}", "cascade": pred.cascade,
                    "delta_theta": f"{dth:+.2f}", "delta_eps": f"{dep:+.0f}",
                    "delta_w0w1": f"{dw:+.1f}", "top1_flip": str(flip),
                    "r_star": f"{diag['r_star']:.4f}", "at_bound": at_b,
                    "v_cnp": f"{ax.v_cnp:.4f}", "dv_per_nu": f"{ax.dv_per_nu:.4f}",
                    "c_nl": f"{ax.c_nl:.4f}", "de0": f"{ax.de0:.4f}",
                    "gamma_tip": f"{ax.gamma_tip:.4f}",
                })
    return rows


_W_MATCHER = None
_W_MASKS = None


def _init_worker(theta_max):
    global _W_MATCHER, _W_MASKS
    _W_MATCHER = CascadeMatcher() if theta_max is None else make_truncated_matcher(theta_max)
    _W_MASKS = build_masks()


def _eval_synth_item(task):
    pid, pe, truth, refit = task
    out = {}
    try:
        refit_pred, base_ax, refit_diag = _W_MATCHER.infer_diagnostics(pe)
        fix_pred, _, fix_diag = _W_MATCHER.infer_diagnostics(pe, pixel_mask=None, fixed_axes=base_ax)
    except NoFitError:
        return None

    for arm in (("fixed", "refit") if refit else ("fixed",)):
        arm_base_pred = fix_pred if arm == "fixed" else refit_pred
        for mname in TWO_SIDED_MASKS:
            pm = None if mname == "full" else _W_MASKS[mname]
            try:
                if mname == "full":
                    pred = arm_base_pred
                    diag = fix_diag if arm == "fixed" else refit_diag
                elif arm == "fixed":
                    pred, _, diag = _W_MATCHER.infer_diagnostics(pe, pixel_mask=pm, fixed_axes=base_ax)
                else:
                    pred, _, diag = _W_MATCHER.infer_diagnostics(pe, pixel_mask=pm)
                hit = is_near_hit(pred, truth)
                exact = (
                    abs(pred.theta - truth["theta"]) < 1e-6
                    and abs(pred.eps - truth["eps"]) < 1e-6
                    and abs(pred.w0w1 - truth["w0w1"]) < 1e-6
                )
                out[(arm, mname)] = (
                    True, hit, exact,
                    abs(pred.theta - truth["theta"]),
                    abs(pred.eps - truth["eps"]),
                    pred.theta - truth["theta"],
                    diag["r_star"],
                    pred.cascade != arm_base_pred.cascade,
                )
            except NoFitError:
                out[(arm, mname)] = (False, False, False, np.nan, np.nan, np.nan, np.nan, False)
    return pid, out


def _make_offgrid_items(n_per_profile=6, seed=6102):
    rng = np.random.default_rng(seed)
    grid = Grid.like("wong2020-low")
    top_rows = [r for r in theory_index() if abs(float(r["theta"]) - 1.10) < 1e-6]
    cas_cache = {r["name"]: (r, load_theory(r["name"])) for r in top_rows}
    scale = LEVELS["hard"]
    tasks = []
    k = 0
    for prof in PROFILES:
        fams = PROFILES[prof]
        for _ in range(n_per_profile):
            r, cas = cas_cache[top_rows[int(rng.integers(len(top_rows)))]["name"]]
            p = params_for(fams, scale, rng, jitter=(0.7, 1.3))
            pe = make_pseudo(cas, p, grid=grid, rng=rng, max_nu_gap=0.151)
            truth = {"theta": float(r["theta"]), "eps": float(r["eps"]), "w0w1": float(r["w0w1"])}
            tasks.append((f"off_{k:03d}", pe, truth, True))
            k += 1
    return tasks


def summarize_synth(title, tasks, theta_max=None, workers=6):
    """Run synthetic control tasks and return {arm: {mask: summary dict}}."""
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(theta_max,)) as ex:
        results = [res for res in ex.map(_eval_synth_item, tasks) if res is not None]

    n = len(results)
    print(f"\n=== {title} (n={n} hard items) ===", flush=True)
    summary = {}
    for arm in ("fixed", "refit"):
        summary[arm] = {}
        print(f"  arm={arm}: mask | ok | near_hit | exact | mean|dth| | mean_r*", flush=True)
        for mname in TWO_SIDED_MASKS:
            vals = [r[1][(arm, mname)] for r in results]
            ok = [v for v in vals if v[0]]
            nh = sum(v[1] for v in ok) / len(ok) if ok else np.nan
            ex_r = sum(v[2] for v in ok) / len(ok) if ok else np.nan
            mdth = float(np.mean([v[3] for v in ok])) if ok else np.nan
            mr = float(np.mean([v[6] for v in ok])) if ok else np.nan
            flips = sum(v[7] for v in ok)
            summary[arm][mname] = dict(ok=len(ok), n=n, near_hit=nh, exact=ex_r, mean_dtheta=mdth, mean_r=mr, flips=flips)
            print(
                f"    {mname:15s} | {len(ok):2d}/{n:2d} | {nh:8.3f} | {ex_r:5.3f} | {mdth:9.4f} | {mr:7.4f} (flips={flips})",
                flush=True,
            )
    return summary


def make_figure(real_rows, on_summary, off_summary):
    """Plot 2-panel J1 summary: real vs synthetic r* across masks, and |delta_theta| (fixed vs refit)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), constrained_layout=True)

    panel_short = {
        "wong2020/fig1c_low_res": "Wong1c",
        "wong2020/fig3a": "Wong3a",
        "oh2021/fig1c": "Oh1c",
        "choi2021natphys/fig4a": "Choi4a",
        "zhang2026/fig1b": "Zhang1b",
    }
    panels = list(panel_short.keys())
    row_idx = {(r["panel"], r["arm"], r["mask"]): r for r in real_rows}

    # Panel A: Correlation r* across masks (real fixed-arm vs synthetic full-map references)
    r_masks = ("full", "only_E_le_10", "only_E_gt_10", "hide_phonon_22", "hide_pinned_5", "hide_resets", "hole_only", "elec_only")
    xa = np.arange(len(r_masks))
    markers = ("o", "s", "^", "D", "v")
    for i, p in enumerate(panels):
        vals = [
            float(row_idx[(p, "fixed", m)]["r_star"]) if row_idx[(p, "fixed", m)]["status"] == "ok" else np.nan
            for m in r_masks
        ]
        ax1.plot(xa, vals, marker=markers[i], lw=1.8, ms=5.5, label=panel_short[p])
    on_r = on_summary["fixed"]["full"]["mean_r"]
    off_r = off_summary["fixed"]["full"]["mean_r"]
    ax1.axhline(on_r, ls="--", color="#222222", lw=1.2, label=f"Synth on-grid full ({on_r:.2f})")
    ax1.axhline(off_r, ls=":", color="#666666", lw=1.3, label=f"Synth off-grid full ({off_r:.2f})")
    ax1.set_ylim(0.0, 1.06)
    ax1.set_xticks(xa)
    ax1.set_xticklabels(r_masks, rotation=24, ha="right", fontsize=9)
    ax1.set_ylabel("Best template correlation r*")
    ax1.set_title("Fit Quality r* Across Masked Regions (fixed axes)")
    ax1.legend(fontsize=7.8, ncol=2, loc="upper left", bbox_to_anchor=(0.01, 0.87), framealpha=0.92)

    # Panel B: Real-panel fixed vs refit |delta_theta| vs each arm's own full-map baseline
    show_masks = ("only_E_le_10", "only_E_gt_10", "hide_phonon_22", "hide_resets", "hole_only", "elec_only")
    xb = np.arange(len(show_masks))
    w = 0.14
    for i, p in enumerate(panels):
        dth_fix = []
        dth_ref = []
        for m in show_masks:
            rf = row_idx.get((p, "fixed", m))
            rr = row_idx.get((p, "refit", m))
            dth_fix.append(abs(float(rf["delta_theta"])) if rf and rf["status"] == "ok" else np.nan)
            dth_ref.append(abs(float(rr["delta_theta"])) if rr and rr["status"] == "ok" else np.nan)
        off = (i - 2.0) * w
        lbl = panel_short[p]
        ax2.bar(xb + off, dth_fix, width=w * 0.9, label=f"{lbl} (fixed)", alpha=0.88)
        valid_r = [j for j, v in enumerate(dth_ref) if np.isfinite(v)]
        if valid_r:
            ax2.scatter(xb[valid_r] + off, [dth_ref[j] for j in valid_r], marker="D", s=26, color="black", zorder=5,
                        label="refit (D-024)" if i == 0 else None)
    ax2.axhline(0.02, ls="--", color="gray", lw=1.0, label="0.02 deg grid step")
    ax2.set_ylim(0.0, 0.125)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(show_masks, rotation=24, ha="right", fontsize=9)
    ax2.set_ylabel("|delta_theta| vs. arm full baseline [deg]")
    ax2.set_title("Real Panels: Feature Ablation (bars=fixed, ◆=refit)")
    ax2.legend(fontsize=7.6, ncol=2, loc="upper right", framealpha=0.92)

    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT, dpi=160)
    plt.close(fig)


def main():
    masks = build_masks()
    matcher = CascadeMatcher()
    real_rows = run_real_panels(matcher, masks)

    CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV_OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(real_rows)
    print(f"Wrote {len(real_rows)} real-panel rows to {CSV_OUT}")

    print("\n=== Real-panel J1 ablation (no max_p; full baseline + feature masks) ===")
    for p_ds, p_name in PANELS:
        pid = f"{p_ds}/{p_name}"
        print(f"\n[{pid}]")
        print("  arm   | mask            | status | kept  | th/eps/w     | d_th  d_ep flip | r*     | at_bound")
        for r in real_rows:
            if r["panel"] != pid:
                continue
            tew = f"{r['theta']}/{r['eps']}/{r['w0w1']}" if r["status"] == "ok" else "no_fit"
            print(
                f"  {r['arm']:5s} | {r['mask']:15s} | {r['status']:6s} | {r['kept_frac']:5s} | "
                f"{tew:12s} | {r['delta_theta']:5s} {r['delta_eps']:4s} {r['top1_flip']:4s} | "
                f"{r['r_star']:6s} | {r['at_bound']}"
            )

    items_on, ans_on = make_synth_split(seed=6101, levels=("hard",), n_per_cell=8)
    on_tasks = [(pid, items_on[pid], ans_on[pid], True) for pid in sorted(items_on)]
    on_summary = summarize_synth("On-grid synthetic hard control (seed=6101)", on_tasks, theta_max=None)

    off_tasks = _make_offgrid_items(n_per_profile=6, seed=6102)
    off_summary = summarize_synth(
        "Off-grid synthetic control (true theta=1.10, bank<=1.06, seed=6102)",
        off_tasks, theta_max=1.06,
    )

    make_figure(real_rows, on_summary, off_summary)
    print(f"\nSaved figure to {FIG_OUT}")


if __name__ == "__main__":
    main()
