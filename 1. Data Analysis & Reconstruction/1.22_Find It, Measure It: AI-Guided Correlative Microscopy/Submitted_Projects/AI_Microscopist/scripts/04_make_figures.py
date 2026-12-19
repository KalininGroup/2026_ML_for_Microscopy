"""Submission figures + quantitative summary (no API calls).

For each sample writes to outputs/figures/:
  <sample>_1_registered_panel.png   registered multi-channel panel (shared world um)
  <sample>_2_bsd_vs_afm_residual.png BSD-vs-AFM residual / uncertainty map (or attribution evidence if no BSD/AFM pair)
  <sample>_3_agent_boxes.png        agent-selected measurement boxes on the survey (latest agent run, prefers opus)
and outputs/figures/summary_table.md / summary.json with per-sample metrics and agent token spend.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import correlative_engine as ce  # noqa: E402
import agent_microscopist as am  # noqa: E402

FIG = ce.OUT_ROOT / "figures"


def latest_run(sample):
    runs = [r for r in am.RUNS_ROOT.glob(f"{sample}_*") if "_blind" not in r.name and "_query" not in r.name
            and (r / "trace.json").exists()]
    runs.sort(key=lambda r: ("opus" in r.name, r.stat().st_mtime))
    return runs[-1] if runs else None


def task3_figure(tb, out):
    """Query-steered vs default brass plan on the EDS phase map (Task 3 demo verification)."""
    import numpy as np
    q = sorted(am.RUNS_ROOT.glob("brass_*_query*"), key=lambda r: r.stat().st_mtime)
    d = latest_run("brass")
    if not q or not d or not (q[-1] / "plan.json").exists():
        return None
    q = q[-1]
    fa = tb.analysis("brass", "main")
    g, M = fa.grid, fa.maps
    plt = ce._plt()
    from matplotlib.colors import ListedColormap
    trq = json.loads((q / "trace.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.2), layout="constrained")
    phase = np.where(np.isfinite(M["eds_phase_zn_rich"]), M["eds_phase_zn_rich"], np.nan)
    afm = M.get("afm_h")
    stats_rows = []
    for ax, run, title in ((axes[0], d, "default plan (no query)"),
                           (axes[1], q, f"query-steered plan: \"{trq.get('query')}\"")):
        ax.imshow(phase, extent=g.extent, cmap=ListedColormap(["#d8892b", "#5b7fb0"]), vmin=0, vmax=1, alpha=0.75,
                  interpolation="nearest")
        if afm is not None:
            lev = [-0.05, 0.03]
            ax.contour(g.xs, g.ys, np.nan_to_num(afm, nan=0.0), levels=lev, colors=["black", "white"], linewidths=0.8)
        plan = json.loads((run / "plan.json").read_text())
        for r in plan["recommendations"]:
            if r.get("field") != "main":
                continue
            h = r["fov_um"] / 2
            col = am.MODALITY_COLOR[r["modality"]]
            am._rect(ax, [r["x_um"] - h, r["x_um"] + h, r["y_um"] - h, r["y_um"] + h], col, lw=2.2,
                     label=f"#{r['rank']}", fs=9)
            m = (np.abs(g.xs[None, :] - r["x_um"]) <= h) & (np.abs(g.ys[:, None] - r["y_um"]) <= h)
            stats_rows.append((run.name, r["rank"], r["modality"], float(np.nanmean(phase[m]))))
        ax.set_xlim(g.bounds[0], g.bounds[1]); ax.set_ylim(g.bounds[3], g.bounds[2])
        ax.set_title(title, fontsize=10, wrap=True)
        ax.set_xlabel("x (um)"); ax.set_ylabel("y (um)")
    import matplotlib.patches as mp
    import matplotlib.lines as ml
    hs = [mp.Patch(color="#d8892b", label="Cu-rich (EDS Zn fraction below Otsu split)"),
          mp.Patch(color="#5b7fb0", label="Zn-rich"),
          ml.Line2D([], [], color="black", label="AFM < -50 nm (pit)"), ml.Line2D([], [], color="white",
                                                                              label="AFM > +30 nm (protrusion)")] + \
         [ml.Line2D([], [], color=c, lw=2, label=k) for k, c in am.MODALITY_COLOR.items()]
    fig.legend(handles=hs, loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Task 3: natural-language steering on brass (boxes on the EDS phase map)", fontsize=12)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return [{"run": n, "rank": k, "modality": m, "zn_rich_fraction_in_box": round(v, 3)} for n, k, m, v in stats_rows]


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    tb = ce.CorrelativeToolbox(verbose=True)
    rows, summary = [], {}
    for sample, cfg in am.SAMPLES.items():
        tmp = FIG / f"_work_{sample}"
        sess = am.MicroscopistSession(sample, tmp, toolbox=tb, verbose=True)
        fa = sess.fa()
        fld = fa.field
        chans = [c for c in ("se", "bsd_sum", "bsd_sfs_height", "afm_trace", "fire_stiffness", "eds_Zn", "eds_Cu",
                             "eds_Nb", "eds_Sn", "eds_Ta") if c in fld.channels]
        maps = [m for m in ("bsd_h", "bsd_comp_z", "attribution") if m in fa.maps]
        ce.render_channels(fa, (chans + maps)[:12], FIG / f"{sample}_1_registered_panel.png", ncols=4, show_rois=False,
                           title=f"{sample}/{cfg['primary']}: channels registered into shared world coordinates (um)")
        rep = sess.compare_bsd_vs_afm_residuals(sample)
        shutil.copy(rep["images"][0], FIG / f"{sample}_2_bsd_vs_afm_residual.png")
        t = rep["text"]
        run = latest_run(sample)
        agent = {}
        if run:
            tr = json.loads((run / "trace.json").read_text())
            if (run / "overlay.png").exists():
                shutil.copy(run / "overlay.png", FIG / f"{sample}_3_agent_boxes.png")
            plan = tr.get("plan") or {}
            agent = {"run": str(run.relative_to(ROOT)), "model": tr["model"], "turns": len(tr["turns"]),
                     "tool_calls": len(tr["tool_sequence"]),
                     "inspections": tr["tool_sequence"].count("inspect_roi_crop"),
                     "n_recommendations": len(plan.get("recommendations", [])),
                     "modalities": [r["modality"] for r in plan.get("recommendations", [])],
                     "tokens": tr["usage_total"], "cost_usd": tr["estimated_cost_usd"]}
        regs = {g: {"accepted": v.get("accepted"), "sigma_um": v.get("sigma_um"), "z": v.get("peak_z")}
                for g, v in (fld.registration or {}).items()}
        summary[sample] = {"field": cfg["primary"], "registration": regs, "bsd_vs_afm": t if t.get("available") else
                           {"available": False, "reason": t.get("reason")}, "n_engine_rois": len(fa.rois), "agent": agent}
        bh = t.get("bsd_height_vs_afm") or {}
        sfs = t.get("instrument_sfs_height_vs_afm") or {}
        acc = sum(1 for v in regs.values() if v["accepted"])
        rows.append(f"| {sample} | {acc}/{len(regs)} | {bh.get('r2', 'n/a')} | {bh.get('rmse_nm', 'n/a')} | "
                    f"{sfs.get('r2', 'n/a')} | {t.get('afm_noise_floor_trace_vs_retrace_nm', 'n/a')} | "
                    f"{t.get('fraction_of_overlap_misread_composition', 'n/a')} | {len(fa.rois)} | "
                    f"{agent.get('inspections', '-')} | {agent.get('n_recommendations', '-')} | "
                    f"{'$%.2f' % agent['cost_usd'] if agent else '-'} |")
        shutil.rmtree(tmp, ignore_errors=True)
    t3 = task3_figure(tb, FIG / "brass_5_task3_query.png")
    if t3:
        summary["task3_query_demo"] = t3
    hdr = ["| sample | registrations accepted | BSD-height R² vs AFM | RMSE (nm) | instrument SfS R² | AFM noise (nm) | "
           "overlap misread as relief | engine ROIs | agent crops | agent recs | agent cost |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    (FIG / "summary_table.md").write_text("\n".join(hdr + rows) + "\n")
    (FIG / "summary.json").write_text(ce.rel_paths(json.dumps(summary, indent=1, default=ce.json_default)))
    print("\n".join(hdr + rows))


if __name__ == "__main__":
    main()
