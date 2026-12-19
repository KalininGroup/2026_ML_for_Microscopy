#!/usr/bin/env python3
"""Evaluate the brass measurement planner on a fixed common retrospective support."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from afmflow.measurement_benchmark import benchmark


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plot(r, out, budget):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), layout="constrained")
    colors = {"combined":"#087d80", "chemistry_only":"#b77a35", "relief_only":"#64748b", "random":"#777777"}
    names = {"combined":"Combined survey score", "chemistry_only":"Chemistry only", "relief_only":"BSD relief only", "random":"Random baseline"}
    for ax, metric, title in zip(axes, ["joint_saved","joint_offset","joint_both"],
                                 ["Saved AFM placement", "Offset AFM placement", "Hit under BOTH placements"]):
        c = r["curve"][r["curve"].endpoint == metric]
        rnd = c[c.policy=="random"]
        ax.fill_between(rnd["budget"].to_numpy(), rnd.q05_hits.to_numpy(), rnd.q95_hits.to_numpy(),
                        color="#b4b4b4", alpha=.28, label="Random 5–95% range")
        for method, group in c.groupby("policy", sort=False):
            style = {"combined":("solid","o",6), "chemistry_only":("solid","s",5),
                     "relief_only":("dotted","x",5), "random":("dashed",None,0)}[method]
            ax.plot(group.budget, group.mean_hits, linestyle=style[0], marker=style[1],
                    color=colors[method], label=names[method], lw=2, ms=style[2],
                    markerfacecolor="none" if method=="combined" else colors[method])
        ax.set(xlabel="Number of equal-sized ROIs", title=title, ylabel="Joint target hits",
               xticks=range(1,budget+1), yticks=range(budget+1), ylim=(-.12,budget+.2))
        ax.grid(alpha=.22)
    handles, labels = axes[-1].get_legend_handles_labels()
    axes[-1].legend(handles, labels, loc="upper left", fontsize=8)
    fig.suptitle("Brass measurement-planning replay | PROVISIONAL registration\nCu-higher EDS signal AND measured AFM relief; matched evaluation support")
    fig.savefig(out, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path, help="Output directory from run_brass_preview.py")
    p.add_argument("--out", required=True, type=Path, help="New output directory")
    p.add_argument("--budget", type=int, default=5)
    p.add_argument("--radius", type=int, default=3)
    p.add_argument("--min-separation", type=int, default=8)
    p.add_argument("--relief-threshold-nm", type=float, default=31.45, help="Exploratory coarse height-range screen in nm, not a roughness measurement")
    p.add_argument("--random-repeats", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    base = a.run
    files = [base/"ml04/ml_features_04.npz", base/"ml04/ml_metadata_04.json",
             base/"afm_on_eds_saved/afm_on_eds_grid.npz",base/"afm_on_eds_saved/afm_on_eds_grid.json",
             base/"afm_on_eds_offset/afm_on_eds_grid.npz",base/"afm_on_eds_offset/afm_on_eds_grid.json"]
    ml = load(files[0])
    meta = json.loads(files[1].read_text())
    saved, offset = load(files[2]), load(files[4])
    if meta["sample"] != "Brass" or meta["axis_order"] != ["y_pixel","x_pixel"]:
        raise ValueError("Expected brass native EDS-grid data")
    regs = [json.loads(files[i].read_text()) for i in [3,5]]
    for g, reg in zip((saved,offset), regs):
        if reg["field"]!="brass" or reg["height_unit"]!="um":
            raise ValueError("Expected brass AFM height in um")
        if "provisional" not in reg["registration_status"].lower():
            raise ValueError("Expected identified provisional registration preview")
        if not np.all(g["coverage"][g["valid"].astype(bool)] >= reg["min_coverage"]-1e-10):
            raise ValueError("Invalid AFM coverage")
    if not np.allclose(regs[0]["afm_offset_um"],[0,0]) or np.allclose(regs[1]["afm_offset_um"],[0,0]):
        raise ValueError("Need distinct saved and proposed AFM registration variants")
    r = benchmark(ml, saved, offset, budget=a.budget, radius=a.radius, min_separation=a.min_separation,
                  relief_threshold_nm=a.relief_threshold_nm, random_repeats=a.random_repeats, seed=a.seed)
    a.out.mkdir(parents=True, exist_ok=False)
    r["summary"].to_csv(a.out/"benchmark_summary.csv",index=False)
    r["curve"].to_csv(a.out/"budget_curve.csv",index=False)
    r["rois"].to_csv(a.out/"selected_rois.csv",index=False)
    np.savez_compressed(a.out/"evaluation_support.npz",common=r["common"],eligible=r["eligible"])
    plot(r,a.out/"measurement_efficiency_preview.png",a.budget)
    manifest = dict(status="RETROSPECTIVE PROVISIONAL; not metrology-certified",
                    budget=a.budget, radius_pixels=a.radius, min_separation_pixels=a.min_separation,
                    common_cells=int(r["common"].sum()), eligible_centers=int(r["eligible"].sum()),
                    random_requested=r["random_requested"], random_completed=r["random_completed"], seed=a.seed,
                    afm_offset_um=regs[1]["afm_offset_um"], stage_unit=meta["stage_unit"],
                    endpoint=dict(min_disk_common_coverage=.8,min_assigned_fraction=.8,min_cu_higher_fraction=.5,
                                  relief_threshold_nm=a.relief_threshold_nm,
                                  relief_definition="p95-p5 of area-averaged AFM height over identical common EDS cells"),
                    limitations=["Fixed known common coverage is retrospective, not a deployment ROI mask.",
                                 "OOF chemistry scores come from the same specimen and globally derived GMM labels.",
                                 "Both EDS and AFM registration remain provisional; AFM evidence not independently reviewed.",
                                 "Cu-higher EDS signal is not calibrated concentration; low-yield or unassigned ROIs cannot count as hits.",
                                 "Relief is coarse-grid height range, not measured high-resolution RMS roughness.",
                                 "Equal-sized ROI count is a measurement-budget proxy, not acquisition time or dose.",
                                 "Random intervals describe simulated selections on one fixed specimen, not uncertainty across samples.",
                                 "No instrument commands, no prospective validation."],
                    input_sha256={str(x):digest(x) for x in files})
    (a.out/"benchmark_manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False))
    result=r["summary"].query("endpoint in ['joint_saved','joint_offset','joint_both']")
    print(f"Common support: {manifest['common_cells']} cells; eligible centers: {manifest['eligible_centers']}")
    print(result.pivot(index="policy",columns="endpoint",values="mean_hits").round(3).to_string())
    print(f"Random baseline: {manifest['random_completed']}/{manifest['random_requested']} completed")
    print("PROVISIONAL; do not claim prospective efficiency or roughness prediction.")
    print("Saved:", a.out)


if __name__ == "__main__":
    main()
