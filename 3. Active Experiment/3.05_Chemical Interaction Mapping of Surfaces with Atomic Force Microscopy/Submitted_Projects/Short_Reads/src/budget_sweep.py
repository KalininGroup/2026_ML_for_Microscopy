"""Matched classical CoPc budget curves. No training data or fitted models."""
import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from matplotlib.figure import Figure
from run_experiment import experiment, ROOT

SIZES = (2, 3, 4, 5, 6, 7)
MODES = ("dynamic", "equilibrium")
REPORT = ROOT / "reports" / "baseline"
DWELL = .05


def config(n, mode):
    grid = [n, n, 8*n]
    return argparse.Namespace(grid=grid, eval_xy=17, dwell=DWELL,
                              budget=math.prod(grid)*DWELL, seed=42,
                              strategy="grid", method="linear", mode=mode)


def run(job):
    return experiment(config(*job))


def summarize(paths):
    """Fail on missing pairs, mixed settings or invalid time accounting."""
    expected = {(n, mode) for n in SIZES for mode in MODES}
    rows = []
    for path in paths:
        data = json.loads((path / "metrics.json").read_text(encoding="utf8"))
        args = data["config"]
        key = args["grid"][0], args["mode"]
        if key not in expected or args != vars(config(*key)):
            raise ValueError(f"Unexpected experiment or duplicate at {path}")
        expected.remove(key)
        samples = math.prod(args["grid"])
        if samples != data["samples"] or not math.isclose(data["dwell_total_s"], samples*DWELL):
            raise ValueError(f"Measurement budget mismatch at {path}")
        row = dict(mode=args["mode"], grid_yxz="x".join(map(str,args["grid"])),
                   samples=samples, dwell_total_s=round(data["dwell_total_s"], 8))
        for field in ("df_Hz", "near_df_Hz", "current_nA", "force_pN", "energy_meV", "forward_Hz"):
            value = data[field]["rmse"]
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {field} at {path}")
            row[field+"_rmse"] = value
        rows.append(row)
    if expected:
        raise ValueError(f"Missing budget/mode pairs: {sorted(expected)}")
    return sorted(rows, key=lambda r: (r["samples"],r["mode"]))


def publish(rows):
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT/"metrics.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    fig = Figure(figsize=(11,7.5), facecolor="white")
    fig.subplots_adjust(left=.085, right=.97, top=.81, bottom=.13, hspace=.48, wspace=.22)
    fig.text(.06,.935,"CoPc on Au(111)   /   Classical sampling baseline",fontsize=19,weight="bold")
    fig.text(.06,.882,"RMSE vs. equilibrium reference   •   50 ms per point   •   17 × 17 profiles, 3,001 heights each",color="#405464")
    panels = [("df_Hz","Frequency shift  (Hz)"), ("near_df_Hz","Frequency shift at Z ≤ 5 Å  (Hz)"),
              ("force_pN","Inferred force  (pN)"), ("energy_meV","Inferred potential energy  (meV)")]
    axes = fig.subplots(2,2).ravel()
    for ax,(field,title) in zip(axes,panels):
        for mode,style,color in zip(MODES,("o-","s--"),("#0b617e","#c14a15")):
            subset = [r for r in rows if r["mode"]==mode]
            ax.plot([r["samples"] for r in subset], [r[field+"_rmse"] for r in subset],
                    style, color=color, label=mode.title(), linewidth=2,
                    markersize=8 if mode=="dynamic" else 5, markerfacecolor="white")
        ax.set_title(title,loc="left",fontweight="bold",fontsize=12)
        ax.set_xscale("log")
        counts = [8*n**3 for n in SIZES]
        ax.set_xticks(counts,labels=[f"{v}\n{v*DWELL:g}s" for v in counts])
        ax.minorticks_off()
        ax.set_ylim(bottom=0)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.25)
        ax.tick_params(axis="x",labelsize=9)
    axes[0].legend(frameon=False)
    fig.text(.06,.035,"X: sample count and dwell time (log scale)     /     Y : X : Z = 1 : 1 : 8     /     One run per marker. Lower is better.",color="#405464")
    fig.savefig(REPORT/"curves.png",dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--from-runs",type=Path,nargs="+",help="Reuse exact matching experiment directories")
    args = parser.parse_args()
    paths = args.from_runs
    if not paths:
        jobs = [(n,m) for m in MODES for n in reversed(SIZES)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            paths = list(pool.map(run,jobs))
    publish(summarize(paths))
    print(REPORT)
