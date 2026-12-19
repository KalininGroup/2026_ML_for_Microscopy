"""Summarise depth_scan.json files: best depth and depth margin per tomogram, and a figure.

depth margin = best score minus the best score at depths more than `--sep` voxels away from
it (same units as the score; j is in z units of the off-target spread). Positive and large =
one depth clearly wins.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def arr(x):
    return np.array([np.nan if v is None else v for v in x], float)


def peak(z, y, sep):
    if not np.isfinite(y).any():
        return np.nan, np.nan, np.nan
    i = int(np.nanargmax(y))
    far = np.abs(z - z[i]) > sep
    other = np.nanmax(np.where(far, y, np.nan)) if np.isfinite(y[far]).any() else np.nan
    zo = z[int(np.nanargmax(np.where(far, y, -np.inf)))] if np.isfinite(other) else np.nan
    return float(z[i]), float(y[i] - other), float(zo)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scans", nargs="+", required=True, help="dirs with depth_scan.json (name = set)")
    p.add_argument("--sep", type=float, default=8.0)
    p.add_argument("--out", required=True)
    p.add_argument("--figure", default=None)
    a = p.parse_args()
    rows = []
    data = {}
    for d in a.scans:
        s = os.path.basename(d.rstrip("/")).replace("depth_scan_", "")
        data[s] = json.load(open(os.path.join(d, "depth_scan.json")))
        for k, r in data[s].items():
            z = np.array(r["z"])
            for hn, h in r["hyps"].items():
                row = {"set": s, "tomo": k.split("_ts_")[1][:3], "label": r["label"], "hyp": hn,
                       "z_fit": round(h["z_fit"], 1)}
                for q in ("j_ov", "j_pad", "ncc_ov", "ncc_pad"):
                    zp, mg, zo = peak(z, arr(h["curves"][q]), a.sep)
                    row[f"{q}_best_z"], row[f"{q}_margin"], row[f"{q}_runner_z"] = zp, round(mg, 3), zo
                fr = np.array(h["curves"]["frac"])
                row["frac_at_fit"] = round(float(np.interp(h["z_fit"], z, fr)), 2)
                rows.append(row)
    import pandas as pd

    df = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "depth_scan_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    cols = ["set", "tomo", "label", "hyp", "z_fit", "frac_at_fit", "j_ov_best_z", "j_ov_margin", "j_pad_best_z",
            "j_pad_margin", "j_pad_runner_z", "ncc_pad_best_z"]
    print(df[df.hyp == "final"][cols].sort_values(["tomo", "set"]).to_string(index=False))

    if a.figure:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        tomos = sorted({k.split("_ts_")[1][:3] for s in data for k in data[s]})
        col = {"reliable": "#0AAC23", "uncertain": "#FBB315", "unreliable": "#DC3C3D"}
        fig, axs = plt.subplots(3, 5, figsize=(17, 9.5), sharex=True)
        for ax, t in zip(axs.flat, tomos):
            for s, ls in zip(data, ["-", "--", ":"]):
                k = next((k for k in data[s] if k.split("_ts_")[1][:3] == t), None)
                if k is None:
                    continue
                r = data[s][k]
                z = np.array(r["z"])
                h = r["hyps"]["final"]
                ax.plot(z, arr(h["curves"]["j_pad"]), ls, color="#1F2A36", lw=1.4, label=f"{s}: outside counts")
                if s == "isonet":
                    ax.plot(z, arr(h["curves"]["j_ov"]), ls, color="#9AA5B1", lw=1.1, label="isonet: overlap only")
                    fr = np.array(h["curves"]["frac"])
                    ax.axvspan(z[0], z[fr < 0.999].max() if (fr[z < 20] < 0.999).any() else z[0], color="#F2F4F6", zorder=0)
                for hn, hh in r["hyps"].items():
                    ax.axvline(hh["z_fit"], color=col.get(r["label"], "k") if hn == "final" else "#257DE0",
                               lw=1.0, alpha=0.8)
            lab = data["isonet"][next(k for k in data["isonet"] if t in k)]["label"] if "isonet" in data else ""
            ax.set_title(f"ts_{t} ({lab})", fontsize=11, color=col.get(lab, "k"))
            ax.tick_params(labelsize=8)
        for ax in axs.flat[len(tomos):]:
            ax.axis("off")
        axs.flat[0].legend(fontsize=7, loc="lower right")
        for ax in axs[-1]:
            ax.set_xlabel("box centre depth (medium voxels)", fontsize=9)
        for ax in axs[:, 0]:
            ax.set_ylabel("3D score J (z units)", fontsize=9)
        fig.suptitle("Score vs depth with the fitted pose held fixed. Coloured line: fitted depth; blue: other runs' depth. "
                     "Grey band: box partly outside the volume", fontsize=11)
        fig.tight_layout()
        fig.savefig(a.figure, dpi=130)
        print("wrote", a.figure)


if __name__ == "__main__":
    main()
