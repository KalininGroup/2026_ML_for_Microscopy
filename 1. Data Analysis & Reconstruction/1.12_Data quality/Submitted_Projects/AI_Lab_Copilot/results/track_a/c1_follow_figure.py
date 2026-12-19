"""Figure for the candidate-1 follow probe: three telling cases, image near the onset plus per-line evidence.

Run from the repo root (after c1_follow_probe.py built its cache):
    F:/Anaconda/envs/microhack/python.exe results/track_a/c1_follow_figure.py
Writes results/track_a/c1_follow_cases.png: a sparse fracture caught at the onset, a sparse damaged scan with no
object crossing the onset (missed), and a clean SimuScan bacteria val scan. Evidence = k6 max zmin (all levels).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from copilot.official import scoring  # noqa: F401  first: sets the DLL folder

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from c1_follow_eval import variants
from copilot.features.build import DATA
from copilot.official import datasets

KEY, THR = "k6 max zmin", 2.68   # threshold: 95 % of clean sparse scans stay below (c1_follow_eval diagnostics)

if __name__ == "__main__":
    a = np.load(DATA / "c1_follow_lines.npz")
    L = json.loads(str(a["labels"]))
    ts = variants(a["tune_sparse"].astype(float))[KEY]
    tested = a["tune_sparse"][:, :, :, 0, 0].max(axis=2)
    labs = L["tune_sparse"]
    caught = next(i for i, l in enumerate(labs) if l["degradation_class"] == 2 and l["pixel_size_nm"] == 1.0
                  and ts[i, l["onset_line"]:l["onset_line"] + 40].max() > THR)
    missed = next(i for i, l in enumerate(labs) if l["degradation_class"] == 4 and l["pixel_size_nm"] == 1.0
                  and tested[i, l["onset_line"]:l["onset_line"] + 20].max() == 0)
    vl = L["val"]
    bact = next(i for i, l in enumerate(vl) if l["degradation_class"] == 0 and l["sample_category"] == "bacteria"
                and l["sample_source"] != "analytic" and l["pixel_size_nm"] == 1.0)
    vs = variants(a["val"].astype(float))[KEY]
    cases = []
    for idx, title in ((caught, "fracture, object crosses onset: caught"), (missed, "debris, no object at onset: missed")):
        lab = labs[idx]
        scan = datasets.generate(datasets.label("tune_sparse", int(L["tune_sparse"][idx]["scan_id"][-5:])))
        cases.append((scan["height_trace"], ts[idx], lab["onset_line"], f"{lab['scan_id']}: {title}"))
    t, r, info = scoring.load_scan(scoring.load_entries("val")[bact])
    cases.append((t, vs[bact], None, f"val {bact} clean SimuScan bacteria"))
    fig, ax = plt.subplots(2, 3, figsize=(15, 9), gridspec_kw={"height_ratios": [3, 1]})
    for j, (img, e, on, title) in enumerate(cases):
        ax[0, j].imshow(img, cmap="afmhot", aspect="auto")
        if on is not None:
            ax[0, j].axhline(on, color="c", lw=0.8)
        ax[0, j].set_title(title, fontsize=9)
        ax[1, j].plot(e, lw=0.7)
        ax[1, j].axhline(THR, color="r", lw=0.8, ls="--")
        if on is not None:
            ax[1, j].axvline(on, color="c", lw=0.8)
        ax[1, j].set_xlim(0, 1024)
        ax[1, j].set_ylim(0, max(10, THR * 2))
        ax[1, j].set_xlabel("line")
    ax[1, 0].set_ylabel("max z of both-side outward step")
    fig.tight_layout()
    fig.savefig(Path(__file__).with_name("c1_follow_cases.png"), dpi=90)
    print("written")
