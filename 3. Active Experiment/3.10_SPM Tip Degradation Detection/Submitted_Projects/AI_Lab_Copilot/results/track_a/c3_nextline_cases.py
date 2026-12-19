"""C3 probe, step 3: figure of telling cases (image + per-line surprise, onset marked).

Run from the repo root (after c3_nextline_signals.py):
    F:/Anaconda/envs/microhack/python.exe results/track_a/c3_nextline_cases.py
Writes results/track_a/c3_nextline_cases.png. Cases: official val grating 5 nm debris, the two clean SimuScan
bacteria val scans, and one damaged tune_sparse scan (blunting on a sparse scene).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from copilot.official import scoring  # first: sets the DLL folder

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from c3_nextline_eval import evidence
from c3_nextline_signals import CACHE, SUBSET

OUT = Path(__file__).resolve().parent / "c3_nextline_cases.png"


def main() -> None:
    from copilot.official import datasets
    a = np.load(CACHE)
    L = json.loads(str(a["labels"]))
    vl = L["val"]
    entries = scoring.load_entries("val")
    cases = [("val", i) for i, lab in enumerate(vl) if lab["degradation_class"] == 4
             and lab["sample_category"] == "grating" and lab["pixel_size_nm"] == 5.0]
    cases += [("val", i) for i, lab in enumerate(vl) if lab["degradation_class"] == 0
              and lab["sample_category"] == "bacteria" and lab["sample_source"] != "analytic"]
    cases += [("tune_sparse", next(i for i, lab in enumerate(L["tune_sparse"]) if lab["degradation_class"] == 1))]
    fig, ax = plt.subplots(2, len(cases), figsize=(4.2 * len(cases), 8), height_ratios=(1.2, 1))
    for j, (name, i) in enumerate(cases):
        lab = L[name][i]
        if name == "val":
            t = scoring.load_scan(entries[i])[0]
        else:
            t = datasets.generate(datasets.label(name, list(SUBSET[name])[i]))["height_trace"]
        t = t - np.median(t, axis=1, keepdims=True)
        lo, hi = np.percentile(t, [1, 99])
        ax[0, j].imshow(t, cmap="afmhot", vmin=lo, vmax=hi, aspect="auto")
        ax[0, j].set_title(f"{name} {i}: class {lab['degradation_class']}, {lab['sample_category']}, "
                           f"{lab['pixel_size_nm']:g} nm/px", fontsize=9)
        X = a[f"{name}_x"][i:i + 1]
        y = np.arange(X.shape[1])
        for kind, c in (("vanish", "C3"), ("chg", "C0"), ("e1s", "C2")):
            ev = evidence(X, kind)[0]
            ev = ev / max(ev[103:].max(), 1e-9)
            ax[1, j].plot(y[103:], ev[103:], c, lw=1.0, marker=".", ms=2, label=f"{kind} (/{evidence(X, kind)[0][103:].max():.2g})")
        on = lab["onset_line"]
        for k in (0, 1):
            if on > 0:
                ax[k, j].axhline(on, color="cyan", lw=0.8) if k == 0 else ax[k, j].axvline(on, color="0.7", lw=3, zorder=0)
        ax[1, j].set_xlabel("line")
        ax[1, j].set_ylabel("evidence / scan max")
        ax[1, j].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT, dpi=90)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
