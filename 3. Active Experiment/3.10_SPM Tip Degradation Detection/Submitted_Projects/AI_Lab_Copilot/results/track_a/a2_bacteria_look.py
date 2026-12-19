"""A2 diagnosis: why do clean non-analytic official scans (SimuScan bacteria above all) score like damage?

Run from the repo root: python results/track_a/a2_bacteria_look.py
Per scan: where p_deg rises, and which temporal features carry the tree score there (each feature replaced by
the median of our clean scans of the same pixel size; the drop of the score is its share). One PNG per scan.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from copilot.official import scoring  # first: sets the DLL folder
from copilot.detect import tip_event as te
from copilot.features.build import load
from copilot.features.lines import measure_scan

OUT = Path(__file__).parent
TAU = 0.894


def reference(model: dict) -> dict[float, np.ndarray]:
    """Temporal features of our clean scans (clean_calib 500..999), every 16th line, per pixel size."""
    Fc, _, labc = load("clean_calib")
    rows: dict[float, list] = {}
    for i in range(500, 1000):
        px = float(labc[i]["pixel_size_nm"])
        rows.setdefault(px, []).append(te.temporal_scan(Fc[i], px)[te.FIRST_LINE::16])
    return {px: np.concatenate(r).astype(np.float64) for px, r in rows.items()}


def look(entry: dict, model: dict, ref: dict[float, np.ndarray]) -> None:
    lab = entry["labels"]
    trace, retrace, info = scoring.load_scan(entry)
    px = float(info["pixel_size_nm"])
    X = te.temporal_scan(measure_scan(trace, retrace, px).astype(np.float32), px).astype(np.float64)
    score = te.predict(X, model["det"])[:, 0]
    p = te.accumulate(score, X[:, 3] > 0, model["smooth"])
    cross = {t: int(np.argmax(p >= t)) if p[-1] >= t else -1 for t in (0.5, TAU, 0.99)}
    y = cross[TAU] if cross[TAU] >= 0 else int(np.argmax(score[te.FIRST_LINE:])) + te.FIRST_LINE
    name = f"{lab['split']} {lab['scan_id']} {lab['sample_source']}/{lab['sample_category']} {px:g} nm/px"
    print(f"\n{name}: relief {np.ptp(trace):.1f} nm, informative lines {X[-1, 2]:.0f} of {X.shape[0]}, "
          f"final p_deg {p[-1]:.4f}; reaches 0.5 / {TAU} / 0.99 at line {cross[0.5]} / {cross[TAU]} / {cross[0.99]}")
    print(f"  lines with score > 0 (p > 0.5): {(score[te.FIRST_LINE:] > 0).mean():.2f} of the scan; "
          f"score at line {y}: {score[y]:.2f}")
    med = np.median(ref[px], axis=0)
    share = np.empty(X.shape[1])
    for j in range(X.shape[1]):
        x = X[y:y + 1].copy()
        x[0, j] = med[j]
        share[j] = score[y] - te.predict(x, model["det"])[0, 0]
    for j in np.argsort(-share)[:8]:
        pct = (ref[px][:, j] < X[y, j]).mean() * 100
        print(f"  {te.NAMES[j]:>22}: score share {share[j]:+.2f}, value {X[y, j]:.3g}, "
              f"our clean median {med[j]:.3g}, percentile {pct:.0f}")
    fig, ax = plt.subplots(1, 3, figsize=(15, 5), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    ax[0].imshow(trace - np.median(trace, axis=1, keepdims=True), cmap="afmhot", aspect="auto")
    for t, c in ((0.5, "cyan"), (TAU, "lime")):
        if cross[t] >= 0:
            ax[0].axhline(cross[t], color=c, lw=1)
    ax[0].set_title(name, fontsize=8)
    lines = np.arange(X.shape[0])
    ax[1].plot(p, lines, label="p_deg")
    ax[1].plot(1 / (1 + np.exp(-score)), lines, lw=0.5, alpha=0.6, label="per line")
    ax[1].plot(X[:, 3] * 0.05, lines, lw=0.5, color="k", label="informative")
    ax[1].axvline(TAU, color="lime", lw=1)
    ax[1].legend(fontsize=7)
    top = np.argsort(-share)[:4]
    for j in top:
        ax[2].plot(X[:, j], lines, lw=0.8, label=te.NAMES[j])
    ax[2].legend(fontsize=7)
    for a in ax[1:]:
        a.set_ylim(X.shape[0], 0)
    fig.tight_layout()
    fig.savefig(OUT / f"a2_look_{lab['scan_id']}.png", dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    model = te.load_model()
    ref = reference(model)
    entries = [e for s in ("val", "train") for e in scoring.load_entries(s)
               if e["labels"]["degradation_class"] == 0
               and (e["labels"]["sample_source"] != "analytic" or e["labels"]["sample_category"] == "bacteria")]
    for e in entries:
        look(e, model, ref)
