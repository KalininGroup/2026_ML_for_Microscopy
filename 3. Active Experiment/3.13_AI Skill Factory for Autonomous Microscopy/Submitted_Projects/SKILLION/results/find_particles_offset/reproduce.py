"""Reproduces the find_particles numbers from the saved bench (no twin, no LLM needed): raw F1 as the official check
computes it, then F1 once the twin's hidden stage offset is removed. The offset is estimated FROM THE GROUND TRUTH,
which only the evaluation side may read: this is why the correction cannot live inside the skill.

Usage (from factory_workflow/, with MLM3_Challenges + EDMORE installed next to the repo):
    python ../results/find_particles_offset/reproduce.py candidates/find_particles_v3/bench_1000-1009.json
Writes results/find_particles_offset/table.md and figure.png next to this script."""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from skillfactory import config, evaluator  # noqa: E402

sys.path.insert(0, str(config.MLM3))
with contextlib.redirect_stdout(io.StringIO()):
    from mlm3 import skills  # noqa: E402

OUT = Path(__file__).resolve().parent
SAMPLE = "MgO_Au_ZnO_powder"


def wanted(cx, cy, p, lo, hi):
    allp = skills._particles(SAMPLE, cx - 4500, cy - 4500, cx + 4500, cy + 4500)
    return [q for q in allp if p["size_nm"][0] <= q["equivalent_diameter_nm"] <= p["size_nm"][1]
            and p["aspect"][0] <= skills._aspect(q) <= p["aspect"][1]
            and lo[0] <= q["x_nm"] <= hi[0] and lo[1] <= q["y_nm"] <= hi[1]]


def main(path):
    d = json.load(open(path))
    rows, hist = [], None
    for r in d["runs"]:
        p = r["params"]
        cx, cy = r["result"]["decisions"]["start_nm"]                  # stage reading = check centre
        F = np.array(r["result"]["positions_nm"], float).reshape(-1, 2)
        box = (np.array([cx - 3000, cy - 3000]), np.array([cx + 3000, cy + 3000]))
        want = wanted(cx, cy, p, *box)                                   # exactly what the official check asks for
        _, f1_raw = evaluator._f1_bench_rule(F, want)
        oc = evaluator._f1_offset_corrected(F, want)                     # peak of the 2-D histogram (true - found)
        off = np.array(oc["offset_nm"])
        # fair F1: only the part of the check window the skill actually imaged (its window moved with the offset)
        lo, hi = np.maximum(box[0], box[0] + off), np.minimum(box[1], box[1] + off)
        want_f = wanted(cx, cy, p, lo, hi)
        Ff = F + off
        Ff = Ff[(Ff[:, 0] >= lo[0]) & (Ff[:, 0] <= hi[0]) & (Ff[:, 1] >= lo[1]) & (Ff[:, 1] <= hi[1])]
        _, f1_fair = evaluator._f1_bench_rule(Ff, want_f)
        rows.append(dict(seed=r["seed"], true=len(want), found=len(F), f1_raw=f1_raw, offset=off,
                         f1_corr=oc["f1"], f1_fair=f1_fair, pairs=oc["pairs_at_peak"]))
        if hist is None:                                                 # keep the first seed for the figure
            W = np.array([[q["x_nm"], q["y_nm"]] for q in want])
            dd = (W[None] - F[:, None]).reshape(-1, 2)
            hist = (r["seed"], dd[np.abs(dd).max(1) <= 3000], off)
    lines = ["| Seed | True | Found | F1 raw (official) | Hidden offset (nm) | F1 offset-corrected | F1 corrected, imaged area |",
             "|---|---|---|---|---|---|---|"]
    for x in rows:
        lines.append("| %s | %d | %d | %.3f | (%+.0f, %+.0f) | %.3f | %.3f |" % (
            x["seed"], x["true"], x["found"], x["f1_raw"], x["offset"][0], x["offset"][1], x["f1_corr"], x["f1_fair"]))
    n = len(rows)
    lines.append("")
    lines.append("Pass (F1 >= 0.6): raw %d/%d, offset-corrected %d/%d, corrected on the imaged area %d/%d." % (
        sum(x["f1_raw"] >= 0.6 for x in rows), n, sum(x["f1_corr"] >= 0.6 for x in rows), n,
        sum(x["f1_fair"] >= 0.6 for x in rows), n))
    (OUT / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        seed, dd, off = hist
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
        x0, x1 = min(0, off[0]) - 700, max(0, off[0]) + 700           # zoom: origin (no offset) and the peak
        y0, y1 = min(0, off[1]) - 700, max(0, off[1]) + 700
        H, ex, ey = np.histogram2d(dd[:, 0], dd[:, 1], bins=[np.arange(x0, x1, 25), np.arange(y0, y1, 25)])
        im = ax[0].imshow(H.T, origin="lower", extent=[ex[0], ex[-1], ey[0], ey[-1]], cmap="magma", aspect="equal")
        fig.colorbar(im, ax=ax[0], label="pairs per 25 nm bin")
        ax[0].plot(0, 0, "wo", mfc="none", ms=12, mew=1.5)
        ax[0].annotate("0 = where the peak would be\nwithout the offset", (0, 0), xytext=(x0 + 60, y0 + 80), color="w",
                       fontsize=8, arrowprops=dict(color="w", width=0.8, headwidth=5))
        ax[0].annotate("peak: hidden stage offset (%+.0f, %+.0f) nm\nall particles shifted by the same vector" % tuple(off),
                       off, xytext=(x0 + 60, y1 - 260), color="c", fontsize=8,
                       arrowprops=dict(color="c", width=0.8, headwidth=5))
        ax[0].set(title="Seed %s: true - found positions (zoom)" % seed, xlabel="dx (nm)", ylabel="dy (nm)")
        i = np.arange(n)
        ax[1].bar(i - 0.27, [x["f1_raw"] for x in rows], 0.27, label="raw (official check)", color="#999999")
        ax[1].bar(i, [x["f1_corr"] for x in rows], 0.27, label="offset removed", color="#3b7dd8")
        ax[1].bar(i + 0.27, [x["f1_fair"] for x in rows], 0.27, label="offset removed, imaged area", color="#1b9e77")
        ax[1].axhline(0.6, color="k", ls="--", lw=1)
        ax[1].set(xticks=i, xticklabels=[x["seed"] for x in rows], ylim=(0, 1), ylabel="F1", title="find_particles F1 per seed")
        ax[1].tick_params(axis="x", rotation=45)
        ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "figure.png", dpi=150)
        print("figure:", OUT / "figure.png")
    except ImportError:
        print("matplotlib not installed: no figure")


if __name__ == "__main__":
    main(sys.argv[1])
