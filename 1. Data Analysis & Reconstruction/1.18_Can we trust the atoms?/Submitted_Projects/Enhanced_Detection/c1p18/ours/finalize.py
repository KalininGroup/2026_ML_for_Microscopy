"""finalize.py · last pass on the submission folder (run once, in the atoms env):

    python ~/michack3-trustworthy-atoms/ours/finalize.py

1. Writes the two tables the brief asks for explicitly, from the official per-image results:
     results/missing_extra_full_coverage.csv  missing / extra columns, F1, error, every image (full coverage)
     results/error_vs_coverage.csv + .png     F1 and position error among the images kept, by coverage
2. Notebook: adds a section showing them, draws every reference column in the main figure,
   corrects the declaration of trained models, lists the extension commands.
3. README: corrects the declaration of trained models, adds the PyTorch note.
4. Re-executes the notebook in place and re-zips the folder.
"""

import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pandas as pd

from atoms_challenge.metrics import selective_curve

SUB = Path.home() / "trustworthy-atoms-submission"
R = SUB / "results"
assert (SUB / "trustworthy_atoms_final.ipynb").exists(), f"not found: {SUB}"

# ------------------------------------------------------------------ 1. tables
sources = {
    "synthetic test": [R / "final-ladder-test" / "per_image_all.csv",
                       R / "extensions" / "final-ladder-test-unet" / "per_image_all.csv.gz"],
    "experimental": [R / "final-experimental" / "per_image_all.csv",
                     R / "extensions" / "final-experimental-unet" / "per_image_all.csv.gz"],
}
frames = []
for ds, paths in sources.items():
    seen = set()
    for p in paths:
        if p.exists():
            d = pd.read_csv(p)
            d = d[~d.method.isin(seen)]          # raw rows appear in both runs: keep the first copy
            seen |= set(d.method)
            frames.append(d.assign(dataset=ds))
pi = pd.concat(frames, ignore_index=True)

rows = []
for (ds, m), d in pi.groupby(["dataset", "method"], sort=False):
    tp, fp, fn, dist = d.tp.sum(), d.fp.sum(), d.fn.sum(), d.matched_distance_sum_px.sum()
    rows.append(dict(dataset=ds, method=m, images=len(d), reference_columns=tp + fn, found=tp, missing=fn, extra=fp,
                     missing_per_100_ref=100 * fn / (tp + fn), extra_per_100_ref=100 * fp / (tp + fn),
                     f1=2 * tp / (2 * tp + fp + fn), mean_error_px=dist / tp if tp else np.nan,
                     images_failed_f1_below_0_8=int((d.f1 < 0.8).sum())))
me = pd.DataFrame(rows)
me.to_csv(R / "missing_extra_full_coverage.csv", index=False)

cov_rows = []
for (ds, m), d in pi.groupby(["dataset", "method"], sort=False):
    for s in selective_curve(d.to_dict("records")):           # the organisers' own selective evaluation
        cov_rows.append(dict(dataset=ds, method=m, coverage=s["requested_coverage"], accepted_images=s["accepted_images"],
                             failure_rate=s["accepted_failure_rate"], reliable_yield=s["reliable_yield"],
                             f1=s["f1"], mean_error_px=s["mean_error_px"], missing=s["fn"], extra=s["fp"]))
cov = pd.DataFrame(cov_rows)
cov.to_csv(R / "error_vs_coverage.csv", index=False)

# continuous curves for the synthetic test split
show = {"raw+centroid|baseline": ("tab:red", "--", "raw, starter"),
        "raw+adaptive|ours": ("tab:red", "-", "raw + raw fit, ours"),
        "gauss1+centroid|baseline": ("tab:blue", "--", "Gaussian, starter"),
        "gauss1+adaptive|ours": ("tab:blue", "-", "Gaussian + raw fit, ours"),
        "bm3d+adaptive|ours": ("tab:green", "-", "BM3D + raw fit, ours"),
        "unet+adaptive|ours": ("tab:purple", "-", "U-Net + raw fit, ours")}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), constrained_layout=True)
syn = pi[pi.dataset == "synthetic test"]
for m, (c, ls, lab) in show.items():
    d = syn[syn.method == m]
    if not len(d):
        continue
    d = d.iloc[np.argsort(-d.image_confidence.to_numpy(), kind="stable")]
    k = np.arange(1, len(d) + 1)
    tp, fp, fn, dist = (np.cumsum(d[c_].to_numpy()) for c_ in ["tp", "fp", "fn", "matched_distance_sum_px"])
    keep = k / len(d) >= 0.02
    axes[0].plot((k / len(d))[keep], (dist / np.maximum(tp, 1))[keep], color=c, ls=ls, label=lab)
    axes[1].plot((k / len(d))[keep], (2 * tp / (2 * tp + fp + fn))[keep], color=c, ls=ls, label=lab)
axes[0].set_ylabel("mean position error of kept images (px)")
axes[1].set_ylabel("F1 of kept images (pooled)")
for ax in axes:
    ax.set_xlabel("retained-image coverage (most confident first)")
axes[0].set_title("Synthetic test: position error vs retained coverage", fontsize=10)
axes[1].set_title("Synthetic test: detection vs retained coverage", fontsize=10)
axes[1].legend(fontsize=8)
fig.savefig(R / "error_vs_coverage.png", dpi=140)
print("tables + plot written")

# ------------------------------------------------------------------ 2. notebook
nbp = SUB / "trustworthy_atoms_final.ipynb"
nb = nbformat.read(nbp, 4)
src = lambda c: c.source
OLD_DECL = ("No external training data and no pretrained networks. The only fitted component is a 6-feature logistic "
            "regression per enhancer, trained on the ParticleLocSeg synthetic noise-ladder **validation** split (96 scenes).")
NEW_DECL = ("No pretrained networks and no external data. Trained here: a 6-feature logistic regression per enhancer on "
            "the ParticleLocSeg synthetic noise-ladder **validation** split (96 scenes), and a U-Net (7.8 M parameters) "
            "from scratch on the organisers' 10,000-image synthetic training set (Section 4c).")
for c in nb.cells:
    if c.cell_type == "markdown" and OLD_DECL in c.source:
        c.source = c.source.replace(OLD_DECL, NEW_DECL)
    if c.cell_type == "code" and 'fig.savefig(RES / "figure_main.png"' in c.source and "reference columns" not in c.source:
        c.source = c.source.replace('    ax.imshow(shown, cmap="gray", vmin=lo_, vmax=hi_)\n',
                                    '    ax.imshow(shown, cmap="gray", vmin=lo_, vmax=hi_)\n'
                                    '    ax.scatter(*ref.T, s=6, c="white", lw=0, alpha=0.9)  # every reference column\n')
        c.source = c.source.replace('"green ○ correct', '"white · reference columns   green ○ correct')
    if c.cell_type == "markdown" and c.source.startswith("## 2. Main figure") and "white dots" not in c.source:
        c.source = c.source.replace("Green ○ = correct column", "Small white dots = reference columns, green ○ = correct column")
    if c.cell_type == "markdown" and c.source.startswith("## 6. Regenerating") and "extras.sh" not in c.source:
        c.source += ("\n\nExtensions (stress tests and the U-Net arm; needs PyTorch, trained here on an RTX 3050): "
                     "`bash ours/extras.sh` (downloads the organisers' 5.98 GB training set, trains the U-Net, freezes it on "
                     "validation into `outputs/ours/frozen-unet`, evaluates once, runs `ours/08_stress_tests.py`). "
                     "Test-split prediction files are gzipped here: `gunzip -k predictions.csv.gz` before rescoring.")
if not any("missing_extra_full_coverage.csv" in src(c) for c in nb.cells):
    i = next(i for i, c in enumerate(nb.cells) if 'S / "risk_coverage.png"' in src(c))
    new = [nbformat.v4.new_markdown_cell(
        "### 4·. Missing and extra columns, and error versus retained-image coverage\n\n"
        "Full coverage = every evaluation image, failures included. Coverage rows keep the most confident images "
        "first (the organisers' `selective_curve`); `failure_rate` = share of kept images with F1 < 0.8."),
        nbformat.v4.new_code_cell(
            'me = pd.read_csv(RES / "missing_extra_full_coverage.csv")\n'
            'display(me.round(4))\n'
            'cv = pd.read_csv(RES / "error_vs_coverage.csv")\n'
            'display(cv.pivot_table(index=["dataset", "method"], columns="coverage", values="mean_error_px").round(3)'
            '.rename(columns=lambda c: f"error@{int(c*100)}%"))\n'
            'display(cv.pivot_table(index=["dataset", "method"], columns="coverage", values="f1").round(3)'
            '.rename(columns=lambda c: f"F1@{int(c*100)}%"))\n'
            'display(Image(filename=str(RES / "error_vs_coverage.png"), width=1000))')]
    nb.cells[i + 1:i + 1] = new
nbformat.write(nb, nbp)
print("notebook patched")

# ------------------------------------------------------------------ 3. README
rd = SUB / "README.md"
t = rd.read_text()
t = t.replace("No external training data, no pretrained networks. The only fitted component is a 6-feature logistic "
              "regression per enhancer, trained on the ladder validation split.",
              "No pretrained networks and no external data. Trained here: a 6-feature logistic regression per enhancer "
              "(ladder validation split) and a U-Net (7.8 M parameters, weights in `frozen-unet/unet.pt`) from scratch "
              "on the organisers' 10,000-image synthetic training set.")
if "PyTorch" not in t:
    t = t.replace("## What is in this folder",
                  "Regenerating the U-Net arm additionally needs PyTorch (we used torch 2.x with CUDA on an RTX 3050); "
                  "the quick mode does not.\n\n## What is in this folder")
rd.write_text(t)
print("README patched")

# ------------------------------------------------------------------ 4. re-run + zip
print("re-executing the notebook (3-5 min) ...", flush=True)
from nbclient import NotebookClient

nb = nbformat.read(nbp, 4)
try:
    NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(SUB)}}).execute()
except Exception as e:
    nbformat.write(nb, nbp)
    sys.exit(f"notebook run FAILED ({type(e).__name__}): {str(e)[-1500:]}")
nbformat.write(nb, nbp)
errs = sum(o.get("output_type") == "error" for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []))
print("notebook executed, error outputs:", errs)
z = Path.home() / "trustworthy-atoms-submission.zip"
z.unlink(missing_ok=True)
subprocess.run(["zip", "-qr", str(z), SUB.name], cwd=SUB.parent, check=True)
print(f"zip rebuilt: {z} ({z.stat().st_size / 1e6:.0f} MB)")
print("\nFull-coverage missing/extra columns:")
print(me[["dataset", "method", "images", "reference_columns", "missing", "extra", "f1", "mean_error_px"]].round(4).to_string(index=False))
