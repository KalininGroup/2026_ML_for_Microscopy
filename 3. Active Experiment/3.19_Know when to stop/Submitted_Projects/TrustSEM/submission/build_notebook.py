#!/usr/bin/env python3
"""Build submission/TrustSEM_notebook.ipynb (and optionally run it headless).

Usage:
    python3 build_notebook.py          # writes TrustSEM_notebook.ipynb next to this file
    python3 build_notebook.py --run    # runs every code cell in order (no Jupyter needed) and regenerates notebook_figures/

This script only assembles the notebook: each cell is the text below, verbatim. It makes the notebook easy to review
in a diff and to check that all code cells run from top to bottom without errors.
Final version of 17 Dec 2026, based on the team's round-2 notebook (archive/contributions/SaulCr0c0/ronda2/).
"""
import json
import os
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent

CELLS = []


def md(source):
    CELLS.append(("markdown", source.strip("\n") + "\n"))


def code(source):
    CELLS.append(("code", source.strip("\n") + "\n"))


# ---------------------------------------------------------------- title ----
md(r"""
# TrustSEM: Is Another Image Worth Taking?

**Machine Learning for Microscopy Hackathon 3 · Challenge 3.19 "Know when to stop"** · code: https://github.com/IEQ369/TrustSEM

*Question.* How large is the eutectic-carbide area fraction in a high-chromium cast-iron micrograph, and is a view about 25x
more expensive (20-33x by field) worth buying? The system returns a fraction (0-1), a risk and an *accept* decision, and it
may buy more views (each view costs).

*Short answer.* Not on average, and we could not tell in advance when. The delivered measurement is a random forest on the
cheap view (11.82 pp held-out error against 14.26 pp for the training mean; 3 specimens, not independent). The expensive view
buys 0.69 pp. No stop signal was confirmed. An exploratory two-mode threshold rule (N1, section 5) has lower error than the
forest on other images and unseen tiles of the same fields, and fails at 5 kV; it is **not** the delivered method.

*How to run this notebook.* Run all cells from top to bottom (well under a minute on a laptop). There are **no hidden steps**:
nothing is trained here, and every number and figure below is recomputed from a single folder, `RESULTS_DIR` (cell 1).
In Google Colab the first cell clones the repository by itself.
""")

# ------------------------------------------------------------------ setup ----
code(r"""
# --- Setup. In Google Colab this cell clones the repository and unpacks the pictures;
# --- locally it is a no-op, because the notebook already lives inside the repository.
import csv, importlib.util, io, os, re, subprocess, sys, unicodedata, zipfile
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
REPO_URL = "https://github.com/IEQ369/TrustSEM.git"

def find_repo_root(start=None):
    '''The repository root: the nearest folder that contains benchmark/results.'''
    start = Path(start) if start is not None else Path.cwd()   # read the current folder at call time (it changes after the clone in Colab)
    for p in [start.resolve(), *start.resolve().parents]:
        if (p / "benchmark" / "results").is_dir():
            return p
    return None

if IN_COLAB and find_repo_root() is None:
    subprocess.check_call(["git", "clone", "--depth", "1", REPO_URL, "TrustSEM"])
    os.chdir("TrustSEM")

REPO_ROOT = find_repo_root()
if REPO_ROOT is None:
    raise RuntimeError("Run this notebook from inside the TrustSEM repository, or open it in Google Colab.")

# Dependencies: numpy and matplotlib only (tested with numpy 2.5 and matplotlib 3.11; numpy >= 1.24 and matplotlib >= 3.7 also work).
for package, module in (("numpy", "numpy"), ("matplotlib", "matplotlib")):
    if importlib.util.find_spec(module) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])

# Optional pictures (section 2): 48 images + 12 reference masks shipped as data/processed_data.zip.
DATA_ZIP = REPO_ROOT / "data" / "processed_data.zip"
DATA_DIR = REPO_ROOT / "data"
if IN_COLAB and DATA_ZIP.exists() and not (DATA_DIR / "processed" / "index.json").exists():
    zipfile.ZipFile(DATA_ZIP).extractall(DATA_DIR)

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

# --- THE single variable every result in this notebook is read from -----------
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", REPO_ROOT / "benchmark" / "results"))
FIG_DIR = REPO_ROOT / "submission" / "notebook_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = list(range(20))          # fixed seeds for every random control in this notebook
RNG_SEED = 2026                  # fixed seed for the random-abstention bands
plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 300, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})

REGION_COLUMNS = ["specimen", "roi", "fraction", "verdad", "error_pp", "accept", "risk", "cost", "vistas"]
TRACE_COLUMNS = ["roi", "trained_on", "eta_low", "decision", "error_pp"]
SPECIMENS = ("AsCast", "Q980_0h_WC", "Q980_9h_AC")
LABELS = {"AsCast": "AsCast", "Q980_0h_WC": "Q980 0h", "Q980_9h_AC": "Q980 9h"}

def read_table(path, required, name):
    '''Read one CSV of results and check that the expected columns are present.'''
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError("%s not found: %s" % (name, path))
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("%s is empty: %s" % (name, path))
    missing = [c for c in required if c not in rows[0]]
    if missing:
        raise ValueError("%s (%s) is missing the columns %s" % (name, path, missing))
    return rows

def read_regions(path, name):
    '''One row per region: prediction, truth, error (pp), risk, cost, views used.'''
    rows = read_table(path, REGION_COLUMNS, name)
    for r in rows:
        for c in ("fraction", "verdad", "error_pp", "risk", "cost"):
            r[c] = float(r[c])
        r["accept"] = str(r["accept"]).strip().lower() == "true"
    return rows

def read_trace(path):
    '''One row per decision of the experimental three-decision policy (internal bench).'''
    rows = read_table(path, TRACE_COLUMNS, "decision trace")
    for r in rows:
        for c in ("eta_low", "error_pp"):
            r[c] = float(r[c])
    return rows

def strip_accents(s):
    '''Fold accents so the Spanish labels in externo_resumen.txt can be matched with ASCII.'''
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")

def read_frozen_summary(text):
    '''Parse externo_resumen.txt: constant per specimen and per-method frozen details.'''
    t = strip_accents(text)
    const = {}
    m = re.search(r"constante externa por especimen:\s*\{(.+?)\}", t)
    if m:
        for spec, val in re.findall(r"'([A-Za-z0-9_]+)':\s*(?:[A-Za-z_][\w.]*)?\(?(-?\d+(?:\.\d+)?)\)?", m.group(1)):
            const[spec] = float(val)
    methods, current = {}, None
    for line in t.splitlines():
        if line.strip().startswith("externo"):
            current = line.strip()
            methods[current] = {}
            continue
        mm = re.match(r"\s+([A-Za-z0-9_]+)\s+verdad ([\d.]+) pred ([\d.]+) \| por region\s+([\d.]+) \| promedio\s+([\d.]+) \| error del nivel\s+([\d.]+) \| sd pred ([\d.]+)", line)
        if mm and current:
            methods[current][mm.group(1)] = {"verdad": float(mm.group(2)), "pred": float(mm.group(3)),
                                              "region": float(mm.group(4)), "promedio": float(mm.group(5)),
                                              "nivel": float(mm.group(6)), "sd_pred": float(mm.group(7))}
    return const, methods

def save_figure(fig, name):
    '''Save the figure as high-resolution PNG and as vector SVG, then show it.'''
    fig.savefig(FIG_DIR / (name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / (name + ".svg"), bbox_inches="tight")
    print("saved: notebook_figures/%s.png and notebook_figures/%s.svg" % (name, name))
    plt.show()

def mae(rows):
    '''Mean absolute error of the fraction, in percentage points (pp).'''
    return float(np.mean([r["error_pp"] for r in rows]))

def per_specimen(rows):
    return {s: float(np.mean([r["error_pp"] for r in rows if r["specimen"] == s])) for s in SPECIMENS}

def within(rows, tol=5.0):
    return sum(r["error_pp"] <= tol for r in rows)

try:
    shown = RESULTS_DIR.resolve().relative_to(REPO_ROOT)      # print the path relative to the repository, not the machine path
except ValueError:
    shown = RESULTS_DIR
print("repository:", REPO_ROOT.name, "| results folder:", shown)
print("python", sys.version.split()[0], "| numpy", np.__version__, "| matplotlib", matplotlib.__version__)
""")

# ---------------------------------------------------------------- data ------
md(r"""
## 1. Objective

For each region of a specimen we want (a) the **carbide area fraction**, (b) a **risk** value for that measurement and (c) a
decision: **accept**, **buy a more expensive view**, or **abstain**. The error is measured in **percentage points (pp)**, the
absolute difference between predicted and true fraction; smaller is better. Cost is a proxy, **dwell x pixels** (us x px),
and the expensive view alone costs about **25x** the cheap one (20-33x by field; the official starter also charges the cheap
view first, 10.91 M against 0.42 M).

We evaluate by leaving one specimen out: **train on two specimens, test on the third**. The protocol was frozen in writing and
run once. It is **not independent**: development had already rotated all three specimens. With 3 specimens and 12 regions,
differences of 1-2 pp are not demonstrated; the numbers below are descriptive.

**Evidence levels.** *Confirmatory* = that held-out run (sections 2-4). *Exploratory* = everything else (the internal bench,
other imaging conditions of the same 12 fields, unseen tiles; section 5): designed or inspected with the data in view.
""")

md(r"""
## 2. Data

12 regions from 3 specimens of high-chromium cast iron (`AsCast`, `Q980_0h_WC`, `Q980_9h_AC`): 2 fields x 2 etchants (Nital,
Vilella) x 2 magnifications (Overview, Detail). Every region has a cheap and an expensive **BSE** view (back-scattered
electrons: the Cr-rich carbides look **darker** than the iron matrix) plus two SE views that this notebook does not use. The
reference masks mark eutectic carbide and are **approximate**.

Images and masks come from `data/processed_data.zip` in this repository (48 images + 12 masks, 1024 x 1024, uint8), a subset
of the **HCCI SEM dataset** (Bachmann, Stiefel, Müller, Mücklich; Zenodo 10.5281/zenodo.21931379, CC BY 4.0). The picture below
is optional: sections 3 and later only need `RESULTS_DIR`.
""")

code(r"""
low = read_regions(RESULTS_DIR / "externo_B_baja" / "filas.csv", "cheap view")   # cheap BSE view, held-out run

print(f"{'region':30s} {'specimen':12s} {'true %':>7s} {'views':9s} {'cost (M us*px)':>15s}")
for r in sorted(low, key=lambda r: (r["specimen"], r["roi"])):
    print(f"{r['roi']:30s} {r['specimen']:12s} {100 * r['verdad']:7.1f} {r['vistas']:9s} {r['cost'] / 1e6:15.2f}")
print(f"\n{len(low)} regions | 3 specimens | mean cost of the cheap view: "
      f"{np.mean([r['cost'] for r in low]) / 1e6:.2f} M (dwell x pixels)")

def load_array(roi, view=None, label=False):
    '''One 1024x1024 array from data/processed_data.zip (or from the unpacked data/processed folder).'''
    rel = "processed/%s/%s%s.npy" % ("labels" if label else "images", roi, "" if label else "__" + view)
    plain = DATA_DIR / rel
    if plain.exists():
        return np.load(plain)
    with zipfile.ZipFile(DATA_ZIP) as z:
        return np.load(io.BytesIO(z.read(rel)))

if (DATA_DIR / "processed" / "index.json").exists() or DATA_ZIP.exists():
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8))
    for a, roi in zip(ax, ["AsCast_Overview_Nital", "Q980_0h_WC_Overview_Nital", "Q980_9h_AC_Overview_Nital"]):
        a.imshow(load_array(roi, "bse_low"), cmap="gray")
        a.contour(load_array(roi, label=True), levels=[0.5], colors="#D55E00", linewidths=0.7)
        a.set_title(roi.replace("_", " "), fontsize=9)
        a.axis("off")
    fig.suptitle("Cheap BSE view (grey) with the reference carbide mask (orange contour)", fontsize=11)
    plt.tight_layout()
    plt.show()
else:
    print("data/processed_data.zip not found: the optional picture is skipped. "
          "Everything else in this notebook only needs RESULTS_DIR.")
""")

# ---------------------------------------------------------------- method ----
md(r"""
## 3. Method (three lines)

1. Every pixel of the cheap BSE view is described by **14 multiscale features** (grey level, smoothed levels, gradients,
   curvature, local variance, local range), and each feature is replaced by its **rank inside its own image**, so brightness and
   contrast shifts between regions matter less.
2. A **120-tree random forest** gives a carbide probability *p* per pixel; the reported **fraction** is the share of pixels with
   p > 0.5, and the **risk** is the mean ambiguity, 4p(1-p), over the pixels.
3. **Policy: stop after the cheap view and accept** (no decision gate passed our tests), and publish the risk **without
   claiming it is a confidence**. Each row of the results stores the views that were requested and their cumulative cost.

The method is frozen: this notebook does **not** retrain anything. It reads the saved results of the frozen run from
`RESULTS_DIR` and rebuilds every table and figure from them.
""")

# ------------------------------------------------------------- results ---
md(r"""
## 4. Results

Fraction error in **pp** (lower is better); cost is a proxy, **dwell x pixels**, in millions (M). The numbers quoted in this
section are the frozen ones of `submission/SUMMARY_EN.md` (17 Dec 2026); the tables and figures are recomputed at run time from
whatever folder `RESULTS_DIR` points to. **If you replace the results folder, expect these numbers to change and update the
text with them.**

The constant control predicts, for every region, the **mean true fraction of the other two specimens** (the training mean): it
uses no image at all. Its cost is shown at the cheap-view price because the official starter counts one cheap view for every
policy; in Figure 1 the constant is drawn as a horizontal line instead.
""")

code(r"""
high = read_regions(RESULTS_DIR / "externo_B_alta" / "filas.csv", "expensive view")   # expensive BSE view (about 25x)
trace = read_trace(RESULTS_DIR / "decision_interno.csv")                               # experimental policy, internal bench
frozen_text = (RESULTS_DIR / "externo_resumen.txt").read_text(encoding="utf-8")        # frozen summary of this results folder
frozen_const, frozen_methods = read_frozen_summary(frozen_text)

nosup, nosup_path = None, RESULTS_DIR / "externo_mimo_nosup" / "filas.csv"             # optional secondary method
if nosup_path.exists():
    nosup = read_regions(nosup_path, "unsupervised method")
else:
    print("note: %s not found, the unsupervised row is skipped" % nosup_path)

def constant_rows(rows):
    '''The training-mean control: predict the mean true fraction of the other two specimens.'''
    out = []
    for r in rows:
        pred = float(np.mean([x["verdad"] for x in rows if x["specimen"] != r["specimen"]]))
        out.append({"specimen": r["specimen"], "roi": r["roi"], "fraction": pred, "verdad": r["verdad"],
                    "error_pp": 100 * abs(pred - r["verdad"]), "accept": True, "risk": 0.0,
                    "cost": r["cost"], "vistas": "-"})
    return out

const_rows = constant_rows(low)
METHODS = [("Constant (training mean)", const_rows), ("Our forest, cheap view (primary)", low),
           ("Our forest, expensive view", high)] + ([("Unsupervised clustering (secondary)", nosup)] if nosup else [])

print(f"{'method':36s} {'AsCast':>7s} {'Q980 0h':>8s} {'Q980 9h':>8s} {'mean':>7s} {'cost/region':>12s} {'within 5 pp':>12s}")
for name, rows in METHODS:
    e = per_specimen(rows)
    print(f"{name:36s} {e['AsCast']:7.2f} {e['Q980_0h_WC']:8.2f} {e['Q980_9h_AC']:8.2f} {mae(rows):7.2f} "
          f"{np.mean([r['cost'] for r in rows]) / 1e6:11.2f}M {within(rows):6d}/{len(rows)}")

print("\ncross-check of the constant against the frozen externo_resumen.txt of this results folder:")
for s in SPECIMENS:
    print(f"  {LABELS[s]:10s} computed {per_specimen(const_rows)[s]:5.2f} pp | frozen {frozen_const.get(s, float('nan')):5.2f} pp")

print(f"\n{'region':30s} {'true %':>7s} {'pred %':>7s} {'error pp':>9s} {'risk':>6s}")
for r in sorted(low, key=lambda r: r["error_pp"], reverse=True):
    print(f"{r['roi']:30s} {100 * r['verdad']:7.1f} {100 * r['fraction']:7.1f} {100 * (r['fraction'] - r['verdad']):+9.1f} {r['risk']:6.3f}")
""")

code(r"""
# Does the risk track the error? And how much do predictions move within a specimen?
pearson = {name: float(np.corrcoef([r["verdad"] for r in rows], [r["fraction"] for r in rows])[0, 1])
           for name, rows in (("cheap", low), ("expensive", high))}
risk_err = float(np.corrcoef([r["risk"] for r in low], [r["error_pp"] for r in low])[0, 1])
spread = {s: (float(np.std([r["fraction"] for r in low if r["specimen"] == s])),
              float(np.std([r["verdad"] for r in low if r["specimen"] == s]))) for s in SPECIMENS}
ratio = float(np.mean([p / v for p, v in spread.values()]))

print("Pearson predicted vs true, over the 12 held-out regions:",
      " ".join(f"{k} {v:+.2f}" for k, v in pearson.items()))
print("Pearson risk vs error (cheap view): %+.2f over 12 regions (not significant: the risk is not a reliable "
      "indicator of the error)" % risk_err)
print("spread of the predictions within a specimen / spread of the truth: "
      + ", ".join(f"{LABELS[s]} {p / v:.2f}" for s, (p, v) in spread.items()) + f" | mean {ratio:.2f}")

cheap = {r["roi"]: r for r in low}
dear = {r["roi"]: r for r in high}
delta = {k: dear[k]["error_pp"] - cheap[k]["error_pp"] for k in cheap}
helpful, harmful = min(delta, key=delta.get), max(delta, key=delta.get)
med = float(np.median([r["risk"] for r in low]))
confident = max((r for r in low if r["risk"] <= med), key=lambda r: r["error_pp"])
print(f"\nexpensive view helps by >1 pp in {sum(v < -1 for v in delta.values())} regions, hurts by >1 pp in "
      f"{sum(v > 1 for v in delta.values())}; it lowers the error in {sum(v < 0 for v in delta.values())} regions and raises it in "
      f"{sum(v > 0 for v in delta.values())}; mean gain {-float(np.mean(list(delta.values()))):.2f} pp at about 25x the cost")
print(f"  helpful : {helpful}: {cheap[helpful]['error_pp']:.1f} -> {dear[helpful]['error_pp']:.1f} pp")
print(f"  harmful : {harmful}: {cheap[harmful]['error_pp']:.1f} -> {dear[harmful]['error_pp']:.1f} pp")
print(f"  confident error: {confident['roi']}: predicted {100 * confident['fraction']:.1f} %, true "
      f"{100 * confident['verdad']:.1f} %, risk {confident['risk']:.3f} (median {med:.3f})")
print(f"wrong stops among accepted answers (error > 5 pp): {len(low) - within(low)} of {len(low)}")
""")

# --------------------------------------------------------------- figures ----
md(r"""
### Figures

Every figure is saved next to this notebook in `notebook_figures/` as **PNG (300 dpi)** and **SVG** (vector), with labelled axes, units
in pp and legends. The random controls use the fixed seeds of cell 1, so the figures are reproducible bit for bit.
""")

code(r"""
# Figure 1: held-out error against cost. Random upgrades: keep the cheap view everywhere and buy the
# expensive one for k random regions (20 fixed seeds, mean +/- 1 sd).
cheap_err = np.array([r["error_pp"] for r in low])
cheap_cost = np.array([r["cost"] for r in low])
high_err = np.array([r["error_pp"] for r in high])
high_cost = np.array([r["cost"] for r in high])

curve = []
for k in range(len(low) + 1):
    es, cs = [], []
    for seed in SEEDS:
        sel = np.random.default_rng(seed).permutation(len(low))[:k]
        e, c = cheap_err.copy(), cheap_cost.copy()
        e[sel] = high_err[sel]
        c[sel] = cheap_cost[sel] + high_cost[sel]
        es.append(e.mean())
        cs.append(c.mean())
    curve.append((np.mean(cs) / 1e6, np.mean(es), np.std(es)))
curve = np.array(curve)

STARTER_LABELS = {"always_low": "starter, always cheap (Otsu)", "always_high": "starter, always expensive (Otsu)",
                  "random_upgrade": "starter, random upgrade (Otsu)", "quality_gate": "starter, quality gate (Otsu)"}
STARTER_FROZEN = {"always_low": (15.67, 419_430), "always_high": (14.41, 10_905_190),
                  "random_upgrade": (14.43, 5_662_310), "quality_gate": (15.09, 5_662_310)}

def starter_controls():
    '''Controls of the official starter (its own Otsu estimator), read from the results folder if present.'''
    path = RESULTS_DIR / "reproduccion" / "comparadores.md"
    found = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"\| starter: (\w+) \| ([\d.]+) \| ([\d,]+) \| ([\d.,]+) \|", line)
            if m and m.group(1) in STARTER_FROZEN:
                found[m.group(1)] = (float(m.group(2)), int(m.group(3).replace(",", "")))
    return found or dict(STARTER_FROZEN)

fig, ax = plt.subplots(figsize=(7.2, 5.0))
ax.plot(curve[:, 0], curve[:, 1], color="#666666", lw=1.8, label="forest + random upgrades (20 seeds, ±1 sd)")
ax.fill_between(curve[:, 0], curve[:, 1] - curve[:, 2], curve[:, 1] + curve[:, 2], color="#cccccc", alpha=0.5)
ax.axhline(mae(const_rows), ls="--", color="#000000", lw=1.2,
           label="constant (training mean): %.2f pp" % mae(const_rows))
for name, rows, color, marker in [("our forest, cheap view", low, "#0072B2", "o"),
                                  ("our forest, expensive view", high, "#E69F00", "s")] + \
                                 ([("unsupervised clustering", nosup, "#009E73", "^")] if nosup else []):
    ax.scatter(np.mean([r["cost"] for r in rows]) / 1e6, mae(rows), s=90, color=color, marker=marker, zorder=4,
               label="%s: %.2f pp" % (name, mae(rows)))
for key, (err, cost) in sorted(starter_controls().items()):
    ax.scatter(cost / 1e6, err, marker="x", s=60, color="#CC79A7", zorder=3,
               label="%s: %.2f pp" % (STARTER_LABELS[key], err))
ax.set_xscale("log")
ax.set_xlabel("mean cost per region (dwell x pixels, millions, log scale)")
ax.set_ylabel("fraction error (pp)")
ax.set_title("Held-out error vs cost, 100 % coverage (3 specimens; not independent)")
ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22))
save_figure(fig, "fig_error_vs_cost")
""")

md(r"""
*Figure 1.* Error against cost for the frozen methods (dots) and for the official starter controls (crosses, Otsu estimator).
The grey line is the forest with the expensive view bought for k randomly chosen regions (k = 0...12, 20 seeds): **no point
on it reaches the expensive-view error at a small fraction of its cost.** The expensive view costs about 25x more
(20-33x by field) for 0.69 pp.
""")

code(r"""
# Figure 2: error of the accepted regions against coverage, accepting the least risky regions first,
# compared with accepting regions at random (5-95 % band of 2000 random orders).
ks = np.arange(3, len(low) + 1)                     # from 25 % coverage to 100 %
x_cov = 100 * ks / len(low)

def curve_by_risk(rows):
    err = np.array([r["error_pp"] for r in rows])
    risk = np.array([r["risk"] for r in rows])
    order = np.argsort(risk, kind="stable")
    return np.array([err[order[:k]].mean() for k in ks])

def random_band(rows, n=2000):
    err = np.array([r["error_pp"] for r in rows])
    rng = np.random.default_rng(RNG_SEED)
    out = np.array([[err[rng.permutation(len(err))[:k]].mean() for k in ks] for _ in range(n)])
    return np.percentile(out, 5, axis=0), np.percentile(out, 95, axis=0)

fig, ax = plt.subplots(figsize=(7.2, 4.6))
for rows, color, marker, label in [(low, "#0072B2", "o", "cheap view"), (high, "#E69F00", "s", "expensive view")]:
    lo_b, hi_b = random_band(rows)
    ax.fill_between(x_cov, lo_b, hi_b, color=color, alpha=0.15, label=f"random abstention, {label} (5-95 %)")
    ax.plot(x_cov, curve_by_risk(rows), "-%s" % marker, color=color, lw=2, ms=5,
            label=f"{label}, accept lowest risk first: {curve_by_risk(rows)[0]:.1f} pp at 25 %")
ax.axhline(mae(low), ls=":", color="#0072B2", lw=1)
ax.axhline(mae(high), ls=":", color="#E69F00", lw=1)
ax.set_xticks([25, 50, 75, 100])
ax.set_xlabel("coverage: share of the 12 held-out regions accepted (%)")
ax.set_ylabel("error of the accepted regions (pp)")
ax.set_title("Error vs coverage when accepting the least risky regions first")
ax.legend(fontsize=8, loc="lower right")
save_figure(fig, "fig_error_vs_coverage")
""")

md(r"""
*Figure 2.* Error of the accepted regions against coverage on the 12 held-out regions, accepting the least risky first.
**Cheap view (blue):** inside the 5-95 % band of random abstention at 25 %, at 50 % and at every coverage above 60 %: no usable
ranking. **Expensive view (orange):** below the band up to about 66 % coverage (5.7 pp against 7.0-15.3 pp of random
abstention at 50 %), which looks promising, but the same signal failed its written test on the internal bench
(p about 0.25) and mostly recognises the **easy specimen** instead of bad measurements: with 12 regions we cannot tell luck
from signal. (The abstention numbers quoted in `SUMMARY_EN.md`, 12.4 vs 14.0 pp and 8.2 vs 13.2 pp at 50 % coverage, come from
the internal bench of `benchmark/`, not from these 12 regions.)
""")

code(r"""
# Figure 3: wrong stops against coverage. A "wrong stop" is the decision to ACCEPT a region whose
# error is above the 5 pp tolerance: the expensive mistake the challenge is about.
def wrong_stops(rows):
    err = np.array([r["error_pp"] for r in rows])
    risk = np.array([r["risk"] for r in rows])
    order = np.argsort(risk, kind="stable")
    return np.array([int(np.sum(err[order[:k]] > 5.0)) for k in ks])

def random_wrong(rows, n=2000):
    err = np.array([r["error_pp"] for r in rows])
    rng = np.random.default_rng(RNG_SEED)
    out = np.array([[np.sum(err[rng.permutation(len(err))[:k]] > 5.0) for k in ks] for _ in range(n)])
    return out.mean(axis=0), out.std(axis=0)

fig, ax = plt.subplots(figsize=(7.2, 4.6))
for rows, color, marker, label in [(low, "#0072B2", "o", "cheap view"), (high, "#E69F00", "s", "expensive view")]:
    mu, sd = random_wrong(rows)
    ax.plot(x_cov, mu, "--", color=color, lw=1.2, label=f"accept at random, {label} (mean of 2000 orders)")
    ax.fill_between(x_cov, mu - sd, mu + sd, color=color, alpha=0.12)
    ax.plot(x_cov, wrong_stops(rows), "-%s" % marker, color=color, lw=2, ms=5,
            label=f"{label}, accept lowest risk first")
ax.set_xticks([25, 50, 75, 100])
ax.set_xlabel("coverage: share of the 12 held-out regions accepted (%)")
ax.set_ylabel("accepted answers off by more than 5 pp (count)")
ax.set_title("Wrong stops vs coverage (accepting a region whose error exceeds 5 pp)")
ax.legend(fontsize=8, loc="upper left")
save_figure(fig, "fig_wrong_stops_vs_coverage")
""")

md(r"""
*Figure 3.* How many accepted answers are wrong (error above the 5 pp tolerance) as coverage grows. Ordering by risk keeps out
a few wrong stops at low coverage: with the expensive view 0 of 3 accepted answers are wrong at 25 % coverage (2.2 at random)
and 3 of 6 at 50 % (4.5 at random). From about 75 % coverage the solid lines meet the dashed expectation, and at 100 % both
give **9 of 12** wrong. A trustworthy stop rule would keep the solid lines far below the dashed ones at every coverage;
nothing we tested does.
""")

code(r"""
# Figure 4: predicted against true carbide fraction, held-out run.
fig, ax = plt.subplots(figsize=(6.6, 5.2))
lims = (15, 70)
ax.plot(lims, lims, color="#000000", lw=1, zorder=2)
ax.fill_between(lims, [l - 5 for l in lims], [l + 5 for l in lims], color="#cccccc", alpha=0.4,
                label="±5 pp tolerance band")
for rows, color, marker, name in [(high, "#E69F00", "s", "expensive view"), (low, "#0072B2", "o", "cheap view")]:
    ax.scatter([100 * r["verdad"] for r in rows], [100 * r["fraction"] for r in rows], s=55, color=color,
               marker=marker, zorder=3, label=f"{name} (Pearson {pearson['cheap' if rows is low else 'expensive']:+.2f})")
ax.annotate(f"{confident['roi'].replace('_', ' ')}\npredicted {100 * confident['fraction']:.1f} %, true {100 * confident['verdad']:.1f} %",
            xy=(100 * confident["verdad"], 100 * confident["fraction"]), xytext=(20, 44),
            fontsize=8, arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.2), color="#D55E00")
ax.set_xlim(*lims)
ax.set_ylim(*lims)
ax.set_xlabel("true carbide fraction (%)")
ax.set_ylabel("predicted carbide fraction (%)")
ax.set_title("Predicted vs true carbide fraction (12 held-out regions)")
ax.legend(fontsize=8, loc="upper left")
ax.set_aspect("equal", adjustable="box")
save_figure(fig, "fig_pred_vs_true")
""")

md(r"""
*Figure 4.* Each dot is one held-out region. The cloud is far too flat: predictions stay near the training level (about 26-42 %)
while the truth spans 19-62 %. Held-out Pearson is **-0.31** (cheap view), i.e. the prediction barely follows the region, and
only **3 of 12** regions fall inside the ±5 pp band. The marked point is the *confident error*: the largest error of the cheap
view with a risk below the median.
""")

code(r"""
# Figure 5: error per specimen and per method (the columns of the results table, as a figure).
series = [("Constant (training mean)", const_rows, "#666666", ""),
          ("Our forest, cheap view", low, "#0072B2", "//"),
          ("Our forest, expensive view", high, "#E69F00", "xx")] + \
         ([("Unsupervised clustering", nosup, "#009E73", "..")] if nosup else [])
fig, ax = plt.subplots(figsize=(7.6, 4.6))
x = np.arange(len(SPECIMENS))
width = 0.8 / len(series)
for i, (name, rows, color, hatch) in enumerate(series):
    e = per_specimen(rows)
    vals = [e[s] for s in SPECIMENS]
    bars = ax.bar(x + (i - (len(series) - 1) / 2) * width, vals, width * 0.92, label=name,
                  color=color, hatch=hatch, edgecolor="black", linewidth=0.6)
    ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=2)
ax.axhline(mae(const_rows), ls="--", color="#666666", lw=1, label="constant, macro average: %.2f pp" % mae(const_rows))
ax.set_xticks(x)
ax.set_xticklabels([LABELS[s] for s in SPECIMENS])
ax.set_ylabel("fraction error (pp)")
ax.set_ylim(0, 24)
ax.set_title("Held-out error per specimen")
ax.legend(fontsize=8, ncol=2)
save_figure(fig, "fig_per_specimen")
""")

md(r"""
*Figure 5.* The cheap-view forest is below the constant in the three specimens (14.85 vs 17.91, 4.53 vs 8.33, 16.07 vs 16.53 pp,
only 0.5 pp apart in `Q980_9h`), and the expensive view helps mostly in `Q980_9h_AC`. Macro averages: constant 14.26,
cheap 11.82, expensive 11.13, unsupervised 12.01 pp. **With 3 specimens these differences are descriptive**, not
statistically demonstrated.
""")

code(r"""
# Figure 6: decision trace. A: what the delivered system did on each held-out region and why (it always accepts
# after the cheap view; the only signal is the risk). B: the experimental three-decision policy on the internal bench.
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))

# --- A: delivered policy, 12 held-out regions, ordered by risk
rows_sorted = sorted(low, key=lambda r: r["risk"])
y = np.arange(len(rows_sorted))
colors = ["#D55E00" if r["error_pp"] > 5 else "#0072B2" for r in rows_sorted]
ax1.barh(y, [r["error_pp"] for r in rows_sorted], color=colors, edgecolor="black", linewidth=0.4)
ax1.set_yticks(y)
ax1.set_yticklabels([r["roi"].replace("_", " ") for r in rows_sorted], fontsize=7)
ax1.invert_yaxis()
ax1.axvline(5, ls="--", color="black", lw=1)
ax1.text(5.3, 11.6, "5 pp tolerance", fontsize=7)
for i, r in enumerate(rows_sorted):
    ax1.text(r["error_pp"] + 0.6, i, f"accept · risk {r['risk']:.2f} · {r['vistas']}", va="center", fontsize=6.5)
ax1.set_xlim(0, 48)
ax1.set_xlabel("fraction error (pp)")
ax1.set_title("A. Delivered policy, 12 held-out regions\n(accept after the cheap view; ordered by risk)")

# --- B: experimental three-decision policy (internal bench, 24 runs)
eta = {r["roi"]: r["eta_low"] for r in trace}
spec_of = {roi: roi.rsplit("_", 2)[0] for roi in eta}
thresholds = {tr: float(np.median([v for roi, v in eta.items() if spec_of[roi] == tr]))
              for tr in sorted({r["trained_on"] for r in trace})}
for tr, t in thresholds.items():
    ax2.axvline(t, ls=":", lw=1, color="#999999")
markers = {"accept": ("o", "#0072B2"), "accept after extra view": ("^", "#E69F00"), "abstain": ("x", "#D55E00")}
for dec, (marker, color) in markers.items():
    sub = [r for r in trace if r["decision"] == dec]
    ax2.scatter([r["eta_low"] for r in sub], [r["error_pp"] for r in sub], marker=marker, s=70, color=color,
                label=f"{dec} ({len(sub)} runs)")
ax2.set_xlabel("two-tone separation of the cheap view (eta)")
ax2.set_ylabel("fraction error (pp)")
ax2.set_title("B. Experimental three-decision policy, internal bench\n(accept if eta >= threshold of the training specimen)")
ax2.legend(fontsize=8, loc="upper left")
save_figure(fig, "fig_decision_trace")

cov = sum(r["decision"] != "abstain" for r in trace) / len(trace)
acc_err = float(np.mean([r["error_pp"] for r in trace if r["decision"] != "abstain"]))
print("thresholds per fold (accept if eta >= threshold): "
      + ", ".join(f"trained on {LABELS.get(tr, tr)} {t:.3f}" for tr, t in thresholds.items()))
print(f"experimental policy: coverage {cov:.0%} ({sum(r['decision'] != 'abstain' for r in trace)}/{len(trace)} runs), "
      f"pooled error of the accepted answers {acc_err:.2f} pp")
# The official way to average is per specimen first (macro average), then across specimens.
acc_by_spec = {s: [r["error_pp"] for r in trace if r["decision"] != "abstain" and spec_of[r["roi"]] == s] for s in SPECIMENS}
macro_err = float(np.mean([np.mean(v) for v in acc_by_spec.values() if v]))
macro_wrong = float(np.mean([np.mean([e > 5 for e in v]) for v in acc_by_spec.values() if v]))
pooled_wrong = float(np.mean([r["error_pp"] > 5 for r in trace if r["decision"] != "abstain"]))
print(f"official per-specimen average: accepted error {macro_err:.2f} pp, wrong stops among accepted {macro_wrong:.1%} "
      f"(pooled {pooled_wrong:.1%})")
""")

md(r"""
*Figure 6.* **A (decision trace of the delivered method):** every region is accepted after the cheap view, and the only
quantity driving the decision is the risk, printed next to each bar. The 9 red bars are the wrong stops: the system accepted
measurements that are off by more than 5 pp, including one of 34.4 pp whose risk (0.39) is *below* the median. That is why we
publish the risk but do not call it confidence. **B (experimental policy, internal bench):** accept if the two-tone separation
of the cheap image (eta) reaches the median eta of the training specimen, otherwise buy the expensive view, otherwise abstain.
Coverage 54 % (13 of 24 runs). Pooled over runs, the error of the accepted answers is 14.3 pp against 13.8 deciding at random
(p = 0.67); by the official per-specimen average it is 13.46 pp, with 75 % of the accepted answers wrong.
**Experimental, with no edge over random.**

*What is missing for a complete trace.* The per-pixel probabilities of the forest, the eta of the expensive view and the
thresholds actually applied are not stored in the CSVs, so panel B can show the first fork of the rule (eta of the cheap view)
but not the second one. A full trace would need a per-region log of the decision rule (inputs, thresholds, final action).
""")

# ------------------------------------------------------- N1 (exploratory) --
md(r"""
## 5. Exploratory: a second view, and a two-mode threshold rule (N1)

Everything in this section is **exploratory**. It uses the 277 BSE images of the full dataset that show the **same 12
fields** under other conditions (5, 10 and 20 kV; low and high dwell; 136 low/high-dwell pairs) and 114 tiles cut outside the
central crop of those fields. They are **not independent samples**, and no p-values are given.

**N1** is a rule proposed by an independent AI agent and reproduced by us: smooth the image, put the threshold at the midpoint
between the **two grey modes of the image itself**, and drop objects under 1 000 px. It fits no classifier; from the training
specimens it takes only the polarity (carbides darker than the matrix) and a fallback mean, used when the image shows no
second mode. N1 was designed while looking at the 12 images, it **fails at 5 kV**, and it is **not the delivered method**.
""")

code(r"""
IMG_COLUMNS = ["specimen", "id", "sem", "voltage", "mag", "dwell", "etching", "kind", "truth", "pred", "error_pp"]
forest277 = read_table(RESULTS_DIR / "robustez" / "filas.csv", IMG_COLUMNS, "forest on the 277 BSE images")
n1_277 = read_table(RESULTS_DIR / "robustez_n1" / "filas.csv", IMG_COLUMNS + ["fallback"], "N1 on the 277 BSE images")
tiles = read_table(RESULTS_DIR / "campana_final" / "e2_b_vs_n1.csv",
                   ["specimen", "id", "kind", "etching", "err_b", "err_n1", "err_const"], "forest vs N1 on unseen tiles")
for r in forest277 + n1_277:
    r["error_pp"] = float(r["error_pp"])
for r in n1_277:
    r["fallback"] = int(r["fallback"])
for r in tiles:
    for c in ("err_b", "err_n1", "err_const"):
        r[c] = float(r[c])

def macro(rows, key="error_pp"):
    '''Mean inside each specimen first, then across the three specimens.'''
    return float(np.mean([np.mean([r[key] for r in rows if r["specimen"] == s]) for s in SPECIMENS]))

def by_specimen(rows, key="error_pp"):
    return " / ".join("%.2f" % np.mean([r[key] for r in rows if r["specimen"] == s]) for s in SPECIMENS)

print("A. 277 BSE images of the same 12 fields (forest trained on the other two specimens; N1 fits no classifier)")
print(f"   images per specimen: " + ", ".join(f"{LABELS[s]} {sum(r['specimen'] == s for r in forest277)}" for s in SPECIMENS))
print(f"   forest: macro {macro(forest277):5.2f} pp  ({by_specimen(forest277)})")
print(f"   N1    : macro {macro(n1_277):5.2f} pp  ({by_specimen(n1_277)})")
KV = ["5", "10", "20"]
kv_forest = [float(np.mean([r["error_pp"] for r in forest277 if r["voltage"] == k])) for k in KV]
kv_n1 = [float(np.mean([r["error_pp"] for r in n1_277 if r["voltage"] == k])) for k in KV]
kv_fallback = [100 * float(np.mean([r["fallback"] for r in n1_277 if r["voltage"] == k])) for k in KV]
print(f"   {'voltage':10s} {'n':>4s} {'forest':>8s} {'N1':>8s} {'N1 finds no second mode':>26s}")
for k, f, n, fb in zip(KV, kv_forest, kv_n1, kv_fallback):
    print(f"   {k + ' kV':10s} {sum(r['voltage'] == k for r in n1_277):4d} {f:8.2f} {n:8.2f} {fb:25.0f}%")
print(f"   N1 finds no second mode in {100 * np.mean([r['fallback'] for r in n1_277]):.0f} % of the 277 images")

# --- B. Is the second (high-dwell) view worth buying? Pair each low-dwell image with its high-dwell twin.
def pairs(rows):
    d = {}
    for r in rows:
        key = (r["specimen"], r["sem"], r["voltage"], r["mag"], r["etching"], r["kind"])   # same field, microscope and settings
        d.setdefault(key, {})[r["dwell"]] = r
    return {k: v for k, v in d.items() if "low" in v and "high" in v}

pf, pn = pairs(forest277), pairs(n1_277)
common = sorted(set(pf) & set(pn))
f_low = np.array([pf[k]["low"]["error_pp"] for k in common]); f_high = np.array([pf[k]["high"]["error_pp"] for k in common])
n_low = np.array([pn[k]["low"]["error_pp"] for k in common]); n_high = np.array([pn[k]["high"]["error_pp"] for k in common])
print(f"\nB. {len(common)} low/high-dwell pairs. Oracle = always pick the better of the two views, using the labels")
for name, lo_e, hi_e in (("forest", f_low, f_high), ("N1", n_low, n_high)):
    print(f"   {name:6s}: cheap view {lo_e.mean():5.2f} pp | expensive view {hi_e.mean():5.2f} pp | "
          f"oracle {np.minimum(lo_e, hi_e).mean():5.2f} pp | ceiling of buying the second view {lo_e.mean() - np.minimum(lo_e, hi_e).mean():.2f} pp")
tol = 5.0
print("   answers within 5 pp (retrospective counts that use the labels to choose; not a policy):")
for label, e in (("forest, cheap view", f_low), ("N1, cheap view", n_low),
                 ("N1, choosing the view with the labels", np.minimum(n_low, n_high)),
                 ("forest or N1 on the cheap view, with the labels", np.minimum(f_low, n_low)),
                 ("best of all four outputs, with the labels", np.minimum(np.minimum(f_low, f_high), np.minimum(n_low, n_high)))):
    print(f"     {label:50s} {int(np.sum(e <= tol)):3d} of {len(common)}")

# --- C. N1 abstaining when it finds no second mode (cheap view of each pair). Descriptive, not a validated policy.
accepted = np.array([pn[k]["low"]["fallback"] == 0 for k in common])
print(f"\nC. N1 with abstention instead of the fallback: accepts {accepted.sum()} of {len(common)} "
      f"({100 * accepted.mean():.1f} %), mean error of the accepted {n_low[accepted].mean():.2f} pp, "
      f"{int(np.sum(n_low[accepted] > tol))} of {accepted.sum()} accepted answers off by more than 5 pp")

# --- D. Forest (delivered) against N1 on 114 tiles outside the central crop (protocol written before the run, run once).
print(f"\nD. {len(tiles)} unseen tiles, {len({(r['specimen'], r['kind'], r['etching']) for r in tiles})} fields")
print(f"   {'specimen':10s} {'tiles':>6s} {'training mean':>14s} {'forest':>8s} {'N1':>8s} {'N1 better in':>14s}")
for s in SPECIMENS:
    t = [r for r in tiles if r["specimen"] == s]
    print(f"   {LABELS[s]:10s} {len(t):6d} {np.mean([r['err_const'] for r in t]):14.2f} {np.mean([r['err_b'] for r in t]):8.2f} "
          f"{np.mean([r['err_n1'] for r in t]):8.2f} {sum(r['err_n1'] < r['err_b'] for r in t):8d} tiles")
print(f"   {'macro':10s} {len(tiles):6d} {macro(tiles, 'err_const'):14.2f} {macro(tiles, 'err_b'):8.2f} {macro(tiles, 'err_n1'):8.2f}")
fields = {}
for r in tiles:
    fields.setdefault((r["specimen"], r["kind"], r["etching"]), []).append(r)
print(f"   N1 has the lower mean error in {sum(np.mean([r['err_n1'] for r in v]) < np.mean([r['err_b'] for r in v]) for v in fields.values())} "
      f"of {len(fields)} fields")
""")

code(r"""
# Figure 7 (exploratory): forest against N1 by voltage on the 277 images, and on the unseen tiles.
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4))
x = np.arange(3)
w = 0.36
b1 = ax1.bar(x - w / 2, kv_forest, w, color="#BBBBBB", edgecolor="black", linewidth=0.6, label="forest (trained on 2 specimens)")
b2 = ax1.bar(x + w / 2, kv_n1, w, color="#A33D2D", edgecolor="black", linewidth=0.6, label="N1 two-mode rule (no trained classifier)")
ax1.bar_label(b1, fmt="%.1f", fontsize=8, padding=2)
ax1.bar_label(b2, fmt="%.1f", fontsize=8, padding=2)
for i, fb in enumerate(kv_fallback):
    ax1.text(x[i] + w / 2, 0.5, "%.0f%% no\nmode" % fb, ha="center", fontsize=7, color="white" if kv_n1[i] > 4 else "black")
ax1.set_xticks(x)
ax1.set_xticklabels([k + " kV" for k in KV])
ax1.set_ylabel("mean fraction error (pp)")
ax1.set_ylim(0, 24)
ax1.set_title("A. 277 BSE images of the same 12 fields (exploratory)")
ax1.legend(fontsize=8, loc="upper right")

w3 = 0.26
series = [("training mean", "err_const", "#FFFFFF"), ("forest (delivered)", "err_b", "#BBBBBB"), ("N1", "err_n1", "#A33D2D")]
for i, (label, key, color) in enumerate(series):
    vals = [float(np.mean([r[key] for r in tiles if r["specimen"] == s])) for s in SPECIMENS]
    bars = ax2.bar(x + (i - 1) * w3, vals, w3, color=color, edgecolor="black", linewidth=0.6, label=label)
    ax2.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
ax2.set_xticks(x)
ax2.set_xticklabels([LABELS[s] for s in SPECIMENS])
ax2.set_ylabel("mean fraction error (pp)")
ax2.set_ylim(0, 24)
ax2.set_title("B. 114 tiles outside the central crop, 11 fields (exploratory)")
ax2.legend(fontsize=8, loc="upper right", ncol=3)
save_figure(fig, "fig_n1_exploratory")
""")

md(r"""
*Figure 7 (exploratory).* **A:** on the 277 images the forest's error is flat across voltage (about 12 pp), while N1 is
better at 10 and 20 kV (6.5 and 5.5 pp) and **fails at 5 kV** (17.8 pp), where it finds no second grey mode in 44 % of the
images. Macro over specimens: N1 9.80 pp against 12.13 pp for the forest. **B:** on 114 tiles outside the central crop the
delivered forest (15.31 pp) stays close to the training mean (17.84 pp) and N1 reaches 7.79 pp (AsCast 12.37 pp); N1 is lower
in the three specimens and in the 11 fields.

**What this does and does not show.**
- The second (high-dwell) view is worth little even with perfect hindsight: an oracle that always picks the better view
  gains about 1.0 pp (forest) and 1.3 pp (N1), for these two BSE views and these two estimators. The high-dwell image is on
  average slightly worse, which we do not explain.
- The within-5-pp counts printed above use the labels to choose: they are headroom, **not a policy**. Nothing we tried could
  pick.
- Abstaining when N1 finds no second mode keeps its good cheap answers, but 41 of the 100 accepted answers are still off by
  more than 5 pp: the fallback only records that no second mode was found; it is not an error detector.
- All of this comes from the same 12 fields of 3 specimens. It does not show that N1 works on new specimens, and it does not
  change the delivered method.
""")

# ------------------------------------------------------- limitations -------
md(r"""
## 6. Limitations

- **n = 3 specimens, 12 regions.** The held-out run is not independent (development had already rotated all three specimens);
  differences below a few pp are descriptive and could be luck.
- The cheap-view forest has a lower held-out error than the training-mean constant (11.82 vs 14.26 pp) but follows the
  **training specimens more than the image**: predictions within a specimen vary about 0.5 times as much as the truth
  (held-out; 0.2 on the internal bench), held-out Pearson is -0.31, and only 3 of 12 regions are within 5 pp. Any constant
  between 23.5 % and 40 % would have matched or beaten it (seen afterwards).
- The expensive view costs about 25x (20-33x by field) for 0.69 pp: it improves 6 of the 12 regions and worsens the other 6
  (3 of them by more than 1 pp; the worst goes 10.0 -> 14.5 pp).
- **We did not find a validated signal for when to stop.** More than 50 candidate signals were examined (forest ambiguity,
  view and model disagreement, perturbations, shapes, edges, histograms, calibration, out-of-distribution distance...), some
  only as agent reports we did not reproduce and some never run; not all had a rule written beforehand. Those that looked good
  recognised the **specimen**, not the measurement, and the two that reached new images were not confirmed (p = 0.22 and
  p = 0.53). See `RESEARCH.md` and `benchmark/` for the full list.
- Even a perfect stop rule would leave most accepted answers outside 5 pp, because the **measurement itself is the bottleneck**.
- The reference masks are approximate and the cost is a proxy (dwell x pixels). Section 5 is exploratory: the same 12 fields
  imaged many times, not new material; N1 was designed while looking at those fields and fails at 5 kV.
- Most written rules entered git together with their results; only the held-out rule is verifiably prior.
""")

md(r"""
## 7. Reproduction, AI use and credits

Everything in this notebook is recomputed from `RESULTS_DIR` (default `benchmark/results/`): replacing that folder is
enough to regenerate every table and figure. The frozen method and the test bench live in `benchmark/`; the held-out run was
executed **once** during the project and is not repeated here. The 2-page summary is `submission/TrustSEM-summary.pdf` and
the full research trail, negative results included, is `RESEARCH.md`.

**Team:** Isai Espinoza (IEQ369; coordination, method, evaluation), Saul Cordova (SaulCr0c0; evaluation
checks, plots and the first version of this notebook) and Erika Chino (ErikaCA99; data and image inspection); Universidad Mayor de San
Simón (UMSS), Cochabamba, Bolivia. **Supervising researcher:** Willy Menacho (ICMAB-CSIC, Barcelona), who also reviewed
the repository independently (issue #1).

**AI use.** Built with AI assistants: Claude Code and Claude Fable; candidates or reviews from OpenAI, Xiaomi MiMo, DeepSeek,
NVIDIA and Google models. The first version of this notebook was assembled and checked with Xiaomi MiMo (MiMo-V2.6-Pro) in
Claude Code; the final version was updated with Claude Fable.

**Data and licenses:** HCCI SEM dataset, Bachmann, Stiefel, Müller, Mücklich, Zenodo 10.5281/zenodo.21931379, CC BY 4.0;
starter code by DL4EM (michack3-reliable-sem), MIT; our code, MIT (`LICENSE`).
""")


# ------------------------------------------------------------------ build ----
def build():
    cells = []
    for i, (kind, src) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": "cell-%02d" % i, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        cells.append(cell)
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = AQUI / "TrustSEM_notebook.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", out, "with", len(cells), "cells")


def run():
    os.environ["MPLBACKEND"] = "Agg"
    ns = {"__name__": "__main__"}
    for i, (kind, src) in enumerate(CELLS):
        if kind != "code":
            continue
        print("\n" + "=" * 25 + " code cell %02d " % i + "=" * 25)
        t0 = time.time()
        exec(compile(src, "cell-%02d" % i, "exec"), ns)
        print("[cell %02d ok in %.1f s]" % (i, time.time() - t0))
    print("\nall code cells ran from top to bottom")


if __name__ == "__main__":
    if "--run" in sys.argv:
        run()
    else:
        build()
