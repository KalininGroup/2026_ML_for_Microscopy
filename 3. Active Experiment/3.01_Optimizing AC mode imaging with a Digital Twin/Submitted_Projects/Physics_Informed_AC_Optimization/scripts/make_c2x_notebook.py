"""Write notebooks/C2_stable_repulsive_lowest_force.ipynb (a beginner's walk-through) and run it.

  py -3.14 scripts/make_c2x_notebook.py
"""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "C2_stable_repulsive_lowest_force.ipynb"

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))      # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))       # noqa: E731

md("""
# Challenge 2: stable repulsive imaging at the lowest force

This notebook explains the problem and the three algorithms compared in `docs/C2_report.md`:

| version | what it is |
|---|---|
| **A** | the original solution (`afmac.challenges.lowest_force_repulsive`, unchanged) |
| **B** | physics-informed boundary search (`afmac/c2x/algo_b.py`) |
| **C** | B's coarse search plus Gaussian-process refinement (`afmac/c2x/algo_c.py`) |
| **B2** | B with a corrected oscillation test (`--algo B2`; section 4) |

Sections 1-5 run offline from saved data and a toy model.  Section 6 shows how to run on
the twin (needs an API key in `SMARTAFM_KEY` or `~/.smartafm/key`; not executed here).
Section 7 shows the live results.
""")
code("""
import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, matplotlib.pyplot as plt
from IPython.display import Image, display
from afmac import engine
from afmac.c2x import features, surrogate, algo_b, algo_c, drive, gp
NM = NN = 1e-9
""")
md("""
## 1. Attractive and repulsive: what the phase says

The cantilever is driven at its resonance to a free amplitude **A0**; the feedback loop
holds the amplitude at **A_sp = r·A0** (r is the setpoint ratio).  Near the surface two
force families act on the tip:

* **attractive** (van der Waals, adhesion): the tip oscillates in the force field without
  pressing on the sample; the resonance shifts down and the phase rises **above 90°**;
* **repulsive** (contact, the sample's stiffness): the tip taps the sample at the bottom of
  every cycle; the resonance shifts up and the phase falls **below 90°**.

After `core.prepare_ac` the free phase is centred at 90° (the twin's `center_phase` call),
so the regime of each pixel is read directly: **phase < 90° = repulsive**.  A reading of
exactly 90° counts as not repulsive.

Why a large amplitude?  The tip only reaches the repulsive branch if the oscillation
carries enough energy (½kA0²) to push through the attractive well.  Below a **critical
amplitude A_c** the tip stays attractive at any setpoint.  On the AC240 lever (k = 3.4 N/m)
A_c was 37-67 nm in the saved runs; a stiffer lever (AC160, k = 26 N/m) stores the same
energy at a smaller amplitude (A_c ∝ 1/√k if the well is the same).
""")
code("""
display(Image(str(ROOT / "figures/c2x/phase_diagram_saved.png"), width=900))
""")
md("""
Each dot is one tuning line of algorithm A: colour = phase margin (90 − largest phase on
the line; blue = repulsive), big dots = fully repulsive lines, labels = peak force in nN.
The repulsive corner sits at large A0, and the force there grows with A0.

## 2. What went wrong before (saved runs, offline)

`scripts/c2x_offline.py` recomputed coverage from the raw phase of A's final images, with
**every pixel counted**, and gave each non-repulsive reading a cause:
""")
code("""
import csv
for r in csv.DictReader(open(ROOT / "results/c2x/offline/coverage_A.csv", encoding="utf8")):
    cls = {k[4:]: int(v) for k, v in r.items() if k.startswith("cls_") and int(v)}
    print(f"{r['cond']:15s} repulsive {100*float(r['rep_frac']):7.3f} %  non-repulsive {int(r['nonrep']):3d}  "
          f"peak {float(r['fmax_nN']):6.1f} nN  gain {r['gain_final'][:12]:12s} {cls}")
""")
md("""
* **First-pixel events** (samples 02, 03, 07): one reading each, at the start of a pass, all
  three at gain 21.4 (A's gain ramp crossed the loop's stability cliff at 42.8, then backed
  off to half).  The five runs at gain ≤ 12.7 had none.  On 02 that one pixel was also the
  frame's 196.5 nN peak.
* **Marginal readings on stiff/soft samples** (00, 06): phase 90.0-91.5° on the highest-force
  pixels after A's guard pushed r down to 0.1-0.25.  The tuning lines show the phase margin
  does *not* keep growing as r falls on every sample, so pushing r down can hurt.
* **Phase is not the whole story**: on 00 and 06 many pixels are repulsive by phase while the
  twin's *mean* force (NormMean, used here only for analysis) is attractive: soft, adhesive
  domains pull on the tip for most of the cycle and push only at the bottom.
""")
code("""
a = json.load(open(ROOT / "results/c2x/offline/analysis.json", encoding="utf8"))
s = a["settling"]
print(f"settling: first line after a change / next line peak force = {s['median_ratio_first_over_second']:.2f} (median of {s['n']} pairs)")
for x in a["r_shape"][:6]:
    print(x["cond"], x["A0_nm"], "nm  r", x["r"], " margin", x["margin"], " median force", x["fmed_nN"])
""")
md("""
## 3. Measuring repulsive stability

`afmac/c2x/features.py` computes, per line and per image: maximum, median and percentile
phase, the margin 90 − max phase, the repulsive fraction, the longest run of non-repulsive
readings, the contact fraction from MaxForce, peak/median/percentile force, MinForce,
trace-retrace disagreement, amplitude error and the oscillation signature.  Coverage is
reported at three levels (100 %, 99.9 %, 99 %) and never by dropping pixels.
""")
code("""
toy = surrogate.RepToy(A_c=50*NM, mixed=0.15, seed=1)
for r in (0.6, 0.4, 0.25):
    d = toy(65*NM, r, 10.0, 1.0)
    f = features.line_features(d, A0=65*NM, A_sp=r*65*NM)
    print(f"toy r {r}: repulsive {100*f['rep_frac']:.1f} %  margin {f['margin']:6.1f} deg  peak {f['fmax']/NN:5.1f} nN")
""")
md("""
## 4. Algorithm B step by step (on the toy model)

1. climb a 1.3× amplitude ladder at r = 0.35 until a line is repulsive, then bisect twice:
   the lowest stable amplitude is where the force is lowest;
2. judge every candidate on the line *after* the setting changed (settling);
3. map r upward to the edge of the repulsive region (0.1, then 0.05 and 0.025 steps) and
   also r = 0.25 and 0.15, because force and margin are not monotonic in r;
4. kick the best point onto the attractive side for one line and require it to come back
   (bistability check);
5. try a lower gain; keep it only if the force drops and tracking holds; never above 15;
6. check 8 lines spread over the whole frame, then image with the operator guard.

**B2** differs from B in one rule.  B called a line "oscillating" when the amplitude error
was anti-correlated from pixel to pixel (lag-1 < -0.15).  On a flat sample there is nothing to
track, the error is pure noise, and noise has lag-1 near -0.3: B rejected every good setting
on flat samples and its guard kept cutting the gain.  A real feedback oscillation also makes
the error and the force blow up (8-20x), so B2 asks for both.
""")
code("""
cliff = dict(lag1=-0.42, amp_err=0.0265, fmed=574e-9)   # a line past the gain cliff (live)
flat = dict(lag1=-0.31, amp_err=0.003, fmed=20e-9)      # a flat sample at gain 10 (live)
for name, f in (("cliff", cliff), ("flat noise", flat)):
    print(f"{name:10s}  B says oscillating: {features.oscillating(f, 'lag1')}   B2 says: {features.oscillating(f, 'growth')}")
""")
code("""
ctx = engine.Ctx(surrogate.AC240, {"scan_rate": 1.0, "points": 128}, log=lambda *a: None)
res = drive.simulate(algo_b.procedure(algo_b.Config(), log=lambda *a: None), ctx, surrogate.RepToy(A_c=50*NM, seed=1))
print("chosen: A0 %.1f nm  r %.3f  gain %.1f  settled peak %.1f nN  margin %.1f deg" %
      (res["A0"]/NM, res["r"], res["gain"], res["fmax_tuning"]/NN, res["margin_tuning"]))
A = [s["A0"]/NM for s in ctx.lines]; R = [s["r"] for s in ctx.lines]; M = [s["margin"] for s in ctx.lines]
plt.figure(figsize=(6, 3.5)); plt.scatter(A, R, c=np.clip(M, -30, 30), cmap="coolwarm_r", vmin=-30, vmax=30)
plt.plot(np.array(A), R, lw=0.4, color="0.6"); plt.xscale("log"); plt.colorbar(label="margin (deg)")
plt.xlabel("A0 (nm)"); plt.ylabel("r"); plt.title("B's path on a toy sample (not the twin)"); plt.show()
""")
md("""
## 5. The probabilistic model (C)

C runs B's ladder and upward walk, then fits two Gaussian processes over (ln A0, r):
the phase margin and ln(peak force).  P(stable) = P(margin ≥ 3°) comes from the margin GP.
It proposes up to 4 points by *constrained expected improvement* (expected force decrease ×
P(stable), only where P ≥ 0.8, inside a trust region around measured stable points), and
still **chooses only among measured points**.  On A's saved lines, a GP on the continuous
margin predicted "stable" far better than logistic classification:
""")
code("""
mc = json.load(open(ROOT / "results/c2x/offline/model_comparison.json", encoding="utf8"))
print("pooled Brier score (lower is better):", {k: round(v["brier"], 3) for k, v in mc["pooled"].items()})
print("GP calibration:", [(c["bin"], c["n"], None if c["observed"] is None else round(c["observed"], 2)) for c in mc["gp_calibration"]])
""")
md("""
## 6. Running on the twin (not executed here)

```
py -3.14 -m afmac.c2x --algo B                  # an unknown sample: whatever the account is set to
py -3.14 scripts/c2x_benchmark.py --set dev --dry-run
py -3.14 scripts/c2x_analyze.py
```
""")
md("""
## 7. Live results

`results/c2x/summary.md` is regenerated by `scripts/c2x_analyze.py` from every saved run.
""")
code("""
p = ROOT / "results/c2x/summary.md"
print("\\n".join(p.read_text(encoding="utf8").splitlines()[:30]) if p.exists() else "no summary yet")
""")
code("""
for name in ("pareto.png", "hysteresis_maps.png", "matched.png", "probability_maps.png", "c_model.png",
             "images_dev.png", "images_val.png", "images_blind.png", "images_blind2.png"):
    f = ROOT / "figures/c2x" / name
    if f.exists():
        print(name); display(Image(str(f), width=900))
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
NB.parent.mkdir(exist_ok=True)
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(NB.parent)}})
nbf.write(nb, NB)
print("wrote", NB)
