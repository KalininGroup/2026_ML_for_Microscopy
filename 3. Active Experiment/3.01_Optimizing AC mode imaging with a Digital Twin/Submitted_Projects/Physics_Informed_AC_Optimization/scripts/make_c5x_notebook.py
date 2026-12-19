"""Write notebooks/C5_tip_estimation.ipynb (a beginner's walk-through) and run it.

  py -3.14 scripts/make_c5x_notebook.py
"""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "C5_tip_estimation.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))      # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))       # noqa: E731

md("""
# Challenge 5: estimating the AFM tip radius without knowing the sample

**Goal:** find the radius R of the tip apex from measurements only, whatever sample is
mounted. The full report is `docs/C5_report.md`.

Everything here runs offline, from saved twin measurements. Section 9 shows the live command.
""")
code("""
import sys, json, math
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display
from afmac.c5x import data, features, calib, models, geometry
FIG = ROOT / "results/c5x/figures"
def show(name):
    p = FIG / name
    if p.exists(): display(Image(filename=str(p)))
""")
md("""
## 1. Tip geometry and why the radius matters

- The twin's tip is a **sphere of radius R** that joins a **cone** (half-angle θ) tangentially.
- An image is not the surface itself. Every point of the image is the highest position at which
  the tip touches the surface. Mathematically this is a **dilation**:

    I(x) = max_d [ S(x − d) + P(d) ]

  Here S is the surface and P is the tip shape, measured downward from the apex (P ≤ 0, P(0) = 0).
- A blunt tip makes holes narrower and bumps wider.
""")
code("""
pix, m = 1.5625, 12
S = geometry.synthetic('particles')
x = np.arange(S.size) * pix
plt.figure(figsize=(7, 3))
plt.plot(x, S, 'k', label='surface')
for R in (3, 10, 30):
    plt.plot(x, geometry.dilate1(S, geometry.tip_profile(R, 20, pix, m)), label=f'image, tip R = {R} nm')
plt.xlabel('position (nm)'); plt.ylabel('height (nm)'); plt.legend(fontsize=8); plt.show()
""")
md("""
## 2. Adhesion: a force that grows with the tip radius

As the oscillating tip comes close to the surface, it is pulled toward it. Two contributions:
- **van der Waals:** for a sphere near a plane, F ≈ −H·R / (6 d²). The Hamaker constant H and
  the gap d are *not* known during inference.
- **water meniscus:** in ambient air a water bridge can form. Its force also grows with R.

The twin reports **MinForce**, the most attractive force of each oscillation, per pixel. At a
gentle, fixed operating point (A0 4 nm, setpoint ratio 0.5 on AC240) MinForce rises steadily with R.

**Inverse problem:** measure MinForce, then find the R that would have produced it. This needs a
**calibration curve** F(R), measured on known tips. The twin is the forward model, and tip radii
are set only inside labelled calibration runs.
""")
code("""show('force_vs_radius.png')""")
md("""
## 3. Why one number is not always enough

- **Sample effects.** On rough samples small tips read *less* attractive, so they look smaller.
  This was the original solution's failure: −27 % and −30 % on two rough lamellar samples.
- **Two adhesion states.** Large tips sometimes form a meniscus and sometimes do not. Lines then
  jump between two levels.
- **Unknown interaction constants.** The force depends on H·R, so a different Hamaker constant
  mimics a different radius. Without knowing H, one adhesion measurement cannot separate them.
  This is a genuine identifiability limit.
""")
code("""show('adhesion_states.png'); show('sensitivity.png')""")
md("""
**Sensitivity** is how much the force changes per e-fold of radius: s = d|F|/d ln R.

A measurement error σ_F becomes a radius error σ_lnR ≈ σ_F / s. A flat calibration curve means
a large radius uncertainty. This is why the stiff AC160 lever at the AC240 settings could not
resolve small tips: its curve is almost flat below 20 nm.
""")
md("""
## 4. Calibration and interpolation

1. **One number per condition.** Take the robust median of each settled line, then the median
   over lines. If two states are seen, use the meniscus state only when at least two lines
   support it.
2. **Combine samples.** Use the median of the samples whose force is within 20 % of the most
   attractive value (the "envelope"). This drops samples whose large tips stayed in the
   no-meniscus state.
3. **Make the curve monotone.** Use isotonic regression in ln R, then a shape-preserving PCHIP
   interpolant, which never overshoots between points.
4. **Invert** by root-finding. A measurement outside the calibrated range is clipped and
   flagged, never extrapolated.
""")
code("""
leg = [r for r in data.legacy_tables() if r['probe'] == 'AC240']
c = calib.build(leg, 'strong', 'envelope', 'iso_pchip')  # the old deployed-table samples, for illustration
F = -1.6
print('MinForce -1.6 nN ->', round(c.invert(F)[0], 2), 'nm;  sensitivity there', round(c.slope(c.invert(F)[0]), 3), 'nN per e-fold')
""")
md("""
## 5. Two fixes that worked, and one that did not

**Large tips: bimodal pixel forces.**
- A large tip can lose its water meniscus for part of a line. MinForce then jumps between two levels, pixel
  by pixel.
- When that happens, the estimator uses the 5 % quantile of the pixel forces. This is the meniscus level, which
  is what the calibration curve describes.

**Small tips: rescan at a smaller amplitude.**
- At A0 4 nm the curve changes by only about 0.14 nN per e-fold below 8 nm, while different samples scatter by
  about 0.2 nN.
- At A0 2 nm the curve is about twice as steep and the scatter is half as large. Estimates below 12 nm are
  therefore re-measured there.

**Rejected: a roughness correction.**
- I tried shifting the force by β × (measured image roughness), with β fitted on the training samples.
- In leave-one-sample-out tests it made the worst errors *larger*. The measured roughness depends on the tip
  too: a blunt tip smooths the image. So it is not a clean property of the sample.
""")
code("""show('selection_small_tips_ident.png')""")
md("""
## 6. Machine learning on few experiments: grouped cross-validation

- The unit of data is a **condition**: one tip on one sample. The pixels and lines of a
  condition are not independent, so they never go to different folds.
- **Leave one sample out**, **leave one family out** (all flat samples held out together, etc.)
  and **leave one radius out** test generalisation to new samples, new kinds of sample and
  new radii.
- **Gaussian process regression** predicts the *residual* ln(R_true / R_physics) with
  uncertainty. A Matérn kernel gives a smooth function of the features (log force, roughness,
  force spread, phase spread, MaxForce).
- **Tree ensembles** (extra trees, random forest, boosting) are shallow (depth ≤ 3) because
  there are only about a hundred conditions.
- Residual targets are computed **out of fold**, so a sample's own label never leaks through
  the physics estimate it is corrected from.
""")
code("""show('model_comparison.png'); show('cv_est_vs_true.png'); show('interval_coverage.png')""")
md("""
## 7. Blind tip reconstruction (geometry)

The **erosion** of the image by the tip, S_r(x) = min_d [I(x + d) − P(d)], is the highest
surface consistent with the image. Villarrubia's algorithm starts from a flat (bluntest) tip.
At every image peak it sharpens the tip as far as the image allows. The result is the bluntest
tip consistent with the image, an *outer bound* on the true tip.

It is exact only where the sample has features sharper than the tip. On flat or smooth samples
it gives no constraint. With realistic noise (0.1 nm) and 1.56 nm pixels, the apex curvature of
tips larger than a few nm is not resolved. In this solution it is therefore a consistency check,
not a second radius measurement, and it is never averaged with the force estimate.
""")
code("""show('geometry_synthetic.png')""")
md("## 8. Results")
code("""
p = ROOT / 'docs/C5_report.md'
if p.exists():
    t = p.read_text(encoding='utf8')
    display(Markdown(t.split('## 7. Blind test')[1].split('## 8.')[0] if '## 7. Blind test' in t else t[:3000]))
for f in ('sample_independence_cv.png', 'error_vs_roughness.png', 'prefixes.png', 'blind_results.png'):
    show(f)
""")
md("""
## 9. Running it on an unknown sample

```
py -3.14 -m afmac.c5x
```

The command:
- tunes the probe;
- scans a short 100 nm image at the probe's calibrated operating point, stopping early when
  stable and continuing when the adhesion is ambiguous;
- prints the radius, an empirical interval, a confidence level and any warnings.

It never reads the tip settings, never changes the sample and never requests ground-truth channels.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
NB.parent.mkdir(exist_ok=True)
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(NB.parent)}})
nbf.write(nb, NB)
print(f"wrote {NB}")
