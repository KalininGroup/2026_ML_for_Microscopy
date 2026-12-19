"""Write notebooks/starter.ipynb from the files in src/, so the notebook works in Colab on its own.

Run this again after every change in src/:  python scripts/build_notebook.py
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "17245ba6df4299aa3f13e2a8f33d9ba48a8000b4"  # DTMicroscope version this was tested with
DATA_SHA256 = "1efc91afb94d4aea54561a9511366dafed3aeb69be6f5e829119f8fd03bf0284"

INTRO = """# Where should the microscope measure next?

A starter for Hack the Microscope 2026. It connects to the DTMicroscope STEM digital twin, lets different
strategies decide where to take the next EELS spectrum, and compares them fairly: same starting points,
same number of spectra, same model, several repeats.

**Prepared before the event** (2026-12-12). See the README for what was done before and during the hackathon.

Run the cells from top to bottom. No GPU is needed. The whole notebook takes about four minutes in Colab."""

INSTALL = f"""import sys
if "google.colab" in sys.modules:
    %pip install -q pyro5 scifireaders sidpy pynsid pytemlib git+https://github.com/pycroscopy/DTMicroscope.git@{COMMIT}"""

RELOAD = """# After you change one of the files above: run its cell, then this one. Otherwise Python keeps using the old version.
import importlib, sys
for name in ("twin", "sampling", "plots", "dkl", "novelty"):
    if name in sys.modules:
        importlib.reload(sys.modules[name])"""

DOWNLOAD = f"""import hashlib, os, urllib.request
DATA = "test_stem.h5"  # 55 MB: one HAADF image (62 x 75) and one EELS spectrum per pixel
if not os.path.exists(DATA):
    urllib.request.urlretrieve("https://github.com/pycroscopy/DTMicroscope/raw/{COMMIT}/data/STEM/SI/test_stem.h5", DATA)
assert hashlib.sha256(open(DATA, "rb").read()).hexdigest() == "{DATA_SHA256}", "download is incomplete: delete the file and run this cell again"
print("data ready")"""

CONNECT = """from twin import ArrayTwin, StemServerTwin, start_stem_server

if "server" not in globals() or server.poll() is not None:  # do not start a second server
    server = start_stem_server()
twin = StemServerTwin(os.path.abspath(DATA))  # starts the server and loads the data: about a minute and a half in Colab
image, spectra, energy = twin.overview(), twin.full_spectra_for_scoring(), twin.energy
print("image", image.shape, "| spectra", spectra.shape, "| energy", energy[0].round(2), "to", energy[-1].round(2), "eV")"""

LOOK = """import matplotlib.pyplot as plt
import sampling, plots

BAND = (0.35, 0.55)  # eV. The tutorial calls this the dipole mode; 0.60-0.75 is the edge mode, 0.80-1.00 the bulk mode
measure_property = sampling.band_sum(energy, *BAND)

row, col = 25, 60
spectrum = twin.measure(row, col)
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.4))
left.imshow(image, cmap="gray"); left.plot(col, row, "o", color="#f47230", markeredgecolor="white", markersize=9); left.set_title(f"Overview image, pixel ({row}, {col}) marked"); left.axis("off")
right.plot(energy, spectrum, color="#257de0", linewidth=1); right.axvspan(*BAND, color="#257de0", alpha=0.1, linewidth=0); right.set_title("Spectrum at that pixel (shaded: the band we sum)"); right.set_xlabel("Energy (eV)")
plt.show()
print("property at this pixel:", round(measure_property(spectrum)))"""

LIVE = """# One run on the live twin: every spectrum below is requested from the server, one at a time
before = twin.n_measured
live = sampling.run_experiment(twin, measure_property, "uncertainty", n_seed=10, budget=30)
print("spectra requested from the server:", twin.n_measured - before)
plots.maps(image, live);"""

COMPARE = """# The comparison uses a copy of the same data in memory, because it repeats the experiment many times
table, runs = sampling.compare(lambda: ArrayTwin(image, spectra, energy), measure_property, n_seed=10, budget=60, seeds=range(10))
print(plots.table_text(table))
plots.learning_curves(runs, "rmse")
plots.learning_curves(runs, "gap");"""

OWN = """## Make it yours

| To change | Do this |
|---|---|
| The data | `ArrayTwin(image, spectra, energy)` with any image and one spectrum per pixel |
| What is measured | write a function that turns one spectrum into one number, and use it as `measure_property` |
| How the next point is chosen | add a rule to `choose_next` in `sampling.py` and its name to `STRATEGIES` |
| The model | pass `make_model=YourModel`, a class with `fit(x, y)` and `predict(x)` returning mean and standard deviation |
| The microscope | write a class with `overview()`, `measure(row, col)`, `n_measured` and `full_spectra_for_scoring()` |

Rule for fair results: `full_spectra_for_scoring()` is the hidden answer. Use it only to compute the error, never to choose a point."""

DKL_TEXT = """## Optional: deep kernel learning

The model of the DTMicroscope tutorial (gpax). gpax does not import with the numpyro version in Colab;
`dkl.py` contains the fixes. It takes about seven minutes on a Colab CPU, and one run proves little:
the same seed gave errors from 0.50 to 0.75 on three machines. Set `RUN_DKL = True` to try it."""

DKL = """RUN_DKL = False
if RUN_DKL:
    if "google.colab" in sys.modules:
        %pip install -q gpax
    from dkl import DKLModel
    deep = sampling.run_experiment(ArrayTwin(image, spectra, energy), measure_property, "uncertainty", n_seed=10, budget=30, make_model=DKLModel, make_features=sampling.patch_pixels)
    same = sampling.run_experiment(ArrayTwin(image, spectra, energy), measure_property, "uncertainty", n_seed=10, budget=30)
    print("map error, relative | DKL:", round(deep.rmse[-1] / deep.truth.std(), 3), "| GP:", round(same.rmse[-1] / same.truth.std(), 3))"""

STOP = """server.terminate()  # stop the microscope server when you are done"""


NOVELTY_INTRO = """# Challenge 3.14: novelty or artifact?

Active-learning loops run into unexpected measurements. Some are new physics, others are noise or artifacts.
Challenge 3.14 (Yongtao Liu, ORNL) asks for a way to tell them apart inside the loop.

Sections 2-4 connect our loop (`sampling.py`) to the challenge's simulator, `mexpsimu`. Section 5 adds four checks
(`novelty.py`) that decide, measurement by measurement, whether an odd curve is new physics or an artifact.
Sections 6-8 check the instrument itself (a tip that stays weak) and try the checks on the PTO data sets.
Section 9 replays one low current trace with three hidden causes.
Before kickoff we prepared the interface, sampler, plots and the first three local checks. The repeat and tip
checks, validation and matched simulations were added during the event. See the README for contributions.

Run the cells from top to bottom. No GPU is needed."""

NOVELTY_INSTALL = """import sys
if "google.colab" in sys.modules:
    %pip install -q mexpsimu==0.1.1"""

NOVELTY_CONNECT = """import numpy as np
import matplotlib.pyplot as plt
import mexpsimu
import sampling, plots, novelty
from twin import ArrayTwin, MexpsimuTwin

print("data sets:", mexpsimu.list_presets())
twin = MexpsimuTwin("artificial_defect_cAFM")  # conductive AFM: one current-voltage curve per pixel
image, curves, voltage = twin.overview(), twin.full_spectra_for_scoring(), twin.energy
print("image", image.shape, "| curves", curves.shape, "| bias", voltage[0], "to", voltage[-1], "V")"""

NOVELTY_LOOK = """# Two measurements: one on a bright line of the image (a grain boundary), one on the background
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.4))
left.imshow(image, cmap="gray"); left.set_title("Overview image"); left.axis("off")
for (row, col), color, name in [((14, 10), "#f47230", "bright line"), ((40, 30), "#257de0", "background")]:
    left.plot(col, row, "o", color=color, markeredgecolor="white", markersize=9)
    right.plot(voltage, twin.measure(row, col), color=color, linewidth=1, label=f"{name} ({row}, {col})")
right.set_xlabel("Bias (V)"); right.set_ylabel("Current (A)"); right.legend(); right.set_title("Current-voltage curves")
plt.show()"""

NOVELTY_ANSWER = """# The number each measurement gives: log10 of the mean current between 1.0 and 1.25 V
band = (voltage >= 1.0) & (voltage <= 1.25)
measure_property = lambda curve: float(np.log10(max(curve[band].mean(), 1e-13)))

# Scoring only: the full map that the loop must not see. Never use it to choose a point.
# The data already hide one round spot near (20, 35). We hide two more, also invisible in the image:
# one that conducts (20 times the current at its centre) and one that insulates (a tenth), fading out with distance.
EXTRA = [(34, 15, 3, 20.0), (12, 18, 3, 0.1)]  # (row, col, radius, factor at the centre)
make_twin = lambda: novelty.plant_regions(ArrayTwin(image, curves, voltage), EXTRA)[0]
planted, extra_masks = novelty.plant_regions(ArrayTwin(image, curves, voltage), EXTRA)
rows, cols = np.indices(image.shape)
regions = {"given spot": (rows - 20) ** 2 + (cols - 35) ** 2 <= 4 ** 2, "conducting": extra_masks[0], "insulating": extra_masks[1]}
truth_map = np.array([[measure_property(c) for c in row] for row in planted.full_spectra_for_scoring()])

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6))
left.imshow(image, cmap="gray"); left.set_title("What the loop sees"); left.axis("off")
shown = right.imshow(truth_map); right.set_title("log10 mean current, 1.0-1.25 V"); right.axis("off")
for mask in regions.values():
    right.contour(mask, levels=[0.5], colors="white", linewidths=1)
fig.colorbar(shown, ax=right, shrink=0.8)
plt.show()"""

NOVELTY_COMPARE = """SEEDS = range(6)  # runs per strategy; range(100, 200) gives the numbers in the README (roughly half an hour in Colab)

# No artifacts yet: how often does each strategy measure inside the three hidden regions?
table, runs = sampling.compare(make_twin, measure_property, n_seed=10, budget=40, seeds=SEEDS)
print(plots.table_text(table))
print("Measurements 1-10 are the random starting points that all strategies share; the strategy chooses from 11 on.")
for strategy, group in runs.items():
    for name, mask in regions.items():
        first = [next((i + 1 for i, (r, c) in enumerate(run.measured) if mask[r, c]), None) for run in group]
        print(f"{strategy:12s} {name:11s} measured in {sum(f is not None for f in first)} of {len(group)} runs, first at measurement {first}")
plots.learning_curves(runs, "rmse");"""

NOVELTY_CHECKS = """## 5. Novelty or artifact: four checks inside the loop

Real instruments add artifacts. `novelty.ArtifactTwin` adds one to 5% of the measurements, at random, and keeps a
label for scoring: a **spike** (1-3 points jump up), a **flat top** (the amplifier saturates), **lost contact** (only
noise is left) or a **noise burst**. Measuring the same point again draws again, as on a real microscope.

`novelty.run_checked` is our loop with these checks on every measurement:

1. **Shape** (costs nothing): a curve that no physical current-voltage curve looks like (spike, flat top, noise burst)
   is an artifact. A curve that does not rise could be a bad contact or a real insulating spot, so it goes to check 3.
2. **Surprise**: a value more than 3 standard deviations from the model's prediction goes to check 3.
3. **Ask the neighbours** (costs 1-2 measurements): if a neighbour is closer to the odd value than to the model's
   prediction there, the odd point is novelty, and the next 4 measurements map the area around it.
4. **Measure it again** (costs 1 measurement), when no neighbour agrees: an artifact does not repeat, a real feature
   one pixel wide does. A point that repeats is kept as **one pixel**, with no follow-up, because its neighbours showed
   it does not spread. A point that does not repeat was an artifact; the clean second reading goes into the model
   instead. If the second reading is itself flagged, it settles nothing and the point is kept as **unconfirmed**.

Artifacts are kept out of the model. Every extra measurement counts in the same budget of 50. One limit of this test:
the simulator replays recorded curves, so a recorded curve always repeats exactly. Measuring again can catch the
artifacts we add, but not an artifact that is already in the recording."""

NOVELTY_CALIBRATE = """# The shape check's thresholds were set on the 2,500 recorded curves before any comparison was run
flat = curves.reshape(-1, curves.shape[-1])
print(f"recorded curves flagged: {sum(novelty.check_shape(c) is not None for c in flat)} of {len(flat)}")
rng = np.random.default_rng(0)
for kind in novelty.ARTIFACT_KINDS:
    caught = np.mean([novelty.check_shape(novelty.corrupt(c, kind, rng)) is not None for c in flat])
    print(f"{kind:13s} added to every curve: flagged in {caught:.1%}")

# One background curve with each kind of artifact
fig, axes = plt.subplots(1, 4, figsize=(13, 2.8), sharex=True)
for ax, kind in zip(axes, novelty.ARTIFACT_KINDS):
    corrupted = novelty.corrupt(curves[40, 30], kind, np.random.default_rng(1))
    ax.plot(voltage, curves[40, 30] * 1e12, color="#257de0", linewidth=1, label="recorded")
    ax.plot(voltage, corrupted * 1e12, color="#e0245e", linewidth=1, label="with artifact")
    ax.set_title(f"{kind}: {novelty.check_shape(corrupted)}"); ax.set_xlabel("Bias (V)")
axes[0].set_ylabel("Current (pA)"); axes[0].legend(fontsize=8)
plt.show()"""

NOVELTY_CHECKED = """from collections import Counter

table_checked, runs_checked = novelty.compare_checked(make_twin, measure_property, list(regions.values()),
                                                     n_seed=10, budget=40, seeds=SEEDS)
print("No artifacts (section 4), map error, relative:", {s: round(row["final_rmse_relative"], 3) for s, row in table.items()})
print(novelty.decision_table_text(table_checked, list(regions)))

# Never throw away new physics: clean measurements inside a hidden region that were called artifacts
checked = [(r, c, d, kind) for group in runs_checked["artifacts + checks"].values() for run in group
           for (r, c), d, kind in zip(run.measured, run.decisions, run.artifacts)]
print("Clean measurements inside a hidden region called artifact:",
      sum(d == "artifact" and kind is None and any(m[r, c] for m in regions.values()) for r, c, d, kind in checked))
jumps = curves[..., -1] > 3 * np.maximum(curves[..., np.abs(voltage - 1.05).argmin()], 1e-13)  # shoot up after 1.1 V
false_alarms = [(r, c) for r, c, d, kind in checked if d == "artifact" and kind is None]
print(f"Normal curves called artifact: {len(false_alarms)} times, on {len(set(false_alarms))} different pixels; "
      f"{sum(jumps[r, c] for r, c in false_alarms)} of the times on one of the {jumps.sum()} recorded curves that shoot up after 1.1 V")
one_pixel = [(r, c) for group in runs_checked["artifacts + checks"].values() for run in group
             for (r, c), d, role in zip(run.measured, run.decisions, run.roles) if d == "one pixel" and role != "repeat"]
print(f"Kept as one pixel: {len(one_pixel)} times, on {len(set(one_pixel))} different pixels; "
      f"{sum(jumps[r, c] for r, c in one_pixel)} of the times on a curve that shoots up after 1.1 V")
print("Artifacts that reached the model, (kind, decision): count:",
      dict(Counter((kind, d) for r, c, d, kind in checked if kind is not None and d != "artifact")))

fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
for ax, strategy in zip(axes, ("random", "spread")):  # the first run (seed 0) of each
    novelty.plot_decisions(runs_checked["artifacts + checks"][strategy][0], truth_map, ax, regions.values())
plt.show()"""

NOVELTY_NEXT = """## What this shows, and what to try next

Numbers from the run above, made on a laptop (Colab can differ in the third decimal): 6 runs per strategy, 50
measurements each, 5% of them with an artifact. With so few runs a difference of a few hundredths can be chance, so the
last column pairs each checked run with the plain run of the same seed. The README has the same comparison with 100 new
runs per strategy; trust those numbers more.

- **No normal curve was thrown away in these runs** (in the README's 400 runs: 3 of 18,924). Before "measure it again" was
  added, 11 normal curves were called artifacts here; now none are. Measuring a lone odd point again kept 11 as "one pixel" (on 5 different pixels; 8 of the 11 are
  curves that shoot up after 1.1 V). No clean measurement inside a hidden region was called an artifact either.
- **The checks catch most artifacts.** 46 of the 52 were caught (README: 92%), most by the shape check, which costs no measurement.
  Of the 6 that reached the model, 3 were called novelty (two noise bursts, one lost contact) and 3 were kept as
  "unconfirmed". These 3 are one coincidence seen three times: in the run with seed 4 a lost contact was followed, at
  its second reading, by a flat top, and in one run every strategy gets its artifacts from the same random draws.
- **With 6 runs, the map gets clearly better only with spread.** Relative map error for random / spread / uncertainty / ucb:
  no artifacts 0.821 / 0.840 / 0.862 / 1.079; with artifacts 0.885 / 0.906 / 0.920 / 1.201; with artifacts and the
  checks 0.852 / 0.817 / 0.913 / 1.160. Paired by seed, only spread is clearly lower (-0.089 ± 0.033, lower in 5 of 6
  runs); for the others the change is within run-to-run chance here. With the README's 100 runs per strategy it is also
  clear for random and uncertainty.
- **Measuring again costs a little map accuracy.** In the README's runs the map error is 0.01 to 0.03 higher than without
  this step, and a few more artifacts get through.
- **The two regions we added were seldom confirmed** (once each). Their effect fades from the centre, so most of their
  points were less than 3 standard deviations from the model; the ones that were measured went into the model as
  normal measurements.
- **The checks cost measurements.** Over the 24 runs, asking the neighbours took 87 measurements and measuring again
  20, about 4.5 of every 50. Those are missing from the search: the added regions were reached less often in some cases
  (random, conducting: 1 run instead of 3; spread, insulating: 1 run instead of 4).

Ideas to try next:
1. Notice weaker regions: a lower surprise threshold, for example `novelty.compare_checked(..., z=2.0)`, at the cost of
   more neighbour measurements.
2. Test "measure again" where the noise is real. In this simulator a recorded curve repeats exactly, so this step
   cannot catch an artifact that is already in the recording, nor tell whether the curves that shoot up after 1.1 V
   are real.
3. Section 6 tests a sudden drop and section 8 tests gradual loss. Try correlated noise next.
   A weak tip can stay weak across many readings, as observed by
   [Jiang et al. (2019)](https://doi.org/10.3390/ma12030459).

Section 7 tries the PTO data sets. Their curves are loops, so it uses a different shape check."""


TRANSFER = """## 6. When neighbouring pixels share an instrument fault

A persistent sensitivity drop can masquerade as an insulating region. Revisit an earlier conductive
site after at least eight measurements. If its current has more than halved, check another site.
If both fail, stop and exclude the last batch from the final fit. Each check consumes a measurement.
Here we use a simulated tenfold attenuation at call 15 with small gain fluctuations. This is a
demonstration on one seed. See the repository's results/transfer.csv for the paired benchmark."""

TIP_DEMO = """from transfer import TipReplay, ReferenceGuard, cyclic_check, loop_span

for protection in (None, ReferenceGuard()):
    stream = TipReplay(make_twin(), onset=15, gain=0.1, seed=0)
    demo = novelty.run_checked(stream, measure_property, "spread", guard=protection)
    print("reference checks" if protection else "ordinary checks",
          "| calls", len(demo.roles), "| alarm", protection.alarm if protection else None,
          "| post-fault curves in final fit", demo.used[14:].sum(),
          "| relative error", round(demo.rmse / demo.truth.std(), 3))"""

PTO_DEMO = """# PTO sweeps cycle back and forth. Compare matching phases and map the 5–95% span.
# Only the first overview channel is available to the acquisition policy.
for preset in ("PTO_BEPS_1d3um", "PTO_BEPS_1d7um", "PTO_BEPS_3um"):
    pto = MexpsimuTwin(preset, channel="image")
    stream = novelty.ArtifactTwin(pto, rate=0.05, seed=0)
    demo = novelty.run_checked(stream, loop_span, "spread", shape_fn=cyclic_check(pto.energy))
    print(preset, "| calls", len(demo.roles), "| relative error", round(demo.rmse / demo.truth.std(), 3))"""


DRIFT_NOTE = """## 8. Can we spot gradual loss without checking a healthy tip so often?

Compare the original fixed schedule with an adaptive check, using the same 10 seed sites
and 50-call cap. A series of unexpectedly low currents requests an earlier reference check.
Two reference sites below 82% of their original currents trigger a warning. Only two drops
below 50% stop the scan. A warning alone leaves the data in the model.

This is a single replay with a 20-call linear ramp starting at call 15. The dashed line
is the simulated onset, available only for plotting. See docs/drift.md for paired runs,
including late failures and stable scans with transient artifacts."""

DRIFT_DEMO = """from transfer import DriftGuard

fig, ax = plt.subplots(figsize=(10, 3.5))
labels = []
for scenario, gain in [("Stable", 1.), ("30% loss", .70), ("60% loss", .40)]:
    for policy, detector in [("fixed", ReferenceGuard()), ("adaptive", DriftGuard())]:
        stream = TipReplay(make_twin(), onset=15, gain=gain, seed=0, ramp_calls=20)
        result = novelty.run_checked(stream, measure_property, "spread", guard=detector)
        y = len(labels)
        refs = np.flatnonzero(np.array(result.roles) == "reference") + 1
        labels.append(f"{scenario} • {policy} ({len(refs)} probes)")
        ax.hlines(y, 1, len(result.roles), color="#a6b8cc")
        ax.scatter(refs, np.full(len(refs), y), s=32, color="#135a78", label="Reference" if y == 0 else None)
        warning = getattr(detector, "warning", None)
        if warning and warning != detector.alarm:
            ax.scatter(warning, y, marker="^", s=95, color="#e59b14", label="Warning")
        if detector.alarm:
            ax.scatter(detector.alarm, y, marker="X", s=100, color="#b33231", label="Stop")
ax.axvline(15, color="#667889", ls="--", lw=1, label="Ramp begins on fault runs")
ax.set(yticks=range(len(labels)), yticklabels=labels, xlabel="Measurement number", xlim=(0, 51))
ax.invert_yaxis()
handles = dict(zip(*ax.get_legend_handles_labels()[::-1]))
ax.legend(handles.values(), handles.keys(), loc="lower center", bbox_to_anchor=(.5, 1), ncol=4)
fig.tight_layout()
plt.show()"""


def _module_cells(names):
    return [new_code_cell(f"%%writefile {name}\n" + (ROOT / "src" / name).read_text(encoding="utf8").rstrip()) for name in names]


def _finish(cells):
    for i, cell in enumerate(cells):
        cell["id"] = f"cell-{i:02d}"  # fixed ids: building twice gives the same file
    meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
    return new_notebook(cells=cells, metadata=meta)


MATCHED_INTRO = """## 9. Same low reading, three causes

What if a local insulating patch, a single bad reading, and a failing tip all give *exactly the same* current curve?
The simulator verifies equality of all 128 values at call 11, and of all ten preceding curves. The local and
adaptive checks have the same 50-call budget. Only the adaptive version can revisit reference sites to check the instrument.

Try seed 32400 for the first random start, 32407 for a missed patch, or 32408 for a delayed stop.
Set gain to 0.7 to try a milder 30% loss. The end-of-scan labels can differ from what the controller believed at call 11.
The published comparison uses 200 matched starts at gain 0.1. One example cannot estimate a detection rate."""

MATCHED_CODE = """import three_causes_replay as matched
importlib.reload(matched)
seed, gain = 32400, 0.1
rows = matched.trial((seed, "random"), gain=gain)
print("Cause     Policy     log10(I)   Final label at 11    Warning    Stop    Calls")
for r in rows:
    print(f"{r['cause']:<10}{r['method']:<11}{r['log_current']:7.3f}    {r['final_decision']:<19}"
          f"{str(r['warning'] or '–'):<11}{str(r['stop'] or '–'):<8}{r['calls']}")
print("Control = no change. A warning alone keeps the observations. A stop removes the suspect batch.")"""


def matched_cell():
    # The notebook writes the simulator modules into its own working directory.
    # Reuse the experiment code without the repository paths and batch runner.
    source = (ROOT / "experiments" / "same_reading.py").read_text()
    body = source[source.index("from twin import"):source.index('if __name__ == "__main__":')]
    return new_code_cell("%%writefile three_causes_replay.py\nimport numpy as np\nfrom functools import lru_cache\n" + body.rstrip())


def build_novelty():
    """notebooks/novelty_3_14.ipynb: challenge 3.14 on the mexpsimu simulator."""
    cells = [new_markdown_cell(NOVELTY_INTRO), new_markdown_cell("## 1. Set up"), new_code_cell(NOVELTY_INSTALL)]
    cells += _module_cells(("twin.py", "sampling.py", "plots.py", "novelty.py"))
    cells += [
        new_code_cell(RELOAD),
        new_markdown_cell("## 2. Connect to the simulator"), new_code_cell(NOVELTY_CONNECT), new_code_cell(NOVELTY_LOOK),
        new_markdown_cell("## 3. The answer (for scoring only)"), new_code_cell(NOVELTY_ANSWER),
        new_markdown_cell("## 4. Does the loop find the hidden regions?"), new_code_cell(NOVELTY_COMPARE),
        new_markdown_cell(NOVELTY_CHECKS), new_code_cell(NOVELTY_CALIBRATE), new_code_cell(NOVELTY_CHECKED),
        new_markdown_cell(NOVELTY_NEXT), new_markdown_cell(TRANSFER),
        *_module_cells(("transfer.py",)), new_code_cell("import transfer, importlib\nimportlib.reload(transfer)"),
        new_code_cell(TIP_DEMO), new_markdown_cell("## 7. Transfer to cyclic PTO measurements"), new_code_cell(PTO_DEMO),
        new_markdown_cell(DRIFT_NOTE), new_code_cell(DRIFT_DEMO),
        new_markdown_cell(MATCHED_INTRO), matched_cell(), new_code_cell(MATCHED_CODE),
    ]
    return _finish(cells)


NOTEBOOKS = {"starter.ipynb": "build", "novelty_3_14.ipynb": "build_novelty"}


def build():
    cells = [new_markdown_cell(INTRO), new_markdown_cell("## 1. Set up"), new_code_cell(INSTALL)]
    cells += _module_cells(("twin.py", "sampling.py", "plots.py", "dkl.py"))
    cells += [
        new_code_cell(RELOAD), new_code_cell(DOWNLOAD),
        new_markdown_cell("## 2. Connect to the simulated microscope"), new_code_cell(CONNECT), new_code_cell(LOOK),
        new_markdown_cell("## 3. Let the model choose where to measure"), new_code_cell(LIVE),
        new_markdown_cell("## 4. Is it better than simple rules?\n\n`random`: any pixel. `spread`: an even grid. `uncertainty`: where the model is least sure. `ucb`: where the signal may be strongest."),
        new_code_cell(COMPARE), new_markdown_cell(OWN), new_markdown_cell(DKL_TEXT), new_code_cell(DKL), new_code_cell(STOP),
    ]
    return _finish(cells)


if __name__ == "__main__":
    (ROOT / "notebooks").mkdir(exist_ok=True)
    for file_name, builder in NOTEBOOKS.items():
        target = ROOT / "notebooks" / file_name
        # Preserve the existing notebook line endings across Windows and macOS builds.
        newline = "\r\n" if target.exists() and b"\r\n" in target.read_bytes() else "\n"
        with target.open("w", encoding="utf-8", newline=newline) as handle:
            nbformat.write(globals()[builder](), handle)
        print("wrote", target)
