"""Build notebooks/02_results_tour.ipynb (all results, from stored outputs). Run, then execute:

    scripts/py notebooks/make_tour.py
    scripts/py -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_results_tour.ipynb

Kept as a script so the notebook's cells are reviewed as code. The notebook refits nothing: it
reads results/tables/ (versioned) and, for F3, F4 and F14, data/processed/ (posteriors and
depletion profiles written by the pipeline). Figures are drawn by bondkin.viz, the same functions
scripts/make_figures.py publishes under docs/figures/. Section 4 also embeds the interactive
track explorer (bondkin.explorer, the page of docs/explorer.html): it recomputes the bond
posterior of the movies shown from the stored fits (data/processed/fits/v4; needs the dataset)
and checks it against the stored decode. Deterministic (jitter seed 20261217).
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

cells = [
    ("md", """# Single-bond kinetics from particle diffusion: a tour of the results

Challenge 2.11, Microscopy Hackathon 3. A phage lands on a lipid bilayer that carries the
bacterial sugar LPS, holds on to it with up to N tailspike sites (N = 6 or 18), and diffuses more
slowly the more bonds it holds. Bonds form (rate kon per free site) and are lost one at a time,
either by release (koff) or because the tailspike cleaves the LPS (kdig); with no bond left the
phage leaves. From the tracks alone we answer, for each of 150 movies, **how many bonds each
particle holds at every position** and **the movie's kon, koff, kdig and D_anchor**.

We did not train a classifier on the six example movies. We wrote down the generative model the
data follow, built its exact likelihood, and answer with the decision that is optimal for the
organisers' metric. A simulator of the same model (the *digital twin*) checks every step where
the examples cannot.

**How to read this notebook.** It refits nothing: every cell reads outputs stored by the
pipeline (`results/tables/`, `data/processed/`) and runs in seconds. Each number is flagged as
*in-sample* (tuned on the same example movies) or *validated* (twins with known truth, or movies
not used for the choice); the full record, with the command behind each number, is
[`docs/08-results.md`](../docs/08-results.md). The method on one movie, end to end, is in
[`01_demo.ipynb`](01_demo.ipynb); single tracks can be browsed interactively in section 4 (the
explorer of `docs/explorer.html`, embedded). Bond counts and rates inferred from motion are
model-based estimates:
the model is stated in [`docs/07-model-and-methods.md`](../docs/07-model-and-methods.md).

Units: positions µm, time s, D µm²/s, rates 1/s. Data: Conca, D. V., & Bally, M. (2026).
*Questions Hackaton December 2026* [Data set]. Zenodo. doi:10.5281/zenodo.24957323 (CC BY 4.0)."""),
    ("code", """import numpy as np
import pandas as pd

import bondkin
from bondkin import viz

TABLES = viz.TABLES
pd.set_option("display.precision", 3)
pd.set_option("display.width", 160)"""),

    ("md", """## 1. The experiment and the data

Fifteen experimental conditions, five movies each in `data/` (75 movies with the condition
given) and 75 blind movies in `test/` (no condition: N has to be inferred). Six more movies come
with truth: three with the bond count at every position, three with the four parameters. The
conditions vary the phage (9NA, P22), the number of sites N, the particle and LPS concentrations,
the frame interval and the localisation noise; C04, C09 and C12 share every known setting and
differ only in their hidden rates."""),
    ("code", """cond = bondkin.load_conditions()
data = bondkin.load_movies("data")
design = cond.assign(
    differs_from_reference=[viz.setting_label(c) for _, c in cond.iterrows()],
    movies_in_data=data.groupby("condition_id").size(),
    median_tracks=data.groupby("condition_id").n_tracks.median().astype(int),
    median_label_fraction=data.groupby("condition_id").label_fraction.median().round(2))
design[["particle", "max_multivalency", "rel_particle_conc", "rel_lps_conc", "dt_s", "noise",
        "differs_from_reference", "movies_in_data", "median_tracks", "median_label_fraction"]]"""),

    ("md", """## 2. The idea: invert the experiment

The bond count of a particle is a continuous-time Markov chain (gain a bond at rate kon·(N − k),
lose one at rate kloss·k with kloss = koff + kdig, leave from k = 1). Each displacement is
Gaussian with a variance set by D(k), the particle's own mobility scale, the frame interval and
the localisation noise. Forward–backward over k gives the exact likelihood of a movie's
parameters and, at every position, the posterior of the bond count."""),
    ("code", """viz.show(viz.pipeline())"""),

    ("md", """## 3. A mobility law read from the data

The naive expectation is D(k) = D_anchor/k: every bond adds the same friction. In the three
movies with true bond counts, 1/D is indeed linear in k, but with an offset: **D(k) =
D_anchor/(k + δ)**, δ ≈ 0.2–0.3. The capsid itself drags like a quarter of an anchor. Two
consequences for the answers: the mobility seen with one bond is about 0.8·D_anchor, not D_anchor
(reading it as D_anchor would cost about 0.1 in log10 in every movie), and every level of the
ladder sits lower than 1/k predicts. *In-sample*: measured on the bond examples with their truth
(WP2)."""),
    ("code", """viz.show(viz.ladder())"""),
    ("md", """Does δ depend on the phage, as the three examples suggest? Fitted freely per movie
(no truth used), it does not separate the phages, and it varies between movies of one condition
far more than its fit error. On twins with one true δ the free fit is unbiased with a spread of
0.02 (*validated*), so that variation is real, whatever its cause. The submission therefore fits
δ in every movie, which also removes the need to know the phage of a test movie."""),
    ("code", """d = pd.read_csv(TABLES / "delta_free.csv")
print(d.groupby("particle").delta.describe()[["count", "mean", "std", "min", "max"]].round(3))
viz.show(viz.delta_per_movie())"""),

    ("md", """## 4. Bonds on a real track

One long track of a bond example, with the truth. The decoder sees only the step lengths; it
follows the level of the motion, and it is honest about what it cannot see: neighbouring bond
counts differ in mobility by less than a factor two while a single step scatters by about 100 %,
so a state that lasts a few frames leaves no trace. An animated version of this figure is
`docs/figures/F3_track.gif`."""),
    ("code", """viz.show(viz.track())"""),
    ("md", """**The same view, interactive.** The cell below embeds the explorer of
`docs/explorer.html`: pick a movie and a track, press *Play* or drag the slider, and the
particle moves along its path while the posterior P(k | track), the step length and the movie's
LPS clock (section 8) follow. Eight movies, six tracks each: the three bond examples (truth
drawn in black) and, without truth, one movie each of C13 (six times more particles), C01
(N = 18), C10 (dt = 0.2 s), C11 (dt = 5 s) and an N = 18 test movie. Nothing is refitted: the
posterior is recomputed here from the stored fits and has to reproduce the stored decode (the
lines printed above the view). The tracks are the six of 80–450 positions with the widest range
of decoded k in each movie: illustrations, not a random sample.

The view runs in the browser (plotly.js, loaded from its CDN; `explorer.show(offline=True)`
embeds the library, about 5 MB), so it stays alive in the saved notebook: JupyterLab shows it
once the cell is run or the notebook is trusted, and so should any front end that runs JavaScript
in its outputs (VS Code; not checked). A static renderer such as GitHub does not run it: the
figure above is the static version."""),
    ("code", """from bondkin import explorer

explorer.show(verbose=True)"""),
    ("md", """Any of the 156 movies opens the same way, by its id, and any of its tracks by
`track_ids`. Two examples. A movie with six times more LPS (C08): up to six bonds are decoded and
the clock falls well below 1, the depletion that only cleavage causes. And one long track of the
bond example BWPU3Z (1,493 positions, longer than the tracks kept above; that movie's median
track has 1,741): the true count changes 53 times, and the posterior follows the slow level, not
the single changes."""),
    ("code", """# C08: six times more LPS
explorer.show("79CHLZ", n_tracks=3, verbose=True)"""),
    ("code", """explorer.show(("examples_bonds", "BWPU3Z"), track_ids=[209], verbose=True)"""),

    ("md", """## 5. How good are the bond counts, and why not better?

Scores by the organisers' `score.py`, unmodified, on the example movies, version by version.
The bond score jumps with the exact HMM (v1) and then stays: the later versions change the
kinetics, not the bonds."""),
    ("code", """log = viz.score_log()
print(log[["version", "bonds", "kon", "koff", "kdig", "D_anchor"]].to_string(index=False))
viz.show(viz.scores())"""),
    ("md", """**What each part of the model buys.** Refitting with one more ingredient at a time:
the measured ladder fixes D_anchor, and letting every particle have its own mobility scale
(lognormal, sd 13 %) is the largest single gain, for the bonds and for the rates. Without it a
fast particle is read as one holding fewer bonds."""),
    ("code", """viz.show(viz.ablation())"""),
    ("md", """**Why 0.56 and not 0.9.** On twins the decoder with the *true* parameters is the best
any method can do under the model (the Bayes ceiling). The real movies score what their twins
score, and fitted parameters decode as well as true ones, in every setting: the remaining errors
are a limit of the information in the motion, not of the method (*validated*; the real-movie
points are partly in-sample)."""),
    ("code", """viz.show(viz.ceiling())"""),
    ("md", """The same limit, seen as events. A bond change is "seen" if the decoded count changes
by the same sign within ±3 frames."""),
    ("code", """ev = viz.read_md_tables(TABLES / "validation_events.md")[0]
print(ev[ev.events == "all"][["data", "decoder", "movies", "n_true", "precision", "recall",
                              "f1"]].to_string(index=False))
viz.show(viz.events())"""),

    ("md", """## 6. Can the probabilities be trusted?

The answer at each position comes with a probability. Left: when the model gives its answer a
probability p, it is right a share p of the time (expected calibration error 0.016; slightly
over-confident). Right: the 90 % intervals of the parameters contain the truth in about 90 % of
the twins where a movie carries information; the misses sit in the low-information cells."""),
    ("code", """cov = pd.read_csv(TABLES / "validation_coverage.csv")
print(cov[["parameter", "data", "n", "covered", "coverage"]].to_string(index=False))
viz.show(viz.calibration())"""),

    ("md", """## 7. How many binding sites? N of the test movies

Test movies come without their condition, so N (6 or 18) is unknown. Each movie is fitted at
both values and the marginal likelihoods are compared, with prior odds from a class model built
on features that do not depend on N."""),
    ("code", """n = pd.read_csv(TABLES / "n_selection.csv")
known = n[n.n_known.notna()]
print(f"known N: {int((known.n_sites == known.n_known).sum())}/{len(known)} right "
      f"({int((known.n_equal_odds == known.n_known).sum())}/{len(known)} with equal prior odds)")
print("test movies answered:", n[n.n_known.isna()].n_sites.value_counts().to_dict())
viz.show(viz.n_selection())"""),

    ("md", """## 8. Release or cleavage?

On a single particle a bond lost by release and a bond lost by cleavage look the same: the
motion fixes only kloss = koff + kdig. They differ on the surface. **Only cleavage uses LPS up**,
so in a movie where the enzyme works the binding rate falls as the movie goes on. We measure
that clock inside the bond model, c(t) = share of LPS left, and convert its fall into kdig with a
mass balance over all particles (labelled or not).

One movie per condition class. The third panel is the control: a movie with true kdig = 0. Its
binding clock stays flat, as it should. The landing rate, a second and independent clock we had
planned to use, reads a depletion there that does not exist; it is shown, and not used."""),
    ("code", """viz.show(viz.depletion_clocks())"""),
    ("md", """All 156 movies. Depletion is measurable where many bonds are held at once (six times
more particles, or six times more LPS); at reference settings a movie uses up a few percent and
the clock alone cannot split kloss."""),
    ("code", """viz.show(viz.depletion_by_class())"""),
    ("md", """Where one movie cannot decide, the movies of its class decide together: a hierarchy
over f = kdig/(koff + kdig), with leave-one-out priors, and an answer that minimises the scorer's
expected loss (a wrong kdig = 0 costs about 2 log10 units, so zero is answered only when it is
nearly certain). The result: about half of the losses are cleavage in every class where the
enzyme works, and none in C12."""),
    ("code", """k = pd.read_csv(TABLES / "kinetics_v5.csv")
truth = bondkin.load_kinetics_truth().set_index("movie_id")
ex = k[k.movie_id.isin(truth.index)].set_index("movie_id")
rows = []
for p in ("kon", "koff", "kdig", "D_anchor"):
    floor = 1e-3 if p == "D_anchor" else 1e-4          # score.py's floors
    err = np.abs(np.log10(np.maximum(ex[p], floor)) - np.log10(np.maximum(truth[p], floor)))
    rows.append(pd.DataFrame({"parameter": p, "answered": ex[p], "true": truth[p],
                              "abs log10 error": err}))
print(pd.concat(rows).reset_index().to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("\\nkdig answered exactly 0:", int((k.kdig <= 0).sum()), "movies;",
      k[k.kdig <= 0].groupby("class").size().to_dict())
viz.show(viz.cleaved_share())"""),

    ("md", """## 9. The answers

The four parameters submitted for every movie, with 90 % intervals, by condition class (test
movies at their most probable class). The intervals of koff and kdig are wide where the surface
is barely depleted: that width is the honest statement of what one movie can tell."""),
    ("code", """print(k.groupby("set").size().to_dict(), "| N answered:",
      k.n_binders.value_counts().to_dict())
viz.show(viz.parameters())"""),

    ("md", """## 10. What this tells the experimentalist

An identifiability atlas on twins: one factor of the experiment changed at a time, and what a
single movie can then resolve. Top: the width of the 90 % range of the cleaved share f (1 = the
movie says nothing). Bottom: the bond accuracy. **To tell cleavage from release in one movie,
deplete the surface**: more phages, more LPS or a longer movie; the frame rate does not matter
for it. **To count bonds, film fast**; and with little LPS few bonds are held, so they are easy
to count. *Validated* on simulations; interactions between factors were not measured."""),
    ("code", """a = pd.read_csv(TABLES / "atlas_rows.csv")
print(a.groupby(["factor", "level"]).agg(tracks=("n_tracks", "mean"),
                                         c_end_true=("c_end_true", "mean"),
                                         f_width90=("f_width90", "mean"),
                                         bond_share_exact=("score", "mean")).round(3))
viz.show(viz.atlas())"""),

    ("md", """## 11. What we do not know

- **In-sample numbers.** δ and the particle scale spread were measured on the three bond
  examples, and the LPS inventory constant on two kinetics examples: the scores on the examples
  are partly in-sample. The twins and the leave-one-out checks are not.
- **The split of kloss.** At reference settings one movie does not separate release from
  cleavage; the answer leans on the class. A movie without cleavage hidden in a cleaving class
  would be answered about half of kloss, at a cost of about 2 log10 units for that movie. One of
  the three kinetics examples (X6BIQ3, true f = 0.73) lies outside its 90 % interval: the
  between-movie spread assumed within a class may be too narrow.
- **N where it does not show.** Where particles rarely hold more than two bonds (C14, C15) the
  motion does not fix N; the class prior decides.
- **The LPS inventory.** Its calibration and its physical bound differ by a factor 1.6.
- **The cause of two measured effects** is unknown: the slow drift of the mobility during a
  movie (up to about 8 % per hour) and the variation of δ between movies. Both are fitted, not
  explained.
- **Per event, nothing.** Dissociation versus cleavage is resolved statistically at the movie
  and class level, never for a single bond loss.

## 12. Reproduce

```bash
bash scripts/download_data.sh                 # data (Zenodo), verified
bash scripts/check_env.sh                     # environment
scripts/py -m unittest discover -s tests      # recovery tests on simulated movies
scripts/py scripts/make_figures.py --publish  # every figure of this notebook
```

The full pipeline (fits, depletion profiles, hierarchy, twins) is listed in
[`docs/04-technical-plan.md`](../docs/04-technical-plan.md) § 14; the profiles take about 180
CPU-hours."""),
]

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
            for kind, src in cells]
out = Path(__file__).with_name("02_results_tour.ipynb")
nbf.write(nb, out)
print(f"wrote {out}")
