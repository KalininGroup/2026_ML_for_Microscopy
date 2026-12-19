"""Build notebooks/01_demo.ipynb (one movie end to end). Run, then execute the notebook:

    scripts/py notebooks/make_demo.py
    scripts/py -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_demo.ipynb

Kept as a script so the notebook's cells are reviewed as code. Deterministic (no random numbers).
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

MOVIE = "BWPU3Z"   # smallest bond example: 220 tracks, condition C12, N = 6, dt = 1 s (~3 min fit)

cells = [
    ("md", f"""# Counting phage–LPS bonds from motion alone: one movie, end to end

Challenge 2.11 (Microscopy Hackathon 3). This notebook runs the bond model of this repository on
one example movie with known truth (**{MOVIE}**, `examples_bonds`), using the same functions as
the production scripts (`scripts/run_fit.py`, `scripts/run_decode.py`):

1. tracks → steps, noise and gap rate (`bondkin.prep`, `bondkin.nuisance`);
2. maximum-likelihood fit of the bond HMM (`bondkin.fit.fit_movie`): kon, kloss, D_anchor and the
   ladder offset δ, with each particle's mobility scale integrated out;
3. posterior of the bond count k at every position (`bondkin.fit.decode_movie`) and its
   comparison with the truth;
4. the physics read back: the mobility ladder D(k) = D_anchor/(k + δ) and the calibration of the
   posterior.

What it does **not** run (hours of CPU, see `docs/04-technical-plan.md` § 14): the LPS-depletion
profiles that split kloss into koff and kdig, the choice of N for test movies, the class
hierarchy. Those results, for all 150 movies, are shown in
[`02_results_tour.ipynb`](02_results_tour.ipynb); single tracks of this movie can be browsed
interactively in section 3, those of other movies in `docs/explorer.html`. Model:
`docs/07-model-and-methods.md`; results with every number: `docs/08-results.md`. The plots are
drawn by `bondkin.viz`.

Units: positions µm, time s, D µm²/s, rates 1/s. Run with the project interpreter
(`scripts/py`, environment `hackathon-microscopia`). The fit never reads the true bond column; it
is used only for the comparison in section 3.

Data: Conca, D. V., & Bally, M. (2026). *Questions Hackaton December 2026* [Data set]. Zenodo.
doi:10.5281/zenodo.24957323 (CC BY 4.0)."""),
    ("code", f"""import time
import numpy as np
import pandas as pd

import bondkin
from bondkin import viz
from bondkin.constants import load_constants
from bondkin.fit import fit_movie, initial_guess, posterior_movie
from bondkin.nuisance import estimate_nuisance
from bondkin.prep import prepare_movie

MOVIE = "{MOVIE}"
consts = load_constants()
movie = bondkin.load_movies("examples_bonds").set_index("movie_id").loc[MOVIE]
movie[["condition_id", "particle", "max_multivalency", "dt_s", "n_frames", "n_tracks",
       "rel_particle_conc", "rel_lps_conc"]]"""),
    ("md", """## 1. Tracks → steps, noise and gaps

Displacements are computed from the `frame` column with the movie's own `dt_s` (missing frames
make some steps span several frames). The localisation noise σ² comes from the lag-1 covariance
of the steps; the gap probability from the missing frames inside tracks."""),
    ("code", """st = prepare_movie("examples_bonds", MOVIE)
nu = estimate_nuisance(st)
print(f"{st.n_tracks} tracks, {st.n_positions:,} positions, {st.n_steps:,} steps, "
      f"dt = {st.dt_s} s, {st.censored.mean():.0%} of tracks right-censored at the movie end")
print(f"noise sigma^2 = {nu.sigma2_um2:.2e} um^2, gap probability = {nu.p_gap:.4f}, "
      f"steps spanning a gap: {(st.dframe[st.is_step] > 1).mean():.2%}")"""),
    ("md", """What the microscope gives: paths of labelled particles, each from its landing to its
last position. Tracks start throughout the movie (no track is present at frame 0) and many are
still on the surface when the movie ends (right-censored): the likelihood treats both."""),
    ("code", """viz.show(viz.movie_overview(st))"""),
    ("md", """## 2. Fit the bond model

The bond count of each particle is a continuous-time Markov chain: it gains a bond at rate
kon·(N − k), loses one at rate kloss·k, and the particle leaves from k = 1. Each step is Gaussian
with variance 2·D(k)·Δt (averaged over the step) + 2σ², with D(k) = s·D_anchor/(k + δ) and a
lognormal mobility scale s per particle (sd τ_D = 0.133, measured in WP2) that is integrated out.
N is the condition's (6 here). δ is fitted per movie, as in the submission."""),
    ("code", """N = int(movie["max_multivalency"])
delta0 = float(consts["ladder"]["delta_by_particle"][movie["particle"]])
init = initial_guess(st, N, delta0, nu.sigma2_um2, nu.p_gap, nu.D_first_um2_s,
                     consts["baseline"]["half_window_frames"],
                     consts["first_step"]["ratio_to_D_anchor"])
t0 = time.perf_counter()
fit = fit_movie(st, N, delta0, nu.sigma2_um2, nu.p_gap, consts["scale"]["tau_D"], init,
                free_delta=True)
print(f"fit in {time.perf_counter() - t0:.0f} s, converged: {fit.converged}")
pd.DataFrame({
    "estimate": [fit.kon_per_s, fit.kloss_per_s, fit.D_anchor_um2_s, fit.delta],
    "relative se (log)": [fit.se_log_kon, fit.se_log_kloss, fit.se_log_D_anchor, np.nan],
    "se": [np.nan, np.nan, np.nan, fit.se_delta],
}, index=["kon (1/s)", "kloss (1/s)", "D_anchor (um^2/s)", "delta"]).round(4)"""),
    ("md", """## 3. Bonds at every position, against the truth

The model gives, at every position, the probability of each bond count given the whole track
(`posterior_movie`: forward–backward, averaged over the particle's mobility scale). The answer
submitted is the most probable k (`k_mode`); `p_mode` is its probability. The share of positions
with exactly the right k is what the organisers' `score.py` counts (for the three bond examples
together: 0.560, `docs/08-results.md` § 1)."""),
    ("code", """t0 = time.perf_counter()
gamma = posterior_movie(st, fit)                 # P(k | track), shape (positions, N)
k_mode = gamma.argmax(1) + 1
p_mode = gamma.max(1)
k_mean = gamma @ np.arange(1, N + 1)
print(f"decoded in {time.perf_counter() - t0:.0f} s")
truth = st.bonds
share = (k_mode == truth).mean()
within1 = (np.abs(k_mode - truth) <= 1).mean()
print(f"share exact: {share:.3f}   within one bond: {within1:.3f}   "
      f"positions: {truth.size:,}")"""),
    ("md", """Where the decoder is right and where it is not: each row is a true bond count, each
column what was decoded. Errors are almost all between neighbours; the rare high counts are
pulled towards the common ones."""),
    ("code", """viz.show(viz.confusion(truth, k_mode, N))"""),
    ("md", """One track, in full: its path, the step lengths (the only input: noisy, a single
step scatters by ~100 %), and the posterior of k with the truth on top. The posterior follows
the level of the motion but smooths every change over tens of seconds and misses states that
last only a few steps: single bond changes are not visible one by one
(`docs/08-results.md` § 4)."""),
    ("code", """# the track of 100-400 positions whose true k spans the widest range
span = np.array([np.ptp(truth[st.track_slice(i)]) for i in range(st.n_tracks)])
ok = (st.n_pos >= 100) & (st.n_pos <= 400)
j = int(np.flatnonzero(ok)[np.argmax(span[ok])])
sl = st.track_slice(j)
t_s = (st.frame[sl] - st.frame[sl][0]) * st.dt_s
hit = (k_mode[sl] == truth[sl]).mean()
viz.show(viz.track_detail(
    t_s, st.x_um[sl], st.y_um[sl], gamma[sl], truth[sl],
    title=f"{MOVIE}, track {st.track_ids[j]}: {st.n_pos[j]} positions, share exact {hit:.2f}"))"""),
    ("md", """The same view, interactive, for six tracks of this movie (`bondkin.explorer`: the
page of `docs/explorer.html`, fed here with the posterior just computed). Choose a track, press
*Play* or drag the slider: the particle moves along its path, coloured by the decoded bond
count, while the posterior and the step length follow. The tracks are the six of 80–450
positions with the widest range of decoded k: illustrations, not a random sample. The LPS clock
and the submitted parameters are not shown, because this notebook does not compute them.

The view runs in the browser (plotly.js, loaded from its CDN), so it stays alive in the saved
notebook: JupyterLab shows it once the cell is run or the notebook is trusted, and so should any
front end that runs JavaScript in its outputs (VS Code; not checked). A static renderer such as
GitHub does not run it: the figure above is the static version."""),
    ("code", """from bondkin import explorer

explorer.show_posterior(
    st, gamma, label=f"{MOVIE}: fitted in this notebook (N = {N}, truth known)",
    class_label=f"{movie['condition_id']}, fitted in this notebook",
    note=f"Bond example: share of positions decoded exactly on the whole movie {share:.3f} "
         f"(fit of this notebook; the truth is used only for this comparison).")"""),
    ("md", """## 4. The physics read back

**Mobility ladder.** Grouping steps by the true bond count and dividing out the noise gives the
measured D(k); the fitted law D_anchor/(k + δ) runs through it, while the naive D_anchor/k does
not (and D(1) is about 0.8·D_anchor, not D_anchor)."""),
    ("code", """prev = np.r_[0, truth[:-1]]
use = st.is_step & (truth == prev)          # steps that start and end with the same k
d_meas = (st.r2_um2[use] - 4 * nu.sigma2_um2) / (4 * st.dt_step_s[use])
lad = (pd.DataFrame({"k": truth[use], "D": d_meas}).groupby("k")
       .agg(D_measured=("D", "mean"), steps=("D", "size")))
lad = lad[lad.steps >= 200]
lad["D_anchor/(k+delta)"] = fit.D_anchor_um2_s / (lad.index + fit.delta)
lad["D_anchor/k"] = fit.D_anchor_um2_s / lad.index
lad.round(4)"""),
    ("code", """viz.show(viz.ladder_check(lad.index.to_numpy(), lad.D_measured.to_numpy(),
                          lad.steps.to_numpy(), fit.D_anchor_um2_s, fit.delta,
                          title=f"{MOVIE}: each bond adds the same friction, plus an offset"))"""),
    ("md", """**Calibration.** When the posterior gives the decoded k a probability p, the decoded k
should be right a share p of the time."""),
    ("code", """bins = np.linspace(0, 1, 11)
idx = np.clip(np.digitize(p_mode, bins) - 1, 0, 9)
cal = (pd.DataFrame({"bin": idx, "p": p_mode, "hit": k_mode == truth}).groupby("bin")
       .agg(mean_p=("p", "mean"), share_right=("hit", "mean"), positions=("p", "size")))
cal = cal[cal.positions >= 100]
ece = np.average(np.abs(cal.mean_p - cal.share_right), weights=cal.positions)
print(f"expected calibration error: {ece:.3f}")
viz.show(viz.reliability(cal.mean_p.to_numpy(), cal.share_right.to_numpy(),
                         cal.positions.to_numpy(),
                         title=f"{MOVIE}: calibration of the bond posterior"))"""),
    ("md", """## What comes next in the full pipeline

- **Release versus cleavage.** kloss = koff + kdig is all one movie's particles can tell. Only
  cleavage consumes LPS, so the binding rate falls as the surface is depleted; the depletion
  clock c(t) measured inside the HMM (`scripts/run_profiles.py`, ~1 CPU-hour per movie) and a
  hierarchy over movies of the same condition (`scripts/run_hierarchy.py`) split kloss. This
  movie belongs to C12, where the hierarchy finds no cleavage (kdig = 0).
- **N of test movies**: fits at N = 6 and N = 18 compared by marginal likelihood
  (`scripts/run_select.py`).
- **Validation** on digital twins with known truth (`scripts/run_twin.py`,
  `scripts/run_validation.py`, `scripts/run_atlas.py`): `docs/08-results.md`.

All of these, with their figures, are in [`02_results_tour.ipynb`](02_results_tour.ipynb)."""),
]

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
            for kind, src in cells]
out = Path(__file__).with_name("01_demo.ipynb")
nbf.write(nb, out)
print(f"wrote {out}")
