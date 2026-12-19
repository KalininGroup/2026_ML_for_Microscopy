# Problem 2.11 — Single-Bond Kinetics from Particle Diffusion

Work on challenge **2.11** of the *Machine Learning for Microscopy Hackathon 3*
(15–17 December 2026), track *Physics Discovery*.

> **What the team submitted from this folder: v3c.** This folder is the team's **second solution**. Its submitted
> answers are in [`v3c_submission/`](v3c_submission/): the bonds, `D_anchor`, `kon` and the sum `koff + kdig` of
> this model at commit `0431caa`, with the split of the sum into `koff` and `kdig` and the `N` of the test movies
> from the rules of [`v1_hmm/`](../v1_hmm/). The main solution is [`v6_hmm/`](../v6_hmm/), and the summary of the
> whole project is [`summary/SUMMARY.md`](../summary/SUMMARY.md).
>
> The rest of this README describes the model and its **later version, called v5 here**, which has its own split
> of `koff` and `kdig`. Its answers are in `submission/` and **were not submitted**. This "v5" is the fifth version
> of this model; it is not [`v5_hmm/`](../v5_hmm/) of the main line.

> **The goal in one sentence:** from the trajectories of P22 and 9NA bacteriophages on an
> LPS-containing lipid bilayer, infer **how many phage–LPS bonds each particle holds at every
> moment**, and from that the **single-bond kinetics** — binding (kon), release (koff), enzymatic
> cleavage (kdig) — and the one-bond mobility (D_anchor), from particle motion alone.

![A phage diffusing on the membrane: its path coloured by the decoded bond count, and the true and decoded bond counts against time](docs/figures/F3_track.gif)

*One real track of a bond example (truth known). Every bond slows the phage down, so its motion
counts them; the decoded count follows the level of the motion and misses states that last only a
few frames.*

**See it:** the results as figures, [below](#the-results-in-figures) · the method on one movie,
[`notebooks/01_demo.ipynb`](notebooks/01_demo.ipynb) · all results with their figures,
[`notebooks/02_results_tour.ipynb`](notebooks/02_results_tour.ipynb) · single tracks, their
posterior and the movie's LPS clock in the interactive explorer,
[`docs/explorer.html`](docs/explorer.html) (open the file in a browser; GitHub shows its source);
the same explorer is embedded in both notebooks.

- Official statement (Miro card and dataset README, verbatim) and our reading:
  [`docs/00-problem-statement.md`](docs/00-problem-statement.md)
- Challenge contact: Horacio Andrés Vargas Guzman (ICMAB) — hguzman@icmab.es
- Board: [Miro · Microscopy Hackathon 3](https://miro.com/app/board/uXjVH5mMH78=/?share_link_id=878404743989)
  · organisers' repository: [`KalininGroup/2026_ML_for_Microscopy`](https://github.com/KalininGroup/2026_ML_for_Microscopy)

## What is asked, concretely

For each of 150 movies (75 in `data/`, 75 blind in `test/`; 56 million positions in total):

1. the bond count k ∈ {1…N} at **every position** of every track (N = 6 or 18);
2. the movie's **kon, koff, kdig** (1/s) and **D_anchor** (µm²/s).

The organisers' `score.py` scores the share of positions with exactly the right bond count and
the mean absolute log10 error of each parameter. Ground truth is available only for six example
movies (three with bond counts, three with parameters).

## Results

The approach, in one line: write the physics down as a generative model (bond count as a
continuous-time Markov chain, mobility D(k) = D_anchor/(k + δ), a mobility scale per particle,
localisation noise, missing frames) and invert it exactly with a hidden Markov model fitted per
movie; split loss into release and cleavage through the LPS depletion that only cleavage causes;
validate every step on a digital twin with known truth. Full account with every number, its
command and its in-sample flag: [`docs/08-results.md`](docs/08-results.md). Summary of this model alone:
[`deliverables/summary.md`](deliverables/summary.md) (the summary of the project is
[`summary/SUMMARY.md`](../summary/SUMMARY.md)).

Organisers' `score.py` on the example movies (bonds: share of positions exact; parameters: mean
|log10 error|; partly in-sample, three movies each):

| version | bonds | kon | koff | kdig | D_anchor |
|---|---|---|---|---|---|
| v0 baseline (windowed D on the ladder) | 0.424 | 0.165 | 0.285 | 0.462 | 0.023 |
| **v3c, submitted** ([`v3c_submission/`](v3c_submission/): this model, with the split of v1) | **0.560** | 0.011 | **0.081** | **0.038** | **0.004** |
| v5, the later version (`submission/`, not submitted: its own split) | **0.560** | **0.005** | 0.110 | 0.077 | **0.004** |

The two last rows have the same scores for the bonds and `D_anchor`. They differ in `kon` and in the split of
`koff` and `kdig`.

What the data showed:

- Each bond slows the phage by D(k) = D_anchor/(k + δ), not by 1/k; δ ≈ 0.2 (0.23 pooled on the
  bond examples; fitted per movie, median 0.24).
- Particles are individuals (own mobility, sd 0.13; own rates): modelling this is the largest gain.
- Bonds sit at the information limit: twins decoded with their true parameters score the same;
  four in five individual bond changes are not visible one by one, and the posterior is calibrated.
- LPS depletion measured per movie (c(T) 0.47–1.00) separates cleavage from release: about half
  of the losses are cleavage wherever the enzyme acts, none in condition C12.
- N (6 or 18) of the test movies chosen by evidence: right in 81/81 movies of known N.
- To separate cleavage from release in one movie, deplete the surface (6× phages narrows the
  90 % range of the cleaved share from 0.80 to 0.34); to count bonds, film fast (0.70 exact at
  dt = 0.2 s, 0.42 at 5 s).

### The results in figures

All figures are drawn by `bondkin.viz` and regenerated with
`scripts/py scripts/make_figures.py --publish` (versioned copies in
[`docs/figures/`](docs/figures/)); each states its counts and whether it is in-sample.

**The approach.** Tracks → generative model → exact likelihood → posterior and decisions, with a
digital twin checking every step.

![F1: pipeline from tracks to bonds and rates, with the digital twin loop](docs/figures/F1_pipeline.png)

**A mobility law read from the data.** 1/D is linear in the bond count with an offset δ: the
one-bond mobility is about 0.8·D_anchor, not D_anchor.

<img src="docs/figures/F2_ladder.png" alt="F2: D(1)/D(k) against k on the three bond examples, with the 1/k law" width="560">

**Bonds on a real track**, with the truth: path, step length, true and decoded bond count.

![F3: one bond-example track](docs/figures/F3_track.png)

**Release or cleavage.** Only cleavage uses LPS up, so binding slows as the surface is depleted.
The third panel is the control without cleavage: the binding clock stays flat, while the landing
clock (planned as a second clock) reads a depletion that is not there, and is not used.

![F4: share of LPS left from the binding and landing clocks, one movie per condition class](docs/figures/F4_depletion_clocks.png)

**Why to trust it.** Bond accuracy equals the Bayes ceiling of the model in every setting
(twins with known truth), and the posterior is calibrated.

<img src="docs/figures/F5_ceiling.png" alt="F5: share exact on twins with true and fitted parameters and on the real examples, per setting" width="620">

![F6: reliability of the bond posterior and interval coverage on twins](docs/figures/F6_calibration.png)

**What it tells the experimentalist.** To separate cleavage from release in one movie, deplete
the surface; to count bonds, film fast.

![F7: identifiability atlas, one factor of the experiment at a time](docs/figures/F7_atlas.png)

| Figure | Content |
|---|---|
| [F1](docs/figures/F1_pipeline.png) | pipeline with the twin loop |
| [F2](docs/figures/F2_ladder.png) | mobility ladder D(k) = D_anchor/(k + δ) |
| [F3](docs/figures/F3_track.png) · [animated](docs/figures/F3_track.gif) | one real track: path, steps, true and decoded k |
| [F4](docs/figures/F4_depletion_clocks.png) | LPS depletion c(t): binding clock (used) and landing clock (rejected) |
| [F5](docs/figures/F5_ceiling.png) | bond accuracy against the Bayes ceiling, per setting |
| [F6](docs/figures/F6_calibration.png) | calibration of the bond posterior; interval coverage |
| [F7](docs/figures/F7_atlas.png) | identifiability atlas and advice for the experiment |
| [F8](docs/figures/F8_parameters.png) | submitted kon, koff, kdig, D_anchor per movie with 90 % intervals |
| [F9](docs/figures/F9_scores.png) | scores on the examples, version by version |
| [F10](docs/figures/F10_ablation.png) | ablation: what each part of the model buys |
| [F11](docs/figures/F11_delta.png) | the ladder offset δ per movie |
| [F12](docs/figures/F12_events.png) | single bond changes: precision, recall, F1 (real and twins) |
| [F13](docs/figures/F13_n_selection.png) | evidence for N = 18 against N = 6 per movie |
| [F14](docs/figures/F14_depletion_by_class.png) | LPS left at the movie end, all 156 movies by class |
| [F15](docs/figures/F15_cleaved_share.png) | answered share of cleavage by class, with the truth of the examples |

Deadline: **17 December 2026, 23:59 EST** (18 December 00:59 in Bolivia, 05:59 in Central
Europe). Deliverables: a ~2-minute video ([script](deliverables/video_script.md)), a 1–2-page
summary and a code link, plus the machine-scored answers: from this folder, the ones in
[`v3c_submission/`](v3c_submission/). See [submission](docs/06-submission.md).

## Quick start

Linux or WSL with conda; the project runs in the shared `hackathon-microscopia` environment
(see [environment](docs/05-environment.md)). On another machine, recreate it with the exact
versions from the lock file (Miniforge, linux-64):

```bash
conda env create -f environment.lock.yml
```

```bash
bash scripts/download_data.sh            # ~637 MB from Zenodo; checks MD5 and CRC; extracts read-only
bash scripts/check_env.sh                # interpreter, packages, bondkin, GPU, data
scripts/py scripts/inspect_dataset.py -o docs/_inventory.md   # dataset inventory (~7 s)
```

```bash
scripts/py -m unittest discover -s tests        # unit and recovery tests
```

`scripts/py` runs the environment's Python with `src/` on the path; no activation needed.

Notebooks and explorer (all committed with their outputs):

| What | Shows | Needs |
|---|---|---|
| [`notebooks/01_demo.ipynb`](notebooks/01_demo.ipynb) | the method on one example movie, end to end: tracks, fit, posterior of k, confusion, one track in full, six tracks in the embedded explorer, ladder, calibration | the dataset; about 1 minute |
| [`notebooks/02_results_tour.ipynb`](notebooks/02_results_tour.ipynb) | every result with its figure (F1–F15) and the numbers behind it, for all 150 movies; in section 4 the explorer itself, embedded (the 8 movies and 48 tracks of the page, a movie with six times more LPS, one long track) | `results/tables/` (versioned); F3, F4, F14 and the explorer also read the pipeline's `data/processed/`, the explorer the dataset too; about half a minute |
| [`docs/explorer.html`](docs/explorer.html) | 48 real tracks of 8 movies: path coloured by k, P(k \| track), step length, the movie's LPS clock and submitted parameters; slider and play | a browser (plotly.js from its CDN; `scripts/py scripts/make_explorer.py --offline` embeds it) |

The explorer inside a notebook is the same page in an `<iframe>` (`bondkin.explorer`): it runs
in the browser, so JupyterLab shows it once the cell is run or the notebook is trusted
(`jupyter trust notebooks/02_results_tour.ipynb`; checked in JupyterLab 4.5, VS Code not
checked), and GitHub's static rendering does not run it. In a notebook any of the 156 movies and
any track can be opened:
`explorer.show("79CHLZ")`, `explorer.show(("examples_bonds", "BWPU3Z"), track_ids=[209])`, or
`explorer.show_posterior(st, gamma)` for a fit made in the session.

```bash
scripts/py notebooks/make_demo.py && scripts/py -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_demo.ipynb
scripts/py notebooks/make_tour.py && scripts/py -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_results_tour.ipynb
scripts/py scripts/make_figures.py --publish --animation    # docs/figures/
scripts/py scripts/make_explorer.py                         # docs/explorer.html
```

## Reproduce the submission

The complete sequence is § 14 of the [plan](docs/04-technical-plan.md#14-reproduction-path-target-state):
run that one. Its main stages (20+ cores; the depletion profiles are the long step, ~180 CPU-hours):

```bash
scripts/py scripts/fit_emission.py --boot 200 --jobs 20 --write-constants   # mobility law -> config/constants.toml
scripts/py scripts/run_fit.py --version v2 --free-delta --jobs 20    # HMM fit per movie
scripts/py scripts/run_decode.py --version v2 --jobs 20              # bonds per position
scripts/py scripts/run_profiles.py --fit-version v2 --out-version v2c --drift --jobs 24   # LPS depletion
scripts/py scripts/run_select.py fit --jobs 20 && scripts/py scripts/run_select.py decide # N of test movies
scripts/py scripts/run_hierarchy.py --profiles v2c v4p18 --base v4dec --out v5 --twins     # koff/kdig split
scripts/py scripts/make_submission.py --version v5                   # validate, install, archive
scripts/py scripts/score_examples.py --version v5 --what "v5" --in-sample partly   # score.py, logged
```

These lines are the stages, not the whole chain. Between them § 14 has the L_ref calibration,
the adoption of the inferred N with a new decoding (`v4dec`), the N = 18 profiles of the ten
N = 18 test movies (`v4p18`) and the twin runs whose tables `run_hierarchy.py` reads.

## Documentation

| Document | Contents |
|---|---|
| [`docs/00-problem-statement.md`](docs/00-problem-statement.md) | official texts verbatim, what is and is not asked, open questions |
| [`docs/01-hackathon.md`](docs/01-hackathon.md) | dates, deliverables, board, team repository, contacts |
| [`docs/02-dataset.md`](docs/02-dataset.md) | Zenodo record, integrity, layout, **verified structure**, handling rules |
| [`docs/03-background.md`](docs/03-background.md) | biology, generative model, koff vs kdig, HMM, pitfalls, glossary |
| [`docs/04-technical-plan.md`](docs/04-technical-plan.md) | master plan: strategy, work packages, gates, schedule, status board |
| [`docs/05-environment.md`](docs/05-environment.md) | execution environment |
| [`docs/06-submission.md`](docs/06-submission.md) | answer format, how it is scored, checklists |
| [`docs/07-model-and-methods.md`](docs/07-model-and-methods.md) | the generative model as measured, likelihood, algorithms, module interfaces, validation |
| [`docs/08-results.md`](docs/08-results.md) | **results and validation**: every number with its command and in-sample flag; figures F1–F15 |
| [`docs/figures/`](docs/figures/) · [`docs/explorer.html`](docs/explorer.html) | published figures F1–F15 and the animated track; interactive explorer |
| [`notebooks/`](notebooks/) | `01_demo` (one movie end to end) and `02_results_tour` (all results), executed; both embed the track explorer |
| [`results/tables/`](results/tables/) | the tables behind every number (scorer outputs, twins, validation, hierarchy) |
| [`deliverables/`](deliverables/) | hackathon summary and video script |
| [`docs/challenge/`](docs/challenge/README.md) | official material verbatim (Miro card, organisers' README, dataset README, `score.py`, Zenodo record) and every link |

## Layout

```
docs/          problem documentation; docs/challenge/ = official material, verbatim;
               docs/figures/ = published figures; docs/explorer.html = interactive explorer
scripts/       pipeline (fit, decode, profiles, select, hierarchy, submission, scoring),
               twins and validation (run_twin, run_hard_twins, run_atlas, run_validation),
               figures (make_figures), explorer (make_explorer), environment and data tools,
               probes/ (planning probes)
src/bondkin/   the package: readers, step arrays, nuisance, ladder, emission, HMM (generator,
               hmm, fit), simulator, depletion, N selection, hierarchy, decisions, events,
               submission, scoring, viz (every figure), explorer (the interactive page, as
               a file or as a notebook output)
deliverables/  hackathon summary and video script
config/        constants.toml: global model constants with provenance
tests/         unittest checks
notebooks/     01_demo and 02_results_tour (executed) and the scripts that build them
data/          raw (read-only) · interim · processed        [not versioned]
results/       tables/ (generated, versioned: small) · figures/ (scratch, not versioned)
submission/    generated answer folder of the later version (v5, not submitted): README, kinetic
               answers and manifest versioned; bonds/ (150 files, about 580 MB) not versioned
v3c_submission/  the answers the team submitted from this folder, and the script that rebuilds them
```

## Data

**Conca, D. V., & Bally, M. (2026). *Questions Hackaton December 2026*** [Data set]. Zenodo.
<https://doi.org/10.5281/zenodo.24957323> — licence **CC BY 4.0**. This challenge uses only
`Phage_tracking_kinetics_hackaton.zip` (636.6 MB, MD5 `16cca1c05ed7f1a813003d18117a3ddb`). Data
are not versioned: get them with `scripts/download_data.sh`.

## Working with Claude Code

The original branch, `pabloux/problem-2.11`, is configured for Claude Code (those files are not copied
here). `CLAUDE.md` sets the context and the
rules: replies in the language of the question but everything in the repository in English, no
subagents, read-only raw data, explicit units, no invented results, scoring with the organisers'
code. `.claude/settings.json` fixes the environment variables and permissions (installs, commits
and pushes need confirmation; `Agent` and writes under `data/raw/` are denied). Project commands:

| Command | Purpose |
|---|---|
| `/status` | where the project stands and the next step |
| `/data` | re-verify the dataset and refresh its documentation |
| `/estimator` | implement an estimator under the project rules, with a recovery test |
| `/score` | score predictions on the examples with `score.py` and log the result |
| `/review-science` | audit an analysis against the known pitfalls |
| `/submission` | check the answer folder and the hackathon deliverables |
