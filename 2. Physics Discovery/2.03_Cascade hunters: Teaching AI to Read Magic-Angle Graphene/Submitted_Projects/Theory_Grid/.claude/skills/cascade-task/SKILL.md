---
name: cascade-task
description: Rules, scoring, submission format and verified data pitfalls of the Cascade Hunters challenge (MIC Hackathon 3). Use whenever work touches the dataset, pseudo-experiments, real STM maps, the forward model, grid labels, dev or test scores, the submission CSV, or any claim for Tasks 1-3, even if the request only mentions "the score", "the test set" or "the real samples".
---

# Cascade Hunters: what is easy to get wrong

The installed `cascade_hunters` package is the source of truth. This page lists only what is easy to miss.

## Deadline and deliverables

17 December 2026, 23:59 EST (18 December, 04:59 UTC).

- Challenge form (https://forms.gle/fUJh65WQHAHHuTGy5): the Task 2 CSV and a link to a public repository that reproduces it. The latest valid submission counts.
- Hackathon: a video of about 2 minutes, a 1-2 page summary and the code link.

Sending the form is the user's action.

## Scoring (Task 2)

- Overall score: near-hit rate, weighted easy 1, medium 2, hard 3. A near hit needs |dtheta| <= 0.02, |deps| <= 1 and exactly the right w0/w1, so output w0/w1 as 0.7, 0.8 or 0.9, never a posterior mean.
- The truth is one of the 86 grid cascades, drawn uniformly: 42 with w0/w1 0.8 (eps 4 to 10 in steps of 1), 20 with 0.7 and 24 with 0.9 (eps 4, 6, 8, 10). There is none at theta 1.10 with w0/w1 0.7.
- Coverage counts a map only if theta and eps are both within 2 sigma.
- The baseline scores 0.842 on test and 0.833 on dev.
- The dev score has a standard error of about 0.05 (20 maps per level). Choose between models on at least 2000 fresh simulations per level, and use dev as a final check.

## Data pitfalls (measured on 2026-12-16)

- Simulate with `cascade_hunters.forward` and the mixture in its `_pseudo_set.py`: 4 profiles in equal parts, 3 levels, jitter 0.7-1.3, `max_nu_gap=0.151`.
- Maps have 67 to 82 gate columns, because columns with a true filling outside [-4, 4] are dropped. Do not recalibrate the gate axis from its two ends: the gate map is non-linear, and this lowered the baseline from 0.837 to 0.68-0.79 on 600 fresh maps. Keep the nominal filling V_g / 9.5 V plus a mask, and let the network infer the calibration.
- Use `didv` only. `current` is noise-free in the pseudo set, but in the real Wong 2020 map its derivative is far noisier than `didv`, so a model that reads it will not transfer. The baseline gains nothing from it on dev.
- Every gate column has its own arbitrary scale (setpoint, jitter, tip glitches): normalise per column.
- Real maps cover different ranges: Oh 2021 has only +-40 mV, the high-resolution Wong 2020 map only the hole side. Code for real data must accept missing regions.
- The test set was replaced on 15 December. `cascade_sol/data/__init__.py` pins the dataset revision, while the starter kit alone loads the latest one: import `cascade_sol.data` before `cascade_hunters` reads data.
- Theory fillings are uneven: the QMC files mix fine and coarse steps, and 17 of the 86 IPT cascades have gaps. Smoothing or sharpening with the first step as the step of the whole axis gives wrong numbers without an error. `data/sources.py` puts every theory map on even fillings, as the official generator does.
- The difficulty level in `meta.json` is not needed: a model without it is as good.

## Real samples (Tasks 1 and 3)

- The task wants the fit from the spectra alone. `twist_angle_deg`, which `load_experiment` returns in the metadata, is not an input to it.
- Never quote the network for a real map. It is perfect on IPT maps, also without noise, but misreads the QMC reference, whose parameters are known, and contradicts itself on the two measurements of one device (`analysis/out_of_domain.py`).
- Use the branch features of `cascade_sol/data/branches.py`, which read experiment and theory with one definition. Real maps need the sharpening: their background outshines the branches.
- The QMC reference has theta 1.05, eps 6, w0/w1 0.8: its parameters in arXiv:2309.08529 (U 57.95, gamma -24.75, M 3.697 meV) are the grid's values there.
- IPT gives twice the splitting of QMC at the same parameters. Its first two pinned windows are 0.3-0.6 electrons wide in the whole grid, against 0.75-0.88 in QMC: windows cannot place a sample. No robust feature fixes theta or w0/w1.
- The grid lacks the parameter that sets the real maps apart: the distance between the two levels of the flat band, which strain opens (50.8 meV per 1 %). Two maps of one device correlate by 0.07, two maps of different devices with the same distance by 0.52.
- The far branch is the inactive level and measures this distance. The idea that strain causes the still branch is from Crippa et al. (arXiv:2509.19436): credit them.
- Do not say that strain explains everything. Wong 2020 needs 0.30 % instead of the stated 0.1 %, and in Extended Data Fig. 2 of arXiv:1912.06145 (digitised on 2026-12-17) the far branch lies at 9, 11 and 20-21 meV for 0, 0.1 and 0.2 %: 6 to 11 meV above the strain line.
- Wong 2020 device B (`fig3a`) and Choi 2021 were measured on AB sites. The theory is for AA sites, and eps read off these maps comes out above 15.
- The stated strains are relative strains between the layers, the same definition as `strain_percent` in the solver.

## New cascades from the IPT solver (measured on 2026-12-16)

- `analysis/run_solver.py` repeats the procedure of the dataset: `sweep` with `--maxit 200`, then `fill` for the fillings that did not converge. With the default of 80 iterations, 6 of the 39 fillings of a known cascade fail.
- At the end of a pinned window (near fillings 0.7, 1.8, 2 and 2.8) the model has two solutions, and the direction of the sweep or a mere rounding difference decides which one a run finds. A single filling that differs from the dataset by tens of percent is therefore no error: check the others.
- The number of threads changes the rounding. `run_solver.py` fixes it, so a rerun gives the same files.
- The splitting and the arrival of the first branch are safe: they stay the same in a downward sweep, with another number of threads, and with 3.7 times as many k points and half the energy step. The motion of the far branch depends on the solutions near filling 2 and varies between 13 and 17 meV.
- The dataset uses 127 k points. This leaves weak ripples in the background of every spectrum, about 10 % of its weight, but the peaks are where they are with 469 k points.
- Filling 4.0 does not converge. It is also missing in 46 of the 86 cascades of the dataset.

## Submission

1. `uv run python -m cascade_sol.submit --run runs/nfm --output submissions/nfm.csv` prints the dev score and writes one row for each of the 240 test ids.
2. Report the dev score, the score on fresh simulations and the coverage together.
