# What each method knows about the grid

The team's rule (night/SCORING.md): a method may use the images it has taken, the moves it has made, and models trained on other samples. It may not know where the recorded settings end or that the best one is at their centre. Settings up to 2 steps outside give an image simulated by the benchmark. Going further ends the run as a failure.

Before and Now are on the same random sample of starts.

| Method | What it knows | Verdict | What was done | Before | Now |
|---|---|---|---|---|---|
| Bayesian search | Asking for a setting that was never recorded was refused, which told it where the grid ends. | Was unfair, now fixed | It now gets the benchmark's simulated image, like every other method, and fails if it goes more than 2 steps out. | 82.9% / 16.7 | 83.2% / 16.0 |
| Bayesian search with maps | It avoided settings likely to be off the grid, judged by how big the other samples' grids were. | Was unfair, now fixed | That rule is switched off. It still expects the best setting within about 6 steps of the start, learned from the other samples. | 82.7% / 14.8 | 80.2% / 13.9 |
| Probe-jump v4 | Doesn't know the edges, the centre, the brightness level, the magnification or the knob step size. Its jump model learned typical distances from other days. Its direction models are not trained order-blind; jclmb7 tested this (night-survey a5fa741): models trained only on raster-recorded samples score the same (-0.03 points). | Fair | No change needed. | n/a | 85.5% / 17.0 |
| RL agent | Sees only how far it has moved. But it was trained on these grids with a penalty for leaving them, so it may have picked up their size. The published version also trained on the samples it is scored on. | Published version unfair as a score, held-out version fair | Judge it by the held-out row. The benchmark's authors warn that a trained agent may also learn to spot simulated images. | 86.9% / 21.8 | 77.8% / 23.2 |
| Fourier Focus | Isn't told the edges. It expects the best setting near the start: usually within 3 focus steps and 2 stigmator steps. | Fair | Its own benchmark repeated the edge image outside the grid. It now gets the same simulated images as everyone else. | 82.8% / 15.1 | 85.0% / 15.0 |
| Fourier Focus v1 (old) | Never asks for a setting outside the grid, because it is told where the grid ends. | Unfair, not fixed | Replaced by version 2. Kept only on the baseline page. | n/a | 37.3% / 21.0 |

## On Kohen's convention

Kohen's reports (koandgo/full-workspace, workspace/outputs/edge/results.txt) stop every run at 25 images and give the mean and SD of per-sample averages over 30 test samples (all but samples 2, 6, 10, 15, 19, 22, 26, 30, 34, 38). The same saved runs, read that way: a run counts as exact only if it stopped right within 25 images, and image counts are capped at 25. Our own numbers allow 50 images (night/SCORING.md) and average over all starts. The start sets differ too: Kohen's all-starts table uses 4,000 fixed starts, ours every start or the 2,000-start sample.

| Method | Ours: exact / images | Kohen's convention: exact (SD) / images |
|---|---|---|
| Probe-jump v4, day held out | 85.2% / 16.9 | 87.4% (± 27.1) / 16.9 |
| Hocus Focus | 82.8% / 17.1 | 83.7% (± 28.3) / 16.6 |
| Fourier Focus | 83.7% / 15.0 | 82.5% (± 32.4) / 14.7 |
| Bayesian search, uncalibrated | 82.0% / 15.9 | 82.8% (± 28.3) / 15.7 |
| Bayesian search with maps, 80% stop | 80.2% / 13.9 | 82.6% (± 22.1) / 14.1 |
| Trained search, then climb | 82.6% / 15.6 | 79.6% (± 31.2) / 15.4 |
| RL agent, held out | 76.7% / 23.2 | 63.4% (± 27.0) / 20.5 |
| RL agent, as published | 86.3% / 21.8 | 73.1% (± 20.8) / 19.2 |
| Hocus Focus, recorded only | 83.0% / 17.8 | 83.5% (± 27.7) / 17.4 |
| Hocus Focus, brightness divided out, recorded only | 69.6% / 18.0 | 74.4% (± 39.7) / 17.4 |
| Bayesian search, recorded only | 82.9% / 16.7 | 82.7% (± 28.0) / 16.4 |
| Bayesian search with maps, recorded only | 79.7% / 15.9 | 80.8% (± 26.4) / 16.4 |
| Probe-jump v4, recorded only | 52.2% / 18.4 | 63.2% (± 32.8) / 18.2 |
| RL agent, as published, recorded only | 84.5% / 24.8 | 64.7% (± 20.5) / 20.1 |
| Fourier Focus, recorded only | 82.7% / 16.4 | 79.8% (± 32.7) / 16.0 |
| Bayesian search, brightness divided out, recorded only | 66.6% / 17.0 | 71.8% (± 39.4) / 16.6 |
| RL agent, brightness divided out, recorded only | 72.5% / 27.0 | 60.0% (± 27.3) / 20.1 |
| Fourier Focus, no tie-break, recorded only | 71.7% / 15.3 | 68.8% (± 36.9) / 15.0 |
| Trained search, then climb, recorded only | 81.3% / 16.2 | 78.5% (± 31.6) / 16.2 |
| Trained search, then climb, brightness divided out, recorded only | 75.0% / 16.6 | 76.6% (± 36.4) / 16.5 |

## Simulated images point toward the answer

Kohen found (koandgo/untrained-search d3f7885, results/h2h/sim_results.txt) that the benchmark's simulated images outside the grid are blurred by a beam model centred on the expert's setting, so they carry information about where it is. Every method here gets them under the team's rule. How much they help differs a lot: in Kohen's runs, Kohen's own search gained 0.3 points from them, while v4 went from 74.7% (recorded images only, days held out) to 88.7% (simulated images, official folds; two changes at once). Share of runs that used at least one simulated image here: Probe-jump v4, day held out 83.8%, Hocus Focus 62.0%, Fourier Focus 69.1%, Bayesian search, uncalibrated 62.0%, Bayesian search with maps, 80% stop 55.9%, Trained search, then climb 35.6%, RL agent, as published 37.5%.
### Recorded images only (2000 starts, identical for every method)

Rule (Kohen's head-to-head, koandgo/untrained-search 3a85fc5, results/h2h/RULES.md, rule 2): a setting that was never recorded is refused. It costs one image and returns nothing, and the run goes on. Going back to the answer costs an image unless it is the last recorded image. night/SCORING.md does not cover refusals, so its counting is used for everything else.

| Method | With simulated images | Recorded only | Runs with a refusal | On a refusal |
|---|---|---|---|---|
| Hocus Focus | 84.0% / 17.1 | 83.0% / 17.8 | 61.9% | As the Bayesian search. |
| Hocus Focus, brightness divided out | 69.2% / 17.0 | 69.6% / 18.0 | 64.6% | As the Bayesian search. |
| Bayesian search | 83.2% / 16.0 | 82.9% / 16.7 | 62.0% | Kohen's own handling: the setting is marked as refused and never asked for or chosen again. |
| Bayesian search with maps | 80.2% / 13.9 | 79.7% / 15.9 | 59.2% | The refusal is not scored, and the refused setting is given zero probability of being the answer. |
| Probe-jump v4 | 85.5% / 17.0 | 52.2% / 18.4 | 84.4% | Kohen's recorded-only controller: if a probe is refused the jump is skipped and the finish starts from the sharpest image; a refused neighbour is crossed off. Models retrained per held-out day on recorded images only, as Kohen did (train_v4_recorded.py). |
| RL agent, as published | 86.9% / 21.8 | 84.5% / 24.8 | 37.2% | The agent stays where it was; that move is masked at that setting and the policy's next most likely action is taken. |
| Fourier Focus | 85.0% / 15.0 | 82.7% / 16.4 | 68.8% | The refused setting is left out of the fit. If the final setting was refused, the nearest recorded setting acquired is the answer. |
| Bayesian search, brightness divided out | 67.8% / 15.9 | 66.6% / 17.0 | 64.8% | As the Bayesian search. |
| RL agent, brightness divided out | 74.9% / 24.0 | 72.5% / 27.0 | 40.8% | As the RL agent. |
| Fourier Focus, no tie-break | 75.8% / 14.0 | 71.7% / 15.3 | 68.8% | As Fourier Focus. |
| Trained search, then climb | 82.6% / 15.6 | 81.3% / 16.2 | 35.8% | Kohen's own rule: the refusal is recorded, that setting is never chosen, the run goes on. |
| Trained search, then climb, brightness divided out | 75.9% / 15.8 | 75.0% / 16.6 | 39.2% | As above. |


## Brightness

Brightness isn't allowed as a clue either, because the sample can darken or brighten during recording and the expert's setting was recorded first on samples 14 to 40. These scores all use images without correcting for that. Dividing the brightness out shows how much each one may depend on it. The maps search is left out: its corrected version needs a brightness-level adjustment that only its GPU version has. The RL agent wasn't trained on corrected images, so part of its drop is just that.

| Method | As used | Corrected |
|---|---|---|
| Trained search, then climb | 82.6% / 15.6 | 75.9% / 15.8 |
| Hocus Focus | 82.8% / 17.1 | 69.2% / 17.0 |
| Bayesian search | 82.0% / 15.9 | 67.8% / 15.9 |
| RL agent, as published | 86.3% / 21.8 | 74.9% / 24.0 |
| Fourier Focus, last contrast check off | 83.7% / 15.0 | 75.8% / 14.0 |

## Runs that used at least one simulated image

| Method | Runs | Runs that left the area |
|---|---|---|
| Probe-jump v4, day held out | 83.8% | 0.0% |
| Hocus Focus | 62.0% | 0.3% |
| Fourier Focus | 69.1% | 2.8% |
| Bayesian search, uncalibrated | 62.0% | 0.0% |
| Bayesian search with maps, 80% stop | 55.9% | 5.9% |
| Trained search, then climb | 35.6% | 3.4% |
| RL agent, as published | 37.5% | 1.9% |
| BEACON (GP-BO) | 84.2% | 0.0% |
| Fourier Focus, no tie-break | 68.8% | 3.1% |
| Fourier Focus v1 (old) | 0.0% | 0.0% |
| Probe-jump v4, trained on all 40 | 84.2% | 0.0% |
| Hocus Focus, brightness divided out | 64.6% | 0.7% |
| Bayesian search, uncalibrated, brightness divided out | 64.8% | 0.0% |
| RL agent, brightness divided out | 40.8% | 2.2% |
| Trained search, then climb, brightness divided out | 39.0% | 3.3% |
| Hocus Focus, recorded only | 61.9% | 0.0% |
| Hocus Focus, brightness divided out, recorded only | 64.6% | 0.0% |
| Bayesian search, recorded only | 62.0% | 0.0% |
| Bayesian search with maps, recorded only | 59.2% | 0.0% |
| Probe-jump v4, recorded only | 84.4% | 0.0% |
| RL agent, as published, recorded only | 37.2% | 0.0% |
| Fourier Focus, recorded only | 68.8% | 0.0% |
| Bayesian search, brightness divided out, recorded only | 64.8% | 0.0% |
| RL agent, brightness divided out, recorded only | 40.8% | 0.0% |
| Fourier Focus, no tie-break, recorded only | 68.8% | 0.0% |
| Trained search, then climb, recorded only | 35.8% | 0.0% |
| Trained search, then climb, brightness divided out, recorded only | 39.2% | 0.0% |
