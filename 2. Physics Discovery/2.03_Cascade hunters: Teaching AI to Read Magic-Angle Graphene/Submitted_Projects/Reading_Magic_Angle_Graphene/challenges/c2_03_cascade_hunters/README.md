# 2.3 Cascade hunters: reading magic-angle graphene

Two sheets of graphene, stacked with a twist of about 1.1°, make electrons act together in ways theory struggles to predict. A microscope that measures how easily electrons jump into the sheets sees this as a staircase pattern, the *cascade*. We ask which theoretical cascade matches a measured one, and whether the answer can be trusted.

> **In one sentence:** on simulated maps we pick the right one of 86 cascades in 60 cases of 60 (score 1.000, organisers' baseline 0.833); no cascade matches a real sample, because the theory breaks the band at every whole filling and the samples hardly do at filling 1.

| | |
|---|---|
| Status | Scored task: solved on known answers; 240 test answers in `submission/`, not scored. Real samples: a negative result with reasons |
| Data | Simulated maps and theory of the organisers; the seven published experiments of the kit |
| Please check first | **Why is the dip at filling 1 so shallow in the samples?** A microscopist of the team finds low temperature unlikely and names screening as a possible cause. Our two new cascades with weaker interactions (ε 14 and 20) go that way, but a second answer of the team is that ε above about 10 is not physical here. So the cause must be another: which one? |

## The problem
As electrons are added, a spectral peak sticks to zero energy, then jumps away (a *reset*) near each whole number of electrons per cell (the *filling*). The pattern depends on the twist angle, the dielectric constant ε and the ratio of two tunnelling strengths, w0/w1: all poorly known.

## What we did
1. **Simulated maps.** For every cascade we fit the unknowns of the microscope (gate, blur, background). The smallest residual wins.
2. **Real samples.** We measure the same features in theory and experiment: where the peak arrives and leaves, its energies, the depth of each reset (1 = the zero-bias signal vanishes, 0 = no dip, 0.3 = it falls to about half). At filling 1 we read the depth in three ways.
3. **Solver error.** The 86 cascades come from a fast approximate solver (IPT). We pass accurate spectra (quantum Monte Carlo, QMC) through the same code.

## Results
Score: share of maps placed at the right grid point or a close neighbour, hard maps counting more; 1 is perfect.

| Simulated maps | Right cascade | Our score | Baseline |
|---|---|---|---|
| Organisers' development set, 60 | **60** | **1.000** | 0.833 |
| New maps from their generator, 48 | **48** | **1.000** | 0.865 |

**The 240 test maps with hidden answers** (80 per difficulty level; with the 60 development maps, the task's 300) **are answered in `submission/submission_test.csv` but not scored**: we do not know that score.

### Best match for each real sample: it does not fit
![Measured maps, our best match, and a rival without a cascade](fig_match.png)
*Left: measured. Centre: the best of the 86 cascades, with the microscope fitted. Right: a rival with no cascade at all, one free spectrum for all fillings. Wong and Oh are the two papers the task asks to compare; the other maps are in the table. A simulated map and its fit, for comparison: [fig_fit.png](fig_fit.png).*

| Measured map, whole | Best match (twist / ε / w0/w1) | Not explained, best match | Not explained, no cascade |
|---|---|---|---|
| Wong 2020, AA site | 1.08° / 4 / 0.7 | 44 % | **17 %** |
| Wong 2020, AA site, fine map of the hole side | 1.08° / 4 / 0.7 | 41 % | **13 %** |
| Oh 2021, AA site | 1.00° / 8 / 0.7 | 38 % | **29 %** |
| Wong 2020, AB site of a second device | 1.00° / 8 / 0.7 | 34 % | **23 %** |
| Choi 2021, AB site | 1.00° / 6 / 0.7 | 33 % | **18 %** |

- **Where the theory fails:** it draws a bright, broken step at every whole filling. The samples show one smooth band that slides to zero and stays there, with weak breaks, clearest near filling 2. The strong bands at the top and bottom edges are not in the theory.
- **The rival without a cascade fits better** in 18 of 19 fits (whole maps and parts of them). It is a generous rival, because its spectrum is free: it also wins on 12 of 12 maps made from the accurate theory (15-21 % against 24-35 %). So the whole-map fit cannot place a real sample, and its residual is not proof against the theory either.
- **The fit is stuck at its limits.** In all 19 fits the three blur settings sit at the largest value we allow (temperature 8 K, lock-in 4 mV, extra width 4 mV). So the model of the microscope is mis-specified, and the unexplained fractions above are a limit of the model, not precise numbers. If the extra width may grow to 20 mV, more than we expect from any instrument, the best match changes (Oh: from ε 8 and w0/w1 0.7 to ε 4 and 0.8), leaves 20-30 % of the whole maps, and beats the rival in 5 of 10 fits. With that much blur, best and worst of the 86 differ little for Oh (23 and 28 %).
- **Best points** (`submission/submission_task3.csv`, these five maps) are **not measurements**. Wong: 1.08 ± 0.07° / 4 ± 5 / 0.7 ± 0.1. Oh: 1.00 ± 0.06° / 8 ± 3 / 0.7 ± 0.1, which **misses the authors' 1.13° by 2.3 errors**; our grid ends at 1.10°. The fits are blind, but **we knew the published angles when we chose the error rule** (misplacement of QMC plus spread of our other fits). Wong's agreement with 1.06° proves nothing: the grid is only 0.10° wide. Xiao has no point: we did not fit its map as a whole.

### What differs: the depth of the dip at filling 1
![Theory and real samples](fig_real.png)
*The second map is one fixed example of the 86 cascades, not the best match of any sample. Last panel: depth at filling 1 by the three rules below; theory is black.*

A depth needs a reference level. We use three: the highest signal *before* the dip (our first rule), the *lower* of the two maxima beside it, and the *line* that joins them. Each is read on our normalised signal (within 4 mV of zero) and on the raw one (1 mV).

| Depth at filling 1, lowest to highest reading | Strain | Electrons | Holes |
|---|---|---|---|
| Accurate theory (QMC), 11.6 K | 0 | 0.81-0.91 | 0.81-0.92 |
| Accurate theory (QMC), 11.6 K | 0.15 % | 0.82-0.85 | 0.61-0.67 |
| Accurate theory, another model (8 bands), 5.8 K | 0 | 0.48-0.62 | 0.62-0.74 |
| Xiao 2026, one momentum, 4 K | 0.03 % | 0.12-0.14 | 0.00-0.05 |
| Oh 2021, AA site, 0.25 K | 0.4 % | 0.00-0.01 | 0.00 |
| Wong 2020, AA site, 6 K, kit's maps | 0.1 % | 0.00-0.21 | 0.00-0.18 |
| Wong 2020, the authors' finer curve | 0.1 % | **0.30** (line: 0.70) | same as the kit's fine map |

**The claim: measured against the level before the dip, at filling 1 the dip is far shallower than this theory predicts, in Xiao's and Oh's samples and for Wong's holes.** There the zero-bias signal loses a third or less, in theory about 65-95 %. With other energy windows, filling axes and instruments, theory spans 0.44-0.94, Xiao stays below 0.16, Oh below 0.04, Wong's maps below 0.24. Strain is not needed: Xiao's sample has almost none.

**For Wong's electrons little is left of the difference.** The authors mark a zero-bias dip at every integer, also on this AA site (their Extended Data Fig. 1f), without a depth. At filling 1 it is only about 0.1 electrons wide, as wide as the gate steps of the kit's map, and our first rule returns 0 for a weak dip on a rising signal: 0.00 there does not mean "no dip". On their finer curve, digitised by us, we read 0.30, against 0.45-0.51 for the theory at 5.8 K treated like the data (below). The *line* rule gives 0.70, but still 0.58 when we fill the dip in, because the signal jumps right after it.

**It does not hold for every definition.** Against the peak that *follows* (lowest point within 0.4 electrons of filling 1, dip or not), theory gives 0.61-0.89 at 11.6 K and 0.48-0.71 at 5.8 K. Wong's electrons (0.55-0.79) and Oh's holes (0.62-0.75) reach it; Xiao's holes (0.28-0.45) and Wong's holes (0.15-0.38) come closer; Xiao's and Oh's electrons (0.08-0.17) stay shallow. Where it comes close, the signal mostly rises in a step: a reset without much of a dip before it.

**The exception, equally important:** for electrons, the compressibility of other samples (Hu, Yu, Zhang, two of Zondiner) does show a reset at filling 1, as strong as at filling 2 in four curves of five; for holes it is weak or displaced. Either the cascade is there and only the zero-bias dip is weak, or the samples differ. We chose this test after the first did not apply; the kit has no accurate theory for it.

Not used: Zhang's tunnelling map (almost no signal at zero bias, electrons need a 22 meV phonon) and AB sites (the theory describes AA).

## The four criteria of task 3
- **Features that drive the fit:** mostly the *depth* of the resets (first rule, the same for theory and data); for Wong's electrons, the window positions. Branch energies decide nothing once the solver error is counted.
- **Wong and Oh at the same point? No** (chi2 224 on 9 features for holes, 334 on 11 for electrons; two maps of one spot give 14 on 13). The papers give 1.06° and 1.13°.
- **Solver bias:** IPT windows are narrower by 0.14-0.22 electrons, resets earlier by 0.06-0.15. The fit reads QMC as 1.00° / 8 / 0.7 instead of 1.05° / 6 / 0.8, so **we trust no ε**.
- **Code:** the commands below redo the fit; it never reads the authors' angle.

## Stretch goal: two new cascades outside the grid
The depth of the dips pushes every AA sample to the corner of the grid with the weakest interactions (ε 10, w0/w1 0.7). So we ran the organisers' solver further out, at 1.00°, w0/w1 0.7, ε 14 and 20 (`t3_beyond.py`).

| | Best of the 86 | ε 14 | ε 20 |
|---|---|---|---|
| Depth at filling 1 (first rule) | 0.79 (smallest of the 86) | 0.64 | **0.43** |
| Misfit of the features (chi2): Wong holes, 13 features | 35 | 22 | **14** |
| Wong electrons, 11 | 120 | 112 | **76** |
| Oh holes, 9 | 72 | 59 | **50** |
| Oh electrons, 11 | 47 | 35 | **27** |

**Weaker interactions also make the dip shallower and bring the theory closer to every sample.** It fits the view of a microscopist of the team, who finds low temperature unlikely and names screening as one possible cause. **But it is not the explanation:** asked about these values, the microscopists of the team answer that ε above about 10 is not physical for graphene on boron nitride under an STM tip. The trend points that way, the cause must be another. Nor is it a match: 0.43 is still above the samples, only Wong's holes reach an acceptable misfit, and we assume that the solver's error is the same as at ε 6.

## Why we believe it
- **The rules were tested** on artificial dips of known depth. On a signal rising like Wong's electrons, a true 0.20 reads 0.00 with our first rule, but a true 0.84 still reads 0.78.
- **Theory treated like the data keeps its dip:** with a filling spread of 0.05 electrons and Wong's rising signal it gives 0.54-0.74 at 11.6 K, and 0.45-0.46 (electrons) and 0.56-0.58 (holes) with the other model at 5.8 K. At 0.10, more than Wong's sharp steps allow, it falls to 0.38-0.59.
- **Blur does not explain it.** Distortions strong enough to hide the dip at filling 1 leave a depth of at most 0.57 at neutrality; the samples keep 0.73-0.89. With Xiao's 10 meV line width, theory still gives 0.78 and 0.61 (0.51 and 0.63 with the other model at 5.8 K).
- **Nor does the filling axis.** Shifted by up to 0.4 electrons, it gives at most 0.13 for Xiao, 0.29 for Wong and Oh.

## Limits and open doubts
- **Why is the dip shallow? Not settled.** Interactions weak enough to explain it would need ε of 14 or more, which the microscopists of the team call not physical here (stretch goal). Temperature is the other candidate. A microscopist of the team finds temperature unlikely, because cooling makes the dip deeper. *For temperature:* Choi 2021 sees the cascade grow clearer from 2 to 20 K; Oh 2021 finds it weaker and broader at millikelvin than above 4 K; in Datta 2023 the partial gaps at ±1 shrink from 6 to 1.2 K. Our coldest sample is also the flattest (and the most strained). *Against:* in the calculations of Hu 2023 the screening that would fill the dip is absent at filling 1 down to 1-2 K; in Zhou 2024 filling 1 is an insulator when cold with the parameters used, while other parameters may give a weakly screened metal. If they are right, cold alone could matter only below 1-2 K: for Oh (0.25 K), not for Xiao and Wong (4 and 6 K). Neither gives a depth; this reading is ours. Within one model the kit's theory deepens on cooling, from 0.64 at 46 K to 0.84 at 11.6 K (first rule). At 5.8 K the kit has two other cases: the 8-band model of the table, shallower (0.59 and 0.68), and an ordered state, holes only (0.88). Neither isolates temperature. Below 5.8 K the kit has no theory at filling 1. We found no published depth at ±1 against temperature.
- **Please check our reading of Wong's figure:** 69 points in `results/wong2020_ed_fig1f.csv`. The original data of that curve are not in the kit.
- **Is Xiao's probe comparable?** It selects one momentum. Its paper reports the same behaviour across the flat band, but the matching QMC exists only at 0.15 % strain (0.87 and 0.70), and at another momentum (Γ) QMC gives 0.34 for holes.
- **The perfect score says little about real microscopes:** our fit has the same form as the generator.
- The QMC parameters are our inference from the literature: please confirm.
- **Not sure, please check:** our digitised curve of Wong and the kit's coarse map differ in scale by about 2 between 4 and 11 V of gate (about 1 at 12-15 V), so they are not the same sweep; only the shape enters the depth.

## How to run it
`pip install "cascade-hunters @ git+https://github.com/omniscale-ai/cascade-hunters" jupyter` (downloads 300 MB on first use), then in this folder:

- `jupyter nbconvert --to notebook --execute --inplace notebook.ipynb`: all tables, about 7 minutes, from `results/`.
- `python real_match.py`: best matches, rival without a cascade, blur limits (a few seconds, from `results/`).
- `python submission.py test`, `python submission_task3.py`: both answer files.
- From zero (hours; the number is processes): `fit.py made 48 22`, `fit.py dev 23`, `fit.py test 20`, `real.py 18`, `real.py 18 wide`, `t3_bias.py 4`, `t3_features.py`, `t3_real_qmc.py 4`, `t3_more.py`, `t3_depth.py`, `t3_mu.py`, `figures.py`. `t3_beyond.py` needs the solver runs described in its first lines (about 20 minutes on 12 cores); their spectra are not in this folder, only the results.

Run again from a clean copy: notebook, answer files, `t3_features.py`, `t3_more.py`, `t3_depth.py`, `t3_mu.py`, `figures.py`, `real_match.py`, four test maps. Same numbers. The other long fits were not repeated.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- [Kit](https://github.com/omniscale-ai/cascade-hunters), [solver](https://github.com/omniscale-ai/tbg-ipt) (MIT). QMC by L. Crippa: [Rai 2024](https://doi.org/10.1103/PhysRevX.14.031045), [Datta 2023](https://doi.org/10.1038/s41467-023-40754-4). Also [Hu 2023](https://doi.org/10.1103/PhysRevLett.131.166501), [Zhou 2024](https://doi.org/10.1103/PhysRevB.109.045419).
- Open licence on the journal page (read Dec 16): [Zhang 2026](https://doi.org/10.1038/s41467-026-76179-y), CC BY 4.0. [Hu 2025](https://doi.org/10.1038/s41467-025-64520-w) is CC BY-NC-ND 4.0 (non-commercial, no derivatives). [Wong 2020](https://doi.org/10.1038/s41586-020-2339-0), [Oh 2021](https://doi.org/10.1038/s41586-021-04121-x) and [Choi 2021](https://doi.org/10.1038/s41567-021-01359-0) are published "under exclusive licence to Springer Nature": no open licence found on their pages. The maps shown here come from their data on Zenodo, which are CC BY 4.0: Wong [3653524](https://doi.org/10.5281/zenodo.3653524), Oh [5722484](https://doi.org/10.5281/zenodo.5722484), Choi [5173159](https://doi.org/10.5281/zenodo.5173159). From Wong's article we give only 69 points read from a figure.
- Shared by the authors for this hackathon, no open licence, only derived numbers here: [Xiao 2026](https://doi.org/10.1038/s41586-026-10378-x) with Zondiner 2020, [Yu 2022](https://doi.org/10.1038/s41567-022-01589-w) (Feldman group, Stanford University).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
