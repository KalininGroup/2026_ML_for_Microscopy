# Cascade Hunter: inverting the simulator

Our approach to challenge 2.3. **We do not train a model to guess the cascade: we invert the public generator.**
For every map, an analysis-by-synthesis engine re-renders the map, without noise, for candidate cascades. It fits
the instrument parameters until the current channel is reproduced, and ranks the candidates by the quality of that
fit. A learned network only proposes candidates; it never decides.

Code: `src/cascade_hunters/hunt/` (the starter kit is unchanged). Tests: `tests/`. One-command reproduction:
`scripts/run_all.sh`.

## Why this works

1. **The generator is public and deterministic.** The exact forward operator is `make_pseudo` itself, called
   with noise off. `hunt/render.py` re-implements it, vectorised, and matches it to round-off (gate G1).
2. **The current channel carries no additive noise in the pseudo-experiments.** `params_for` starts from
   `nuisance_off()`, which sets `current_noise = 0`, and no family switches it back on. White, floor and 1/f noise
   act on dI/dV only. Column jitter and tip glitches multiply whole columns, so a per-column scale removes them.
   The stored current equals the noise-free model up to a per-column scale, to float32 precision (gate G0;
   `checks g0` verifies it on the files of any split).
3. **The truth is one of 86 grid nodes**, drawn uniformly. Deterministic does not mean identifiable, so the checks
   also test whether neighbouring cascades can be told apart (gate G3).

## Pipeline

![Cascade Hunter pipeline](docs/cascade_hunter_pipeline.png)

Editable Excalidraw source: [cascade_hunter_pipeline.excalidraw](docs/cascade_hunter_pipeline.excalidraw)

| Step | Module | What it does |
| --- | --- | --- |
| Operator | `render.py` | Generator stages in the generator's order: nearest filling with Gauss-Hermite smear in ν, f + r_cf·c, broadening, shift by dE0 + γ_tip·ν, transmission, cumulative trapezoid, I(0) = 0, set point. The broadening is linear, so it is applied once per theory filling and cached. Equal to `make_pseudo` to ~1e-13. |
| Objective | `objective.py` | R = Σ_j (1 − cos²(y_j, m_j)): per-column scale profiled in closed form (`a_j = y·m / m·m`), each column weighted by 1/‖y_j‖². Columns with a zero model count as fully missed. |
| Transmission | `objective.varpro` | τ(V) is a free Legendre series of degree 5. It contains the generator's exp(κV/100)(1 + c1V + c2V²) to ~1e-7, and it enters linearly, so it is profiled (alternating least squares, warm-started). This removes the transmission/broadening local minima. |
| Gate map | `gatemap.py` | V_cnp, lever arm and c_nl act only through the nearest theory filling, so the objective is a staircase with zero gradient. Search: table E[j, i] = misfit of observed column j against filling i, then about 195,000 gate maps by lookup, then exact local refinement. |
| Other instrument parameters | `fit.py` | dE0, γ_tip, T, lock-in, Gaussian width, σ_ν, r_cf by bounded least squares, alternating with the gate search, from two broadening starts. If the best misfit per column exceeds 2·10⁻⁴, a second, finer pass runs with more starts, on the best candidates only. |
| Proposers | `propose.py`, `cnn.py` | The table search alone, on all 86 cascades, with nominal instrument parameters, is robust to miscalibration. Optional: a CNN on current + dI/dV + mask. The proposers' top-k are united. |
| Decision | `decide.py` | p_k ∝ exp(−log(R_k + 10⁻⁷)/τ), with τ calibrated on fresh seeds; unfitted candidates get 0. This is a profiled approximation of the marginal likelihood, and it is named as such. The CNN is **not** multiplied in (same map, evidence counted twice). The answer is the node with the highest expected near-hit, Σ_k A[j,k] p_k, where A is the scorer's near matrix. Sigmas are posterior standard deviations, with floors of 0.01° for θ, 0.5 for ε and 0.05 for w0/w1. `validate_rows` refuses NaN, inf or non-positive sigmas. |
| Edge prior | `pipeline._edge_penalty` | **Off by default** (ablation). The generator drops columns outside the true cascade's filling range, which leaks ν_max. The bench reports the score with and without it. |

## Gates (checks.py)

| Gate | Command | Passing criterion |
| --- | --- | --- |
| G0 current is noise-free | `checks g0 --split test` | roughness of the split's current ≈ generator with `current_noise = 0`, ≪ generator with 0.005 nA |
| G1 operator = generator | `checks g1` | max relative difference ~1e-13; misfit at true parameters ~1e-14 |
| G2 recovery | `checks g2` | true cascade fitted to ≲1e-4 per column at level hard, from a nominal start |
| G3 identifiability | `checks g3 --pairs w0w1` / `--pairs eps2` | neighbours that the scorer does **not** forgive (other w0/w1, ε ± 2) fit worse than the truth |

The scorer forgives one step in θ (0.02 ≤ 0.021) and in ε (|Δε| ≤ 1), but requires w0/w1 to be exact, so G3 targets
w0/w1 and ε ± 2.

## Validation

`bench.py` draws maps exactly as `_pseudo_set.main` draws the official set (uniform cascade, profiles balanced per
level, jitter 0.7-1.3, float32 storage), runs the hunter and the starter-kit baseline on the **same** maps, scores
both with the official `score()`, and gives a bootstrap interval stratified by level for each score and for the
difference. `--split_half` calibrates τ on one half and evaluates on the other.

## Task 3 (explore.py)

The same engine fits real maps, with three changes:
- The objective is χ² with a noise level estimated from the data.
- Gaussian priors come from each panel's meta: gate calibration read off the paper, temperature and lock-in.
  They stop a good fit from hiding behind impossible instrument settings.
- The output is a table over all cascades plus a residual map in (V, ν), not a label.

The authors' twist angle is compared only afterwards.

Points to settle before reading physics off the fits:
- **Wong 2020 and Oh 2021 may not be the same device.** The README calls them two measurements of the same device,
  but the dataset's panel metadata give 1.13° with 0.4 % heterostrain for the Oh 2021 panels and 1.06° for Wong
  2020 fig. 1c. Check the papers panel by panel.
- **IPT is biased against QMC.** IPT makes the pinned windows narrower and the resets earlier; fit the QMC
  reference cascades with the same engine before reading ε.
- **A large residual is not, by itself, missing physics.** Digitisation, the bias window and unmodelled instrument
  effects can cause it too.

## Cost

About 10 s per candidate on one core (2 broadening starts), plus a second pass on flagged maps. With k = 10 that
is about 1.5-2 min per map, so the 240 test maps take about 1 h on 8 cores. The table proposer costs about 0.1 s
per cascade.

## Results so far (local data, not the official set)

These come from 4 cascades we computed with `tbg-ipt` (θ = 1.05°, ε = 5, 6, 7, 8, w0/w1 = 0.8, T = 11.6 K,
`IPT_TERMS=lmf`, `--dw 0.5`) and maps drawn the official way:

| Check | Result |
| --- | --- |
| G0 on the local test split (24 maps) | roughness median 3.5e-3, the same as the generator with `current_noise = 0` (3.5e-3); with 0.005 nA it is 1.1e-1. Verdict: noise-free |
| G1 (12 maps, all profiles and levels) | operator vs generator 2.5e-14; misfit at the true parameters 4.3e-15 |
| Unit tests (`pytest -q`, toy cascades) | 27 passed, including G1 for 4 profiles × 3 levels and G2 on hard maps |
| Bench, 18 fresh maps (6 per level), paired | hunter near 1.00 and exact 1.00 at every level; baseline near 1.00 / 1.00 / 0.83 (easy / medium / hard). True-cascade misfit per column: median 1.7e-9, max 2.0e-4; best wrong cascade ≥ 3.2e-3; median 44 s per map with 4 candidates |
| Task 3 on a synthetic real-like panel (current noise 0.01 nA) | finds the true cascade, χ²/dof 6.2 against 13.8 for the next one |

Four cascades separated by Δε ≥ 1 are much easier than 86 cascades with three w0/w1 values. G3 on w0/w1
neighbours and the full bench need the official data.

## Local test data

`tools/make_local_dataset.py` builds a dataset in the official layout from `tbg-ipt` sweep folders, with
pseudo-experiments drawn the official way. We used it to test the whole pipeline on four cascades we computed
ourselves (θ = 1.05°, ε = 5-8, w0/w1 = 0.8) where huggingface.co was unreachable. **Those numbers are not an
estimate of the test score**: that needs the 86 official cascades (`bench.py` on the real data).

## Results on the official data (16 December 2026)

Run on the official Hugging Face dataset (86 IPT cascades, 60 dev maps, 240 test maps from the secret seed).

| Check | Result |
| --- | --- |
| G0 on the official **test** split (240 maps) | roughness median 4.5e-3, max 3.0e-2; generator with `current_noise = 0`: 5.0e-3 / 2.5e-2; with 0.005 nA: 1.0e-1. Verdict: noise-free. Dev split: same verdict |
| G1 on the official cascades (24 maps) | operator vs generator 3.4e-14; misfit at the true parameters 4.4e-15 |
| Dev split (60 maps, answers known) | **near 1.00 / 1.00 / 0.95, overall 0.975** (baseline 0.833); exact 1.00 / 1.00 / 0.90. The true cascade has the lowest misfit on 59 of 60 maps (smallest margin to the next cascade ×3.1) |

The one dev miss (pe_2730, hard, miscalibrated) was a failed optimisation, not a lack of identifiability: from the
usual starts (tip gating γ_tip = 0) the true cascade stalled at 2.6e-2 per column and ranked 18th; from
γ_tip = +1.2 meV/ν it reaches 6e-4, ten times better than the best wrong cascade (6.9e-3).

Changes made after running on the official data:
- **Speed (same results).** `objective.varpro` solves the normal equations with per-column Gram matrices
  computed once (an error δ in the transmission changes the misfit only at O(δ²)); `render.Operator` crops the
  broadened rows to the bias window ± 60 meV. One fit: ~200 s → ~13 s; G1 and the unit tests unchanged.
- **Rescue** (`Hunter.rescue`, `fit.GAMMA_STARTS`): when no cascade fits below 1e-3 per column after widening to
  all 86, the 24 best are refitted from γ_tip = ±1.2 starts, then the finer pass on the best two.
- **Decision tie tolerance** (`decide.TIE_TOL = 0.01`): an expected near-hit within 0.01 of the best counts as a
  tie and goes to the most probable node, as the code comment intended (a 1e-9 tolerance let stray mass of ~1e-4
  move answers to a neighbour). Dev: same near-hit rate, exact 0.70 / 0.95 / 0.60 → 1.00 / 1.00 / 0.90.
- **Calibration**: τ = 0.44, fitted on the dev fits (`models/calibration.json`); it barely matters because the
  misfit gaps are large.
- `predict` recomputes the decision from the cached misfits, so recalibrating does not refit.

Cost on 14 workers (16-core machine): about 8-10 min per map per worker, 66 min for the 60 dev maps.

## Running everything on GitHub Actions

- `.github/workflows/ci.yml`: unit tests on every push and pull request (toy cascades, no dataset).
- `.github/workflows/pipeline.yml` (Actions tab → *pipeline* → *Run workflow*): the whole run, end to end.
  1. `prepare`: dataset download (cached by dataset revision), unit tests, gates G0 (test and dev, blocking) and G1.
  2. `fit`: 15 parallel shards (dev 3, test 12; `predict --shard i/n`), ~1 h each on a 4-vCPU runner. Fits are
     cached per map and saved even after a timeout, so re-running a failed shard resumes it; the cache key hashes
     the fitting code only.
  3. `task2`: τ calibrated on the dev fits (`hunt.calibrate`), dev score, `submissions/hunter_test.csv`;
     `--require_cached` makes it fail if any map is missing instead of silently refitting.
  4. `task3`: the four STM panels (Wong 2020 fig. 1c low/high res, Oh 2021 fig. 1c/1d; dI/dV, |ν| ≤ 3.9,
     86 cascades each) and the IPT vs QMC bias (`hunt.task3 features`, `hunt.task3 blind`).
  5. `report`: `results/REPORT.md` (`hunt.report`) in the run summary and the `results` artifact; with
     *commit_results* checked, the submission, calibration and report are committed back.
- `scripts/run_all.sh` runs the same sequence on one machine.

## Task 3 engine changes for real data

- Only the flat-band columns are fitted (|ν| ≤ 3.9 under the authors' calibration; `--nu_window`) and, for dI/dV,
  |V| ≤ 60 mV (`--emax`). Beyond |ν| = 4 the remote bands are the brightest features of the maps; kept, they
  dragged the gate map and the broadening (Wong 2020 fig. 1c: χ²/dof 3640 → 1070, prior penalty 451 → 21).
- Wider bounds than for the pseudo-experiments (`explore.LO_R/HI_R`): σ_E up to 20 meV, σ_ν up to 0.3,
  dE0 ±10 meV, γ_tip ±8 meV/ν, transmission background. Otherwise the unmodelled broadening went into the measured
  temperature and lock-in amplitude.
- Starts from tip gating ±1.2 meV/ν as in task 2, and the fits over the 86 cascades run in parallel (`--workers`).
- IPT vs QMC (`hunt.task3 features`): the total width of the pinned windows over ν ∈ [0, 4) is 2.60 for the QMC
  reference (cascade_plot_2: THF, no strain, 11.6 K, the IPT grid's model and temperature) and at most 2.15 over
  the 86 IPT nodes (1.65-1.80 at θ ≈ 1.05°, w0/w1 = 0.8, ε = 6). IPT narrows the windows by about 30 %, and the
  width grows with ε, so an IPT fit of a QMC-like sample is pushed to large ε: read a large fitted ε as biased
  upward. The QMC run's (θ, ε, w0/w1) are not stated in its README; we assume the THF set of Rai, Crippa et al.
- The theory μ(ν) stored with the IPT grid (~200 meV over ν = 0-3.5 at ε = 6) includes the uniform Hartree term
  and is not comparable as is with the measured μ(ν) (~20 meV); only the jumps at integer fillings would be.

## The IPT twin of the QMC reference (tbg-ipt)

tbg-ipt's default parameters are the THF set of arXiv:2509.18256 (θ = 1.05°, w0/w1 = 0.8, ξ = 10 nm, ε = 6). With
Lorenzo Crippa's mean field (`IPT_TERMS=lmf`) and T = 11.6 K this is the model and temperature of the QMC
reference `cascade_plot_2`. The dataset does not state the QMC run's θ, ε or w0/w1 (`theory/qmc/README.md`,
`for_ai.pdf`): we **assume** the standard THF point of the paper it cites (Rai, Crippa et al., PRX 14, 031045 (2024)).
Under that assumption an IPT cascade there differs from the QMC only by the impurity solver
(`scripts/run_twin.sh`; 40 of 41 fillings converged, ν = 4.0 did not and is dropped).

| cascade | pinned width per [k, k+1), k = 0..3 | total | resets |
| --- | --- | --- | --- |
| QMC (CT-HYB) | 0.70, 0.75, 0.70, 0.45 | **2.60** | 1.23, 2.27, 3.38 |
| IPT twin, same point | 0.40, 0.35, 0.40, 0.40 | **1.55** | 0.28, 1.33, 2.08 (+2.42, 2.83), 3.42 |
| IPT grid θ = 1.04, ε = 6 | 0.40, 0.35, 0.40, 0.50 | 1.65 | as the twin |
| IPT grid θ = 1.06, ε = 6 | 0.40, 0.50, 0.40, 0.50 | 1.80 | as the twin, + 1.98 |

(Ridge of the total A smeared by 2 meV, pinned = within 4 meV of E_F, reset = ridge jump > 8 meV; `task3 compare`.)

- At identical parameters IPT narrows the pinned windows by about 40 % (1.55 against 2.60): the solver bias,
  measured without any assumption on the QMC run's parameters.
- The twin sits between the grid nodes θ = 1.04 and 1.06 at ε = 6: our tbg-ipt run reproduces the official grid.
- The resets are not uniformly earlier: in [2, 3) much earlier and split (2.08 against 2.27), in [1, 2) slightly
  later (1.33 against 1.23).
- No IPT node reaches the QMC width (at most 2.15, growing with ε), so an IPT fit of a QMC-like real sample is
  pushed to large ε: a large fitted ε is biased upward.

## Task 1 and 3 on the real maps: signatures, the dip at E_F, particle-hole asymmetry (16 December 2026)

### Robust signatures (`hunt/signatures.py`, `task3 signatures`)

The ridge criterion (column maximum within 4 meV of E_F) finds no pinned window on Wong 2020: the real peaks are
broad, shifted by tip gating, and the remote bands win the maximum. Three observables replace it, applied by the
same code to data, theory (QMC, tbg-ipt runs, grid nodes) and fits (theory through the fitted instrument):
weight within 4 meV of E_F over the window mean W(nu) (pinned = W at least half its maximum), the centroid E_c(nu)
(resets = its jumps, branch energies = E_c either side), and dip(nu) = 1 - D(E_F) / min(highest peak left and right
within 15 meV) (> 0 a dip at E_F, < 0 a peak at E_F).

| map | pinned fraction / median dip per interval (|E| <= 40 meV) | E_F-weight minima |
|---|---|---|
| Wong 2020 low res, 6 K | [-3,-2) 0.38/-0.03, [-2,-1) 0.90/-0.04, [-1,0) 0.58/-0.11, nu > 0: 0.00/+0.75..+0.99 | -2.10, -1.10 |
| Oh 2021 Device B (= Wong's device), 0.2 K | [-4,-3) 0.38/-0.06, [-3,-2) 0.64/+0.20, [-2,-1) 1.00/-0.31 | -2.60 |
| Oh 2021 Device A (1.13 deg, 0.4 %), 0.25 K | pinned on both sides except [-1,0) 0.00/+0.76 and [2,3) 0.42/+0.55 | -2.50, 0.00, 2.16, 3.04 |
| QMC, THF, 11.6 K | 0.44-0.58 per interval, dip within +-0.03 | -3.12 ... 3.12 (every integer) |

The minima of dI/dV(E_F, nu) at integers that Wong 2020 reports (found here at -1.03, -2.09) are reproduced by every
theory (QMC prominences 4-10): they are the resets, not missing physics. What the symmetric-phase theory cannot give
is a dip *in energy* at a non-integer filling.

### The dip at E_F

* One dip at every nu (A -> A [1 - d exp(-E^2/2w^2)], before the broadening) is rejected by the fit (d -> 0): the hole
  side of Wong has a peak at E_F. Per band of nu (instrument of the best fit fixed) the dip is strong in
  nu in [-2, 2) and absent for |nu| >= 2 (`explore --gap_top`, `analysis.json`).
* Wong's electron side carries no weight at E_F at any nu > 0 (W ~ 0.1, dip ~ +0.95); near the CNP (|nu| <~ 1) the
  peak sits 5-15 meV from E_F on both sides of both datasets, where every theory pins it.

### Hypotheses tested for the particle-hole asymmetry and the CNP region

| hypothesis | test | verdict |
|---|---|---|
| constant-current feedback (Wong 2020 ED Fig. 1) | changes the dI/dV *magnitude*; our observables are per-column normalised | does not explain the line shape |
| tip-induced band bending (Xie et al., Nature 572, 101 (2019)) | shifts the gate response of one flat band; "negligible influence on the line shape" (their simulation) | gate map yes, dip no |
| particle-hole breaking terms of the THF model | tbg-ipt at nu = +-0.5..2.5, 6 K: v*'' <= 0.3 meV (tbg-ipt README); f-f hopping t0 = 2 meV: mu(+nu) = -mu(-nu), n_f(+nu) = 1 - n_f(-nu) exactly | the model stays symmetric |
| finite f-f hopping de-pins (Wong 2020 Methods) | t0 = 2 meV: peak within 1.5 meV of E_F, W 5.75 vs 6.03 at nu = 0.5 | does not reach 5-15 meV |
| temperature (6 K vs grid 11.6 K) | tbg-ipt at 6 K | pinning is stronger (W 6.0 vs 3.9) |
| heterostrain (QMC cascade_plot_3, 0.15 %) | same extractor | no dip (<= 0.07), no asymmetry |
| ordered K-IVC phase (QMC cascade_plot_5, 5.8 K) | same extractor | gap on nu in [-2.55, -2) (+0.69) like Oh at 0.2 K (+0.47 Device A, +0.20 Device B), absent in Wong at 6 K; inside the windows inconclusive (omega step 3.4 meV) |
| particle-hole asymmetry of the single-particle bands, beyond the THF model (Kang & Vafek, PRB 107, 075408 (2023): a previously overlooked term of the continuum model gives a non-negligible asymmetry near Gamma; Hou et al., PRB 111, 125140 (2025): different ordered states for electron and hole doping) | not in the grid, computed for nu >= 0 only, its nu < 0 side being the particle-hole mirror (`_pseudo_set.mirrored`), nor in tbg-ipt | **not tested**: open hypothesis |
| tip state / local AA-site asymmetry | the tip-crash sentence of Wong 2020 (Extended Data Fig. 6: "the valence flat band appear[s] to cross E_F without pinning") concerns another measurement (Device A, 1.01°, after a crash) and the valence band, while our anomaly is on the electron side | possible, not shown: no evidence for this map |

The fits of the hole side and of the electron side of Wong 2020 alone (`explore --nu_range`, in `run_task3.sh`) say
whether the hole side, which the theory describes, points to the same node as the whole map.

### Wong vs Oh: what the consistency test can and cannot be

Oh 2021, Methods: "As Device B is Device A from Ref. 20" (Ref. 20 = Wong 2020). The Oh panels of the hackathon
dataset (Fig. 1c,d) come from Oh's *Device A* (1.13 deg, 0.4 % heterostrain): a different sample. The Device B map
(Fig. 1f, nu ~ -3.9..-1.1, 0.2 K) is fetched from the authors' Zenodo record by `scripts/fetch_oh_deviceB.py` and
fitted like the others: it is the same-device test.

### Chemical potential (Zhang 2026, `task3 mu`)

Zhang's mu(nu) at 11.46 K resets at the integers (0.96, 2.02, 3.03); the IPT grid resets early (0.8, 1.8, 2.8), the
known IPT bias. The sawtooth amplitude of every grid node is 3.4-9x the measured one (closest at eps = 10): the
amplitude does not measure eps inside the grid. Planar tunnelling averages over the sample, which also lowers it.

### Results on the real maps (17 December 2026)

dI/dV channel, flat-band columns, blind fits (the measured twist is read only afterwards). Full table:
`results/real_experiments.csv`; per map: `explore/<map>/{summary,analysis}.json`, `best_fit.png`.

| map | T | best node (θ / ε / w0/w1) | σ_θ (top 5) | χ²/dof | with dip (d, w meV) | QMC / IPT twin χ²/dof | measured twist |
|---|---|---|---|---|---|---|---|
| Wong 2020 fig1c low res | 6 K | 1.08 / 4 / 0.7 | 0.015 | 929 | 927 (0.10, 15) | 1469 / 1055 | 1.06 |
| Wong 2020 fig1c high res | 6 K | 1.08 / 4 / 0.7 | 0.015 | 1520 | 1519 (0.08, 1.7) | 3028 / 2002 | 1.06 |
| Oh 2021 Device B fig1f (= Wong device) | 0.2 K | 1.00 / 4 / 0.7 | 0.032 | 77 | 58 (0.79, 14) | 89 / 94 | 1.06 |
| Oh 2021 Device A fig1c (0.4 % strain) | 0.2 K | 1.10 / 5 / 0.8 | 0.010 | 472 | 406 (0.86, 12) | 731 / 503 | 1.13 |
| Oh 2021 Device A fig1d (0.4 % strain) | 0.2 K | 1.04 / 10 / 0.9 | 0.015 | 91 | 88 (0.95, 15) | 93 / 95 | 1.13 |
| Wong low res, hole side only (ν −3.9..−0.1) | 6 K | 1.08 / 4 / 0.7 | 0.015 | 1004 | 1005 (0.00) | 1557 / 1322 | 1.06 |
| Wong low res, electron side only (ν 0.1..3.9) | 6 K | 1.00 / 4 / 0.8 | 0.023 | 259 | 179 (0.95, 11) | 270 / 276 | 1.06 |

* **ε and w0/w1 are stable** on the Wong device: ε = 4, w0/w1 = 0.7 on all three maps (two resolutions at 6 K and
  Device B at 0.2 K). θ is within 0.02 of the measured 1.06 at 6 K; at 0.2 K it moves to 1.00 (σ_θ 0.03), the
  pinned windows being cut by the gap at E_F (below).
* **QMC against IPT.** The best of 86 nodes beats the single QMC point on every map, but that comparison is not fair.
  At the same assumed point (QMC against the IPT nodes θ 1.04 and 1.06 at ε 6, `fits.json`) it is mixed: QMC fits
  worse on the 6 K hole-side maps (Wong low res 1469 vs 1112/1180) and on Oh fig1c (731 vs 496/483), better on Wong's
  electron side (270 vs 299/297), Device B (89 vs 97/95) and Oh fig1d (93 vs 98/101). We cannot conclude that the
  solver bias does not limit the fit.
* **χ²/dof of 77-1520** mean that even the best node is far from the data: the noise level from 4th-order
  differences underestimates the real error (correlated noise, digitisation, unmodelled instrument). Differences
  of χ² between nodes are dominated by the systematic misfit, and σ_θ (top 5) is a heuristic spread, not an
  uncertainty. We read ratios of χ² and stability across maps.
* **Dip at E_F: temperature-dependent.** At 6 K a ν-independent dip is rejected (d ≤ 0.10, ranking unchanged). On
  the same device at 0.2 K it is strongly favoured (d = 0.79, w = 14 meV, χ²/dof 77 → 58) and the best node does
  not change. This is a low-temperature gap at E_F, absent from the normal-state grid (11.6 K), as in the ordered
  QMC; it is consistent with the pseudogap Oh et al. report at 0.2 K.
* **Hole side vs electron side (particle-hole test).** Fitted alone, Wong's hole side gives the same node as the whole
  map (1.08 / 4 / 0.7) and rejects the dip (d = 0.00): the theory describes it, and it carries the answer of the
  whole map. The electron side alone moves to θ 1.00, needs the deepest dip allowed (d = 0.95, χ²/dof 259 → 179) and
  the dip changes its best node: there the grid has no counterpart of the data. In data space (same extractor on data
  and fit, `explore/signatures.json`) the dip distance is 0.22 on the hole side against 0.89 on the electron side.
* **Oh Device A** needs the instrument at its bounds (σ_E = 20 meV, T_exp = 15 K, prior penalty 2271): the 0.4 %
  heterostrain broadens the bands and the grid has no strain. The top 5 spans θ 1.08-1.10 for 1.13 measured, and with
  the dip the best node moves to θ 1.00 / ε 4: on this sample θ is not identified, ε and w0/w1 only loosely. Fig. 1d
  of the same sample confirms it: its 5 best nodes lie within 0.7 in χ²/dof (91) over θ 1.04-1.08 and ε 6-10.
* **Blind QMC test** (`task3 blind --n 8`, run on GitHub Actions, run 50028549215, the local run having been stopped
  for lack of memory; `explore/qmc_blind.json`). 8 pseudo-experiments built from the CT-QMC reference, 4 instrument
  profiles × easy/medium, fitted against the IPT grid. In the file, `answer` is **our engine's decision**, not the
  truth; the truth is the assumed QMC point (θ 1.05, ε 6, w0/w1 0.8).

  | | θ | ε | w0/w1 |
  |---|---|---|---|
  | lowest-misfit node (8 fits) | 1.00 (7), 1.02 (1) | 10 (8) | 0.9 (8) |
  | decision (near-mass), 8 fits | 1.02 (8) | 9 (8) | 0.8 (8) |
  | error of the decision | -0.03 | **+3** | 0 |

  - The solver bias predicted by the twin is seen: IPT pins less than QMC, so the fit makes up the wider QMC windows
    with a much larger ε (+3 to +4) and a slightly smaller θ (-0.03 to -0.05). 0 / 8 near hits.
  - The best misfit is 0.008-0.013 per column against ~1e-5 for a map made from the grid: three orders of magnitude,
    a reliable flag that the source is off the grid.
  - Fitted T_exp 9.5-13 K for 11.6 K in the QMC; γ_tip 0.2-0.6 meV/ν absorbs part of the bias.
  - For the real maps: ε = 4 and w0/w1 = 0.7 are both at the **lower edge** of the grid. An optimum on the edge says
    only that the data pull outward. The known IPT bias goes towards an even lower real ε: a direction, not a bound
    (measured on one QMC point whose parameters are assumed).
* **θ on the Wong device** is identified to about ±0.04° only (1.08 at 6 K, 1.00 at 0.2 K): the agreement with the
  measured 1.06° at 6 K is read with that reserve.
* **Zhang 2026.** The reset positions (0.96, 2.02, 3.03 against 0.8, 1.8, 2.8) are the clean part: an independent
  confirmation of the "resets too early" bias of IPT. The amplitude gap mixes the remaining Hartree term and the
  average over the sample.

### Proposed conclusion

> The engine identifies the pseudo-experiments almost perfectly (dev 0.975, a bootstrap range of about 0.93-1.00).
> On the real data of the Wong device it lands reproducibly on the same edge of the grid (ε = 4, w0/w1 = 0.7) on
> three maps and two temperatures, and on θ to about ±0.04° (1.08 at 6 K for 1.06 measured, 1.00 at 0.2 K). The grid
> describes the hole side, not the electron side nor the region near charge neutrality: the hole side alone gives
> the whole-map answer with no dip, the electron side needs a dip that the grid lacks. At 0.2 K a gap at E_F is
> needed, compatible with the ordered QMC (K-IVC). On the strained Device A, θ is not identified.
>
> For the theory's failures we excluded by direct test the constant-current feedback, the tip band bending,
> heterostrain up to 0.15 %, the temperature, the f-f hopping and the particle-hole breaking terms of the THF model.
> The missing physics on the electron side is most plausibly an intrinsic electron-hole asymmetry of the bands beyond
> the THF model (not tested), an ordered state, or a local effect (tip, AA site; possible, not shown).
>
> The measured IPT bias (narrower pinned windows, resets too early, the latter confirmed by Zhang 2026) pushes ε up:
> on QMC-made maps the decision is off by +3 in ε. It places the real ε at the lower edge of the grid or below.
