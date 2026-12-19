# Cascade Hunters: submission

**Team repository (public, reproduces everything):** https://github.com/SAAR-Lab/cascade-hunters
**Scored file (task 2):** [`submissions/hunter_test.csv`](submissions/hunter_test.csv): 240 rows,
`id, theta, eps, w0w1, theta_sigma, eps_sigma, w0w1_sigma`.
**Full write-up:** [SOLUTION.md](SOLUTION.md). **Generated report:** [results/REPORT.md](results/REPORT.md).

> **In one sentence.** We do not train a model to guess the cascade: we **invert the public generator**. Each map
> is re-rendered without noise for candidate cascades, the instrument is fitted until the current is reproduced,
> and the candidates are ranked by that fit. The same engine is then turned to the real STM maps.

---

## Task 2 (Identify, scored)

### Method (`src/cascade_hunters/hunt/`)

| Step | What it does |
|---|---|
| Exact operator (`render.py`) | Re-implements `make_pseudo` (vectorised, broadening cached per filling); equal to the generator to ~1e-13 (gate G1). |
| Noise-free channel (gate G0) | The current channel of the pseudo-experiments carries no additive noise: jitter and glitches multiply whole columns, so a per-column scale removes them. Checked on the official test and dev files. |
| Objective (`objective.py`) | R = Σ_columns (1 − cos²(data, model)); per-column scale and a degree-5 Legendre transmission are profiled out (variable projection). |
| Gate map (`gatemap.py`) | The gate calibration acts through a staircase with zero gradient: table search over ~195,000 gate maps, then exact refinement. |
| Instrument (`fit.py`) | dE0, tip gating γ_tip, T, lock-in, broadening, σ_ν, r_cf by bounded least squares, alternating with the gate search. |
| Shortlist and widening | Table search over all 86 cascades proposes; the shortlist widens 10 → 20 → 40 → 86 while the best fit is poor; a **rescue** refits from γ_tip = ±1.2 meV/ν starts when nothing fits below 1e-3 per column. |
| Decision (`decide.py`) | Calibrated softmax of −log R (τ = 0.44 fitted on dev), answer = node with the highest expected near-hit under the scorer's own tolerance matrix; ties within 0.01 go to the lowest-misfit node. σ = posterior standard deviations with floors (0.01°, 0.5, 0.05). |

### Results

| Split | easy | medium | hard | overall (weighted 1:2:3) |
|---|---|---|---|---|
| Dev, near hits (60 maps, answers known) | 1.00 | 1.00 | 0.95 | **0.975** (baseline 0.833) |
| Dev, exact hits | 1.00 | 1.00 | 0.90 | |

* The true cascade has the lowest misfit on **59 of 60** dev maps; the smallest margin to the next cascade is ×3.1.
  The one miss (pe_2730, hard, miscalibrated) was an optimisation failure, not a lack of identifiability: from
  γ_tip = +1.2 the truth fits ten times better than any wrong cascade. This is why the rescue was added.
* **Test (240 maps):** the rescue was needed on 6 maps; their best misfit went from 1-6e-3 to 1e-5-1e-11 per column
  (1.5e-3 for pe_1560). The winner lay outside the table search's top 10 on only 2 of 234 maps, so widening matters.
* **How to read the dev score.** 0.975 is the best estimate available for test, not a test score. It rests on 20
  hard maps with one miss: a bootstrap stratified by level gives about 0.93-1.00 (easy and medium had no miss, so the
  bootstrap cannot see errors there). τ and the tie tolerance were chosen on dev and evaluated on dev: the near-hit
  rate does not depend on them, but the exact-hit rate 1.00 / 1.00 / 0.90 is optimistic.
* **Sigmas.** 238 of 240 rows sit at the floors (0.01° for θ, 0.5 for ε, 0.05 for w0/w1). These floors equal the
  near-hit tolerances, so the 2σ coverage on θ and ε will equal the near-hit rate on them: they are not informative
  uncertainties, except for pe_3785 (σ_θ 0.024) and pe_6925 (0.013), where the posterior spreads over neighbours.
  The 6 rescued maps also sit at the floors, and we checked that this is justified rather than widening them by
  hand. Five reach on-grid misfits (1e-5 to 1e-11) with the next node 114 to 3e8 times worse. pe_1560 fits only to
  1.5e-3 per column, but the next node is still 12 times worse; even treating its residual as a systematic floor
  (posterior from R + R_best) leaves 1.3 % on the neighbour, a θ spread of 0.002°, below the floor.
* Unit tests: `pytest -q` (29 tests). Cost: ~10 min of one core per map; the 300 maps run in ~1 h on GitHub Actions
  (15 shards, `.github/workflows/pipeline.yml`).

---

## Task 1 (Compare): cascade features in experiment and theory

The usual ridge criterion (column maximum within 4 meV of E_F) finds **no** pinned window in Wong 2020: the real peaks
are broad, shifted by tip gating, and the remote bands take the maximum. We therefore defined three robust
observables (`hunt/signatures.py`) and apply **the same code** to data, theory (QMC, tbg-ipt, grid nodes) and to the
fits seen through the fitted instrument:

* **W(ν):** spectral weight within ±4 meV of E_F over the window mean (pinned when W ≥ ½ max);
* **E_c(ν):** centroid; its jumps are the **resets**, its values either side the **branch energies**;
* **dip(ν)** = 1 − D(E_F) / min(highest peak left, right within 15 meV): > 0 a dip at E_F, < 0 a peak.

| Map | Pinned fraction / median dip per ν interval | Minima of the E_F weight |
|---|---|---|
| Wong 2020, low res, 6 K | [−3,−2) 0.38/−0.03 · [−2,−1) 0.90/−0.04 · [−1,0) 0.58/−0.11 · ν > 0: 0.00/+0.75…+0.99 | −2.10, −1.10 |
| Oh 2021 Device B (= Wong's device), 0.2 K | [−4,−3) 0.38/−0.06 · [−3,−2) 0.64/+0.20 · [−2,−1) 1.00/−0.31 | −2.60 |
| Oh 2021 Device A (1.13°, 0.4 % strain), 0.25 K | pinned on both sides except [−1,0) 0.00/+0.76 and [2,3) 0.42/+0.55 | −2.50, 0.00, 2.16, 3.04 |
| QMC reference (THF, 11.6 K) | 0.44-0.58 per interval, dip within ±0.03 | every integer |

**Where theory works**
* **Pinning on the hole side**, on the same device at 6 K and at 0.2 K.
* **The minima of dI/dV(E_F) at integer fillings** that Wong reports (we find them at −1.03 and −2.09). Every theory
  reproduces them (QMC prominences 4-10): they are the resets, not missing physics.

**Where theory fails**
1. **Near charge neutrality** (|ν| ≲ 1): the data peak sits 5-15 meV away from E_F on both sides, where every theory
   pins it at E_F.
2. **On Wong's electron side:** no weight at E_F at any ν > 0 (W ≈ 0.1, dip ≈ +0.95).
3. **At 0.2 K:** a gap at E_F appears inside the windows (Device B, [−3,−2): +0.20).

**Hypotheses for the failures, each tested quantitatively**

| Hypothesis | Verdict |
|---|---|
| Constant-current feedback (Wong 2020) | changes the dI/dV magnitude only; our observables are normalised per column |
| Tip-induced band bending (Xie 2019) | shifts the gate response; "negligible influence on the line shape" |
| Particle-hole breaking terms of the THF model; f-f hopping t0 = 2 meV (tbg-ipt runs) | the model stays exactly symmetric; the peak stays within 1.5 meV of E_F |
| Temperature (6 K instead of 11.6 K, tbg-ipt) | pinning gets *stronger* |
| Heterostrain 0.15 % (QMC set 3) | no dip, no asymmetry |
| Ordered K-IVC phase (QMC set 5, 5.8 K) | gap on [−2.55, −2) like Oh at 0.2 K; absent in Wong at 6 K |
| Particle-hole asymmetry of the single-particle bands beyond the THF model (Kang & Vafek, PRB 107, 075408 (2023); Hou et al., PRB 111, 125140 (2025)) | **not tested**: absent from the grid (computed for ν ≥ 0 only; its ν < 0 side is the particle-hole mirror, `_pseudo_set.mirrored`) and from tbg-ipt; open hypothesis |
| Tip state / local AA-site asymmetry | possible, not shown. The tip-crash sentence of Wong 2020 (Extended Data Fig. 6, "the valence flat band appear[s] to cross E_F without pinning") concerns another measurement (Device A, 1.01°, after a crash) and the *valence* band, while our anomaly is on the electron side: it is no evidence for this map |

---

## Task 3 (Explore): where the real samples sit (blind fits)

dI/dV channel, flat-band columns only, wider instrument bounds for real data, χ² against a noise level estimated
from the data. **The measured twist angle is read only after the fit.** Every fit also includes:
* the CT-QMC reference and our IPT twin of it as extra candidates;
* a test of a dip at E_F;
* the attribution of the χ² gap between the best and next nodes to (ν, E) regions.

| Map | T | Best node θ / ε / w0/w1 | σ_θ (top 5) | χ²/dof | With dip at E_F (depth, width) | QMC / IPT twin χ²/dof | Measured |
|---|---|---|---|---|---|---|---|
| Wong 2020 fig1c low res | 6 K | **1.08 / 4 / 0.7** | 0.015 | 929 | 927 (0.10, 15 meV), rejected | 1469 / 1055 | 1.06° |
| Wong 2020 fig1c high res | 6 K | **1.08 / 4 / 0.7** | 0.015 | 1520 | 1519 (0.08), rejected | 3028 / 2002 | 1.06° |
| Wong low res, hole side only | 6 K | **1.08 / 4 / 0.7** | 0.015 | 1004 | 1005 (0.00), rejected | 1557 / 1322 | 1.06° |
| Wong low res, electron side only | 6 K | 1.00 / 4 / 0.8 | 0.023 | 259 | 179 (0.95, 11 meV), best node changes | 270 / 276 | 1.06° |
| Oh 2021 Device B fig1f (= Wong's device) | 0.2 K | 1.00 / **4 / 0.7** | 0.032 | 77 | 58 (0.79, 14 meV), best node unchanged | 89 / 94 | 1.06° |
| Oh 2021 Device A fig1c (0.4 % strain) | 0.2 K | 1.10 / 5 / 0.8 | 0.010 | 472 | 406 (0.86, 12 meV), best node changes | 731 / 503 | 1.13° |
| Oh 2021 Device A fig1d | 0.2 K | 1.04 / 10 / 0.9 | 0.015 | 91 | 88 (0.95, 15 meV), best node changes | 93 / 95 | 1.13° |

**How to read χ²/dof.** Values of 77 to 1520 mean that even the best node is far from the data: the noise level,
estimated from 4th-order differences, underestimates the real error (correlated noise, digitisation, instrument
effects not modelled). Differences of χ² between nodes are therefore dominated by the systematic misfit, and
"σ_θ (top 5)" is the spread of the 5 best nodes, a heuristic, not an uncertainty. We read **ratios of χ²** and,
above all, **stability across maps**.

Table: [`results/real_experiments.csv`](results/real_experiments.csv). Per map, in `explore/<map>/`:
`summary.json`, `analysis.json`, `cascades.csv` and `best_fit.png`.

### The four judging points

**1. Which features drive the fit.**
* The χ² gap between the best node and its neighbours comes from the **branch energies**. On Wong high res the
  largest shares of the gap come from plateau columns at |E| > 30 meV (0.60) and at 10-30 meV (0.36), then from
  columns near integer filling at 10-30 meV (0.27). The shares can be negative, so they do not add up to 1.
* It does **not** come from the weight at E_F: the dip test changes neither the ranking nor θ on Wong.
* In data space, the fitted model matches the measured W(ν) and E_c(ν) far better on the hole side than on the
  electron side (dip distance 0.22 against 0.89).

**2. Consistency: Wong 2020 and Oh 2021 Device B are the same device.** Oh 2021, Methods: "Device B is Device A from
Ref. 20" (Ref. 20 = Wong 2020). The Device B map is not in the hackathon dataset; we fetch it from the authors' Zenodo
record (`scripts/fetch_oh_deviceB.py`).
* **ε = 4 and w0/w1 = 0.7 agree** on all three maps of the device (two resolutions at 6 K, Device B at 0.2 K).
* **θ differs:** 1.08 at 6 K and 1.00 at 0.2 K. On this device θ is therefore identified to about ±0.04° only, and
  the agreement with the measured 1.06° at 6 K must be read with that reserve.
* At 0.2 K the fit requires a deep gap at E_F (depth 0.8, 14 meV), absent at 6 K and absent from the normal-state
  grid. Adding the gap leaves the cascade unchanged, but the gap cuts the pinned windows that fix θ. Device B also
  covers only ν −3.9…−1.1.
* **The hole side of Wong, fitted alone, gives exactly the whole-map answer** (1.08 / 4 / 0.7, no dip). The answer
  is carried by the side the theory describes.
* **Device A of Oh (0.4 % heterostrain) is a different sample**, and on it θ is not identified:
  * the instrument broadening goes to its bounds, because the grid has no strain;
  * on fig1d the 5 best nodes lie within 0.7 in χ²/dof over θ 1.04-1.08 and ε 6-10.

**3. The solver bias (IPT against QMC), measured and then propagated.**
* **Parameters of the QMC reference.** The dataset gives the model (THF), the temperature (11.6 K), no strain and
  the symmetric phase of `cascade_plot_2`, but **not θ, ε or w0/w1** (`theory/qmc/README.md`, `for_ai.pdf`). We
  assume the standard THF point of the paper it cites (Rai, Crippa et al., PRX 14, 031045 (2024)): θ 1.05°,
  w0/w1 0.8, with tbg-ipt's default interaction (U₁ = 57.95 meV), which our IPT run places between the grid nodes
  θ 1.04 and 1.06 at ε = 6. Every statement below depends on this assumption.
* **The IPT twin.** With tbg-ipt we computed the IPT cascade at that assumed point, with the same model, mean field
  and temperature (`scripts/run_twin.sh`).
  * At identical parameters IPT narrows the pinned windows by about 40 % (total width 1.55 against 2.60).
  * The resets move: much earlier in [2,3), slightly later in [1,2).
  * The twin falls between the grid nodes θ 1.04 and 1.06: our run reproduces the official grid.
* **Blind QMC test** (`task3 blind`, `explore/qmc_blind.json`, run on GitHub Actions): 8 pseudo-experiments made
  from the QMC reference (4 instrument profiles × easy/medium), fitted against the IPT grid. In that file `answer`
  is **our engine's decision**, not the truth; the truth is the assumed QMC point (θ 1.05, ε 6, w0/w1 0.8).

  | | θ | ε | w0/w1 |
  |---|---|---|---|
  | Lowest-misfit node (8 fits) | 1.00 (×7), 1.02 (×1) | 10 (×8) | 0.9 (×8) |
  | Decision (near-mass), 8 fits | 1.02 (×8) | 9 (×8) | 0.8 (×8) |
  | Error of the decision | −0.03 | **+3** | 0 |

  * The bias predicted by the twin is seen: IPT pins less than QMC, so the fit makes up the wider QMC windows with
    a much larger ε (+3 to +4) and a slightly smaller θ (−0.03 to −0.05). The decision misses on θ and ε, 0 / 8
    near hits.
  * The misfit, 0.008-0.013 per column against ~1e-5 on the grid, flags the off-grid source.
* **QMC against IPT at the same assumed point** (a fair comparison; the best of 86 nodes against one fixed QMC point
  is not). χ²/dof of the QMC reference vs the IPT grid nodes θ 1.04 and 1.06 at ε 6:

  | map | QMC | IPT 1.04 / 6 / 0.8 | IPT 1.06 / 6 / 0.8 |
  |---|---|---|---|
  | Wong low res | 1469 | 1112 | 1180 |
  | Wong high res | 3028 | 2070 | 1821 |
  | Wong, hole side | 1557 | 1268 | 1199 |
  | Wong, electron side | 270 | 299 | 297 |
  | Oh Device B (0.2 K) | 89 | 97 | 95 |
  | Oh Device A fig1c | 731 | 496 | 483 |
  | Oh Device A fig1d | 93 | 98 | 101 |

  The comparison is mixed: at the same point QMC fits worse on the 6 K hole-side maps and on Oh fig1c, better on
  Wong's electron side, Device B and Oh fig1d. We cannot conclude that the solver bias does not limit the fit.
* **Consequence for the real samples.** ε = 4 and w0/w1 = 0.7 are both at the **lower edge** of the grid. An optimum
  on the edge says only that the data pull outward, not where the true minimum is. The data sit at the low-ε edge,
  and the known IPT bias goes towards an even lower real ε; this is a direction, not a bound (the bias is measured on
  one QMC point whose parameters are assumed).

**4. Reproducibility.**
* `bash scripts/run_task3.sh` reruns every fit above from the spectra.
* `python -m cascade_hunters.hunt.report` rebuilds the tables.
* The CI workflow runs the same steps on GitHub Actions (`task3_only` input).

### Beyond the grid (stretch goal)

New tbg-ipt cascades, with the checks against QMC done first:
* the twin of the QMC point;
* runs at 6 K, the temperature of Wong's measurement;
* f-f hopping t0 = 2 meV, at ν = ±0.5…2.5.

None of these brings the theory closer on the electron side or near neutrality:
* the THF model stays particle-hole symmetric (μ(+ν) = −μ(−ν) exactly);
* cooling to 6 K *strengthens* pinning;
* t0 keeps the peak within 1.5 meV of E_F, when the data need 5-15 meV.

The missing physics is an **intrinsic electron-hole asymmetry** of the bands beyond the THF model (open, not
tested), an **ordered state at low temperature**, or a **local** effect (tip state, AA site; possible, not shown).
* The gap of Oh's data near ν −2.5 at 0.2 K matches the ordered (K-IVC) QMC set.
* It matches what Oh et al. report at low temperature.

We also compared the chemical potential of Zhang 2026. The clean part is the reset positions: 0.96, 2.02 and 3.03
measured, against 0.8, 1.8 and 2.8 in the IPT grid, an independent confirmation of the "resets too early" bias of
IPT. The sawtooth amplitude (3.4-9× smaller than every grid node) mixes the remaining Hartree term and the average
over the sample, so it cannot measure ε.

---

## Conclusion

> The engine identifies the pseudo-experiments almost perfectly (dev 0.975, a bootstrap range of about 0.93-1.00).
> On the real data of the Wong device it lands reproducibly on the same edge of the grid (ε = 4, w0/w1 = 0.7) on
> three maps and two temperatures, and on θ to about ±0.04° (1.08 at 6 K for 1.06 measured, 1.00 at 0.2 K). The grid
> describes the hole side, not the electron side nor the region near charge neutrality: the hole side alone gives the
> whole-map answer with no dip, the electron side needs a dip that the grid lacks. At 0.2 K a gap at E_F is needed,
> compatible with the ordered QMC. On the strained Device A, θ is not identified.
>
> The measured IPT bias (narrower pinned windows, resets too early, the latter confirmed by Zhang 2026) pushes ε up:
> on QMC-made maps the decision is off by +3 in ε. It places the real ε at the lower edge of the grid or below. The
> missing physics on the electron side is most plausibly an intrinsic electron-hole asymmetry beyond the THF model
> (not tested), an ordered state, or a local effect.

## Reproduce

```bash
pip install -e ".[hunt]"
bash scripts/run_all.sh          # gates G0/G1, task 2 (dev score, calibration, test CSV), task 3, report
bash scripts/run_task3.sh        # task 1/3 only: real-map fits, signatures, QMC blind test, Zhang mu
bash scripts/run_twin.sh         # IPT twin of the QMC point (needs tbg-ipt checked out next to this repo)
pytest -q
```
