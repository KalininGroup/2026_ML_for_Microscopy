# automatic_alignment

This is team **Tilcayos**' solution to the official challenge **Titan column, level 1: the projection system** (Challenge 2.4) of the *ML in Microscopy Hackathon 3*. It estimates the hidden geometry of the projection system of a Titan 300 TEM from **37 images**, out of a budget of 3000. It does this with a physical model of the column and image analysis, not a black box.

> **Final submission (17 Dec 2026):** [`submissions/titan-l1/`](submissions/titan-l1/README.md) contains the two-page document, the two-minute video, the submission file, the identifiability map and the results on three seeds.

- Official challenge: [`christophys/MLM3_Challenges/titan_column_L1`](https://github.com/christophys/MLM3_Challenges/tree/main/titan_column_L1) (local copy in [`challenge/README.md`](challenge/README.md))
- Harness: [`mlm3.column_oracle`](https://github.com/christophys/MLM3_Challenges/tree/main/mlm3/column_oracle) · Physical model: EDMORE / `emtwin`
- Implemented level: **L1**, 18 hidden parameters. Levels L2 and L3 were not attempted (see [Scope](#scope-l1-only-l2-and-l3-not-attempted)).

### Team Tilcayos

- Diego Hernan Loza Fernandez
- Félix Ugarte Cejas
- José Omar Arzabe Maure
- José Luis Fernández Miranda
- Laura Andrea Nina Peñaloza
- Nancy Ninoska Tapias Pozo
- Oscar Contreras Carrasco
- Sergio Cespedes Montaño

### Quick check for the jury (≈10 minutes)

Needs Linux (checked on Ubuntu in CI), Git and [`uv`](https://docs.astral.sh/uv/) (uv fetches Python 3.12 if it is missing). `setup.sh` clones the official harness and EDMORE next to this repository, so clone it inside an empty folder:

```bash
mkdir mlm3 && cd mlm3
git clone https://github.com/fznumber/automatic_alignment.git
cd automatic_alignment
./scripts/setup.sh                 # pinned MLM3_Challenges + EDMORE, .venv, environment check
source activate.sh
python -m pytest tests -q          # 170 tests, ≈3.5 min: 168 pass, 2 skip (they need local outputs/)
python -m mlm3.column_oracle.score submissions/titan-l1/submission_L1_seed3.json
# -> score 0.578  (accuracy 0.537, interval 0.639)
```

The same steps run on every push in GitHub Actions ([`.github/workflows`](.github/workflows/)) on a clean Ubuntu machine. To rerun the whole method on a practice seed, see [Running](#6-running) (≈3 h per seed).

---

## 1. The challenge in 30 seconds

The hidden quantities are the position, Glaser field half-width and gain of four lenses (diffraction, intermediate, projector 1 and projector 2), plus the position, gain and coil rotation of two image deflectors: 18 numbers in total. Each element can only be excited on its own, and the only measurement is a photograph of a 463 nm cross grating on the BM-Ceta camera. For every parameter the submission gives `[value, 1σ]` and an identifiability verdict (`well`, `coarse` or `not`).

```text
score = 0.6 · mean(accuracy) + 0.4 · mean(interval score)
accuracy_j = max(0, 1 − |error_j| / σ_prior,j)
```

Submitting the nominal design unchanged scores about 0.4. Ties are broken in favour of fewer acquisitions.

![Real grating images at different excitations](docs/figures/images.png)

*Each lens changes the magnification, the size of the illuminated disc and the rotation of the grating. With projector 2 at 1.10 the grating period drops to 2.9 px, close to the Nyquist limit (2 px). That image turns out to be the key to the problem (§4).*

## 2. Results

The same frozen protocol was run on the three practice seeds. The data are in [`submissions/titan-l1/results.json`](submissions/titan-l1/results.json) and can be regenerated with `research/deliverable_results.py`.

| Practice seed | Nominal | Median of 4 fits | **Submitted (median + shrinkage)** | Accuracy |
|---|---:|---:|---:|---:|
| 3 | 0.414 | 0.584 | **0.578** | 0.537 |
| 777 | 0.470 | 0.294 | 0.429 | 0.361 |
| 5 | 0.398 | 0.206 | 0.378 | 0.291 |
| **Mean** | 0.427 | 0.361 | **0.461** | 0.396 |

```text
$ python -m mlm3.column_oracle.score submissions/titan-l1/submission_L1_seed3.json
score 0.578  (accuracy 0.537, interval 0.639)
```

![Score per seed: nominal, median and median with shrinkage](docs/figures/results_by_seed.png)

**What the numbers do and do not show:**

- The mean is 0.034 above the nominal, but that gain comes from seed 3. On seeds 777 and 5 the protocol scores **below** the nominal. With three seeds the improvement is **not significant**.
- Without shrinkage towards the prior, the method is **worse than doing nothing** (0.361 vs 0.427). Shrinkage is not a cosmetic tweak: it is what makes the method safe.
- The historical 0.538 artifact ([`artifacts/submission_L1_seed3.json`](artifacts/submission_L1_seed3.json)) is kept as a regression test. A single run of the current pipeline does not reproduce it, but the submitted pipeline beats it on seed 3.

![Accuracy of each member, of the median and of the shrunk median](docs/figures/members_vs_median.png)

*On seed 3 the median beats every member: each fit fails on different parameters, and the median keeps the value most of them get right. On seeds 777 and 5 the members are poor and similar to each other, so the median cannot correct them. There, shrinkage towards the nominal limits the damage but does not remove it.*

![Accuracy progress on seed 3](docs/figures/seed3_progress.png)

*How the seed-3 result was reached. First, we removed a filter of our own that deleted the only projector-2 image. Second, we switched to the observable document from the 12-variant extractor. Finally, we combined four fits with the median.*

## 3. How it works

```mermaid
flowchart TD
    A["Design: the organisers' 37 settings"] -->|"37 of 3000 acquisitions, public calls only"| B["Images of the 463 nm grating"]
    B --> C1["Fast extractor"]
    B --> C2["12-variant ensemble extractor"]
    C1 --> D["5 observables per image: beam centre x/y, log M, envelope radius, rotation"]
    C2 --> D
    S["Images simulated by the public model"] --> K["Extractor-bias calibration"]
    D --> K
    K -->|"target = observed − simulated + model"| F
    subgraph F["4 Gauss-Newton fits inside the prior box ±2.5σ"]
        F1["ensemble · core"]
        F2["ensemble · core · +2 iterations"]
        F3["fast · core"]
        F4["fast · full"]
    end
    F --> M["Component-wise median"]
    M --> R["Shrinkage towards the nominal: RMS 0.8 σ_p"]
    R --> O["Submission: values, σ = 0.5 σ_p and identifiability map"]
```

| Step | File | Why |
|---|---|---|
| Design | `design.py` | Reproduces the 37 settings of the official Fisher analysis. With the 12 ideal observables, all 18 parameters are `well` (CRB ≤ 2 % of the prior). |
| Acquisition | `acquire.py` | Resumable. The manifest records commands, exposure, binning, HT, current and the server counter. Against the server, it reads the seed from `info()`. |
| Observables | `measure.py` | Pure image analysis; it does not import the oracle. Quality flags (`near_nyquist`, …) are recorded but **never delete data** (see §4). |
| Calibration | `calibrate.py` | Runs the same extractor on simulated images so that its bias cancels in the fit target. |
| Members | `ensemble_members.py` | Four fits that differ only in blind choices: extractor, 3 or 5 observables, and iteration budget. |
| Aggregation | `aggregate_candidates.py` | Component-wise median plus shrinkage towards the prior. It never reads the truth. |
| Submission | `submit.py` | Claimed σ = 0.5 σ_p (constant) and the identifiability map from [`submissions/titan-l1/identifiability_L1.json`](submissions/titan-l1/identifiability_L1.json). |

## 4. What we learned

Details and figures for each point are in [`docs/INFORME_ANALISIS_Y_HALLAZGOS.md`](docs/INFORME_ANALISIS_Y_HALLAZGOS.md) (in Spanish).

1. **The information is in the data; the fit lands in the wrong place.** At our estimate the local posterior is 0.009 σ_p (median), yet the six worst parameters are off by 1.5–2.2 σ_p. The truth has a lower cost than our estimate (114 vs 229), but along the straight path between them the cost rises 54× (§3, §6.1, §6.11). This is consistent with multimodality or with a mismatch between the public model and the hidden column. It does not point to missing information.
2. **82 % of that barrier is a single entry:** the `log M` of the image with `projector_lens_2 = 1.10`. It is the only setting that strongly excites that lens, and its grating period is 2.9 px (Nyquist: 2 px) (§6.10).
3. **Two bugs of our own were blocking the solver.** A flag filter (`BLOCKED_FLAGS`) deleted exactly that image: accuracy was 0.12 with it and 0.33 without it (§5.5). A mask guard required exact equality and froze the descent precisely in the good region (§6.4).
4. **Combining works better than selecting.** The cost does not predict accuracy (Spearman −0.107 over 128 prior samples). Even so, the median of fits that fail on different parameters beats each of them (§6.13–6.14).
5. **The coherent extractor pair is the worst.** Using the same extractor on real and simulated data gives the lowest cost and the worst accuracy (0.19 vs 0.41) (§6.15).
6. **The model fit overshoots.** On seed 777 the estimate moves 1.67 σ_p (RMS) away from the nominal, while the truth is only 0.96 σ_p away. Shrinkage towards the prior corrects this without using the truth (§6.17–6.18).

![Cost profile between the estimate and the truth](docs/figures/barrier.png)

*Points 1 and 2. Data cost along the straight line from the best estimate to the hidden truth (seed 3). The truth sits at the noise floor, but in between the cost rises 54×. Almost all of that rise is one entry: the magnification of the image with projector 2 at 1.10. This is measured along this line only; on its own it does not prove that there are separate basins.*

![Cost vs accuracy over 128 prior samples](docs/figures/cost_vs_accuracy.png)

*Point 4. Over 128 points sampled from the prior, the cost does not rank accuracy. The best point by cost has accuracy 0.34, and the best point by accuracy (0.46) costs ten times more. This is why the protocol combines candidates instead of picking the lowest-cost one.*

![Shrinkage curve](docs/figures/shrinkage.png)

*Point 6. Total score as a function of the shrinkage target, using the production members. The crosses are the result without shrinkage; the dotted lines are each seed's nominal. With these members the mean is almost flat between 0.4 and 0.8 (0.462–0.468). The value 0.8 was frozen earlier with a different member set. It is not re-tuned on these seeds, because leave-one-seed-out showed that tuning it generalises worse. Shrinking more (0.4–0.5) would have helped seeds 777 and 5 and hurt seed 3: exactly the kind of decision that cannot be made by looking at the truth.*

### Identifiability

The verdicts come from the Fisher information of **our** design and **our** measurements: 37 settings × 5 observables, with the official noise. The 12 lens parameters are `well`. Position and gain of both deflectors are `coarse`, because a deflector shifts the beam by *gain × lever arm to the camera*: when only the beam centre is measured, the two are nearly degenerate. With the organisers' 12 ideal observables, the same design gives all 18 as `well`.

![Identifiability: CRB relative to the prior per parameter](docs/figures/identifiability.png)

### Tried and rejected

Every rule had to pass a pre-declared check on the three seeds (§6.16–6.21):

| Idea | Outcome |
|---|---|
| σ from the spread between members | Rejected: does not correlate with the error (r = −0.08) |
| σ from the distance to the nominal | Rejected: improves 1 of 3 seeds |
| Clipping residuals at 3σ in a direct fit | Best single estimator on seed 3 (0.50), but improves only 1 of 3 seeds → not submitted |
| Removing the common mode of the residuals | Worse than without it (accuracy 0.40 vs 0.44 on seed 3); stops at the first step |
| Tuning the shrinkage target per seed | Generalises worse (leave-one-seed-out 0.453 vs 0.473–0.481 for any fixed value) |
| Random search from the prior | 128 samples, none below the cost of the archived artifact |

### Limitations and next step

<img src="docs/figures/errors_by_parameter.png" alt="Error per parameter and seed" width="430" align="right">

- There are only three practice seeds, and the variance between seeds is high.
- The errors concentrate in the coupled image-lens chain (intermediate gain, projector-1 half-width, projector-2 gain) and in the deflector positions (figure).
- The claimed σ is constant and too small for the worst parameters. It does not yet depend on the identifiability map.
- **Next physical step**, with allowed calls and a few dozen more acquisitions:
  - excitation ladders for each lens, so that `projector_lens_2` does not depend on a single near-Nyquist image;
  - binning 1 and lower magnification in that setting, to recover the second grating harmonic;
  - deflector steps with the specimen out, in 2–3 different lens states, to separate position from gain.

<br clear="right">

### Scope: L1 only, L2 and L3 not attempted

Challenge 2.4 has three levels. We only solved and validated **L1**:

| Level | Hidden parameters | Default design | Organisers' identifiability (ideal observables) | Our status |
|---|---:|---:|---|---|
| **L1** projection system | 18 | 37 settings | 18 well | **Solved and validated on 3 practice seeds** |
| L2 + objective, C3, mini-condenser, beam deflectors | 33 | 69 settings | 31 well, 2 coarse (beam-deflector positions) | Not run |
| L3 whole column + C1, C2, C2 aperture, gun deflector, lens hysteresis | 52 | 87 settings | 37 well, 10 coarse, 5 not | Not run |

Why we stopped at L1:

- **L1 is not solved yet.** The protocol beats the nominal design only on one of three seeds (§2). Adding parameters on top of a fit that already lands in wrong basins would most likely make the problem harder, not easier.
- **Compute.** Each fit iteration needs one Jacobian probe per parameter on every setting. Relative to L1 that is about (33/18)·(69/37) ≈ 3.4× more work per iteration for L2 and (52/18)·(87/37) ≈ 6.8× for L3. One L1 member takes 35–50 min, so a single L2 member would take roughly 2–3 h and an L3 member 4–6 h. These are estimates; nothing was measured.
- **Missing pieces.** The code accepts the level in several places: `design.py` builds the L2/L3 plans, including the hysteresis pairs of L3, and `fit.py` builds the public model for the level in the manifest. It has never been run on L2/L3, though. Several things are still missing:
  - `diagnose_observables.py` only supports L1, so there is no identifiability map with our observables for L2/L3; the pipeline falls back to the organisers' Fisher verdicts there;
  - the fit has no explicit treatment of lens hysteresis, so it tracks no excitation history (needed for L3);
  - nothing has been checked on practice seeds.

What extending it would take, in order:

1. Run the existing pipeline on L2 with practice seeds 3, 777 and 5, and check that the observables still extract cleanly when condenser and objective settings change.
2. Extend `diagnose_observables.py` to L2/L3 and produce honest identifiability maps.
3. Apply the same pre-declared multi-seed gates used for L1.
4. Only then move to L3, adding hysteresis to the fit with the controlled excitation histories that `design.py --hysteresis-pairs` already plans.

## 5. Installation

Requirements: Python 3.12, [`uv`](https://docs.astral.sh/uv/) and Git. Clone this repository inside an empty folder: `setup.sh` places `MLM3_Challenges/` and `EDMORE/` next to it.

```bash
./scripts/setup.sh        # clones MLM3_Challenges and EDMORE at pinned commits, creates .venv, runs check_env.py
source activate.sh
```

To do it by hand:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt
source activate.sh
python check_env.py
```

The dependencies are looked up as sibling repositories (`../MLM3_Challenges`, `../EDMORE`) or at the paths in the `MLM3_CHALLENGES` and `EDMORE` environment variables. `activate.sh` sets `OPENBLAS_NUM_THREADS=1`; without it, each worker opens dozens of threads and the machine is overloaded.

## 6. Running

### Local practice pipeline

```bash
source activate.sh
./run_pipeline.sh L1 3           # ≈3 h per seed with 12 workers; writes outputs/submission_L1_seed3.json
# on a machine with fewer cores: FIT_WORKERS=4 ./run_pipeline.sh L1 3  (slower)
python -m mlm3.column_oracle.score outputs/submission_L1_seed3.json
```

Tuning variables: `FIT_WORKERS`, `FIT_ITERATIONS`, `FIT_MEMBERS`, `FIT_FLOOR` (σ, default 0.5), `FIT_SHRINK` (default 0.8) and `TEAM`. The defaults are those of the submission and are frozen.

### Official evaluation server

```bash
# terminal 1, from MLM3_Challenges
export EDMORE=/path/to/EDMORE
python -m mlm3.column_oracle.server --level L1 --seed 3 --port 8790

# terminal 2, here
source activate.sh
./run_pipeline.sh L1 3 server
```

The `server` backend only uses `mlm3.column_oracle.client.ColumnClient`, the same path as in the evaluation. The seed is read from the server, not from the argument.

### Resumable acquisition

```bash
python acquire.py --plan outputs/design_L1_rich.json --output outputs/run_L1_seed3 --backend local --seed 3
```

An interrupted run resumes without acquiring the same images again. If nothing is acquired, the manifest stays byte-for-byte identical. If the plan changes, use `--overwrite`.

### Submission material

```bash
python research/deliverable_results.py --json submissions/titan-l1/results.json   # 3-seed table (reads truth, practice seeds only)
python research/make_readme_figures.py                                            # figures in this README (docs/figures/)
python submissions/titan-l1/make_figures.py                                       # document figures (needs outputs/run_L1_seed3)
python submissions/titan-l1/video/build_video.py                                  # video (needs network for the TTS voice)
```

## 7. Tests and compliance

```bash
source activate.sh
python -m pytest tests -q        # 170 tests, ≈3.5 min in CI: 168 pass, 2 skip
```

- **The production pipeline never calls `truth()`.** Only `validate.py` and `research/` use it, and only on practice seeds (`< 1000`), to score offline.
- `tests/test_compliance.py` audits, statically and dynamically, that production code uses only the API implemented by `ColumnClient`, that it stays within the budget and that the submission follows the official schema.
- The image extractor is pure analysis and does not import the oracle.
- Artifacts record the SHA-256 of the code, plan, manifest and observables. Some tests fail if an artifact falls out of date with the code. The checks that compare against a local run in `outputs/` (not versioned) are skipped when that run is absent, as in a fresh clone.
- Full audit: [`docs/AUDITORIA_REGLAS.md`](docs/AUDITORIA_REGLAS.md) (in Spanish). §4.8 explains why combining candidates is not the same as selecting them with the truth.

## 8. Repository layout

```text
automatic_alignment/
├── design.py · acquire.py · measure.py · calibrate.py · fit.py   # production chain
├── ensemble_members.py      # independent ensemble members
├── aggregate_candidates.py  # median + shrinkage towards the prior (no truth)
├── submit.py                # submission JSON (σ and identifiability map)
├── diagnose_observables.py  # Fisher information of the 3-, 5- and 12-observable sets
├── validate.py              # offline scoring, practice seeds only
├── check_env.py             # checks the environment and the pinned commits
├── run_pipeline.sh          # full pipeline (7 steps)
├── submissions/titan-l1/    # final submission: PDF, video, submission file, results, figures
├── research/                # diagnostics outside production (may read truth on practice seeds)
├── tests/                   # unit, integration and compliance tests
├── artifacts/               # versioned results and diagnostics with provenance
├── reference/               # official Fisher analyses for L1–L3
├── scripts/                 # setup, demo and HTML report
├── challenge/README.md      # official challenge statement
└── docs/                    # report, audit, strategy, log and README figures
```

Raw images (≈300 MB) are not versioned; regenerate them with `run_pipeline.sh` or `acquire.py`.

## 9. Documentation

| Document | Content |
|---|---|
| [`submissions/titan-l1/README.md`](submissions/titan-l1/README.md) | Final submission |
| [`docs/INFORME_ANALISIS_Y_HALLAZGOS.md`](docs/INFORME_ANALISIS_Y_HALLAZGOS.md) | Consolidated report: diagnostics, findings, decisions and three-seed validation (Spanish) |
| [`docs/AUDITORIA_REGLAS.md`](docs/AUDITORIA_REGLAS.md) | Rule compliance, issues found and guarantees (Spanish) |
| [`docs/ANALISIS_ESTRATEGIA_GANADORA.md`](docs/ANALISIS_ESTRATEGIA_GANADORA.md) | Strategy with priorities, gates and abandonment criteria (Spanish) |
| [`docs/INFORME.md`](docs/INFORME.md) | Historical log (Spanish) |
| [`docs/SOLUTION_GUIDE.md`](docs/SOLUTION_GUIDE.md) | Manual of the original EDMORE implementation |
| [`docs/DEMO.md`](docs/DEMO.md) | Internal demo script (16 Dec; some figures predate the submission; Spanish) |

<details>
<summary>History of results on seed 3 (context, not current)</summary>

| Result | Accuracy | Interval | Total | Note |
|---|---:|---:|---:|---|
| Submitted pipeline (4 members + shrinkage) | 0.5367 | 0.6393 | **0.5777** | current |
| Median of 4 hand-picked members | 0.5302 | 0.6278 | 0.5692 | protocol validation |
| Archived artifact | 0.5203 | 0.565 | 0.538 | not reproducible with a single run |
| Direct fit with 3σ clipping | 0.4991 | 0.5799 | 0.5314 | best single estimator; improves 1 of 3 seeds |
| Model fit with the `ensemble_12` document | 0.4098 | 0.5633 | 0.4712 | best member |
| `core` model fit without `BLOCKED_FLAGS` | 0.3288 | — | — | after fixing the filter |
| Model fit with `BLOCKED_FLAGS` (v4) | 0.1151 | 0.1781 | 0.1403 | bug, removed on 15 Dec |
| Nominal | 0.3662 | 0.4697 | 0.4076 | reference (σ floor 0.4) |

</details>

## 10. References

1. C. Koch, M. Kumar, M. Zhao, *MLM3 Challenges: Titan column L1–L3*, ML in Microscopy Hackathon 3 (2026). <https://github.com/christophys/MLM3_Challenges>
2. M. Zhao et al., *EDMORE / emtwin* (2026). <https://github.com/ben-mengz/EDMORE>
3. W. Glaser, Strenge Berechnung magnetischer Linsen der Feldform H = H₀/(1+(z/a)²), *Z. Phys.* **117**, 285–315 (1941). [doi:10.1007/BF01676330](https://doi.org/10.1007/BF01676330) — the bell-shaped lens field used for every lens.
4. P. W. Hawkes, E. Kasper, *Principles of Electron Optics, Vol. 1: Basic Geometrical Optics*, 2nd ed., Academic Press (2018) — lens power, Larmor rotation, conjugate planes.
5. L. Reimer, H. Kohl, *Transmission Electron Microscopy: Physics of Image Formation*, 5th ed., Springer (2008) — TEM imaging and projector systems.
6. C. R. Rao, *Bull. Calcutta Math. Soc.* **37**, 81–91 (1945); H. L. Van Trees, *Detection, Estimation, and Modulation Theory, Part I*, Wiley (1968) — Cramér–Rao bound and its prior-regularised (Bayesian) form, used for the identifiability map.
7. J. Nocedal, S. J. Wright, *Numerical Optimization*, 2nd ed., Springer (2006) — Gauss–Newton fitting.
8. P. J. Huber, Robust estimation of a location parameter, *Ann. Math. Stat.* **35**, 73–101 (1964). [doi:10.1214/aoms/1177703732](https://doi.org/10.1214/aoms/1177703732) — median aggregation and residual clipping.
9. W. James, C. Stein, Estimation with quadratic loss, *Proc. 4th Berkeley Symp.* **1**, 361–379 (1961); B. Efron, C. Morris, *J. Am. Stat. Assoc.* **68**, 117–130 (1973). [doi:10.1080/01621459.1973.10481350](https://doi.org/10.1080/01621459.1973.10481350) — shrinkage towards the prior.
10. R. N. Gutenkunst et al., Universally sloppy parameter sensitivities in systems biology models, *PLoS Comput. Biol.* **3**, e189 (2007). [doi:10.1371/journal.pcbi.0030189](https://doi.org/10.1371/journal.pcbi.0030189) — sharp local curvature next to long, poorly constrained valleys.
11. A. Raue et al., Structural and practical identifiability analysis of partially observed dynamical models by exploiting the profile likelihood, *Bioinformatics* **25**, 1923–1929 (2009). [doi:10.1093/bioinformatics/btp358](https://doi.org/10.1093/bioinformatics/btp358) — local Fisher information vs. practical identifiability.
12. C. E. Shannon, Communication in the presence of noise, *Proc. IRE* **37**, 10–21 (1949). [doi:10.1109/JRPROC.1949.232969](https://doi.org/10.1109/JRPROC.1949.232969) — sampling and the Nyquist limit of the grating image.
13. T. Gneiting, A. E. Raftery, Strictly proper scoring rules, prediction, and estimation, *J. Am. Stat. Assoc.* **102**, 359–378 (2007). [doi:10.1198/016214506000001437](https://doi.org/10.1198/016214506000001437) — the interval score of the challenge metric.
14. M. Stone, Cross-validatory choice and assessment of statistical predictions, *J. R. Stat. Soc. B* **36**, 111–133 (1974). [doi:10.1111/j.2517-6161.1974.tb00994.x](https://doi.org/10.1111/j.2517-6161.1974.tb00994.x) — leave-one-seed-out validation of every frozen choice.

## 11. Dependencies, licence and attribution

The code is released under the [Apache License 2.0](LICENSE). External dependencies:

- [`christophys/MLM3_Challenges`](https://github.com/christophys/MLM3_Challenges): harness, oracle and scorer.
- [`ben-mengz/EDMORE`](https://github.com/ben-mengz/EDMORE): `emtwin` and the TEM twin, Apache-2.0.

`scripts/setup.sh` pins `MLM3_Challenges` at `7043f1dde98d5efa0c4d75bc4a541c51acc56750` and EDMORE at `82263a15a1d7be477c970e7fa24680b154ec2aea`. The local EDMORE checkout used in the experiments was at `6559860a193bcef9bdbfcf98dce2b82838ca4afa`. `check_env.py` reports and verifies both states.
