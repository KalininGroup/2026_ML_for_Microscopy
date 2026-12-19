![Counting molecular handshakes with a camera](figures/banner.png)

# Counting phage bonds and measuring binding kinetics from single-particle tracks

ML for Microscopy Hackathon 2026 · Challenge 2.11 · [`paper/summary_2.11.pdf`](paper/summary_2.11.pdf)

Each bond to a lipopolysaccharide (LPS) anchor slows a phage as it diffuses on a lipid bilayer.
We use this change in mobility to infer the bond count at each position and fit single-bond rates
from the tracks alone. A physics-constrained hidden Markov model (HMM) links the two estimates.

**On 3 labelled movies (1.1 M positions), the HMM recovered the exact bond count at 56.4 % of positions
and came within ±1 bond at 97.1 %.**

| Other benchmark results | Result |
|---|---|
| Fitted / true values for $k_\mathrm{on}$, $\gamma$, $D_\mathrm{anchor}$ (3 movies) | 0.81–0.93 · 0.90–1.03 · 0.89–0.98 |
| Correct binding-site count $N$ on data movies with known $N$ | 23 / 23 |

The simulated benchmark covers P22 and 9NA under 15 conditions, with 75 data movies and 75 test movies.

## Method

The code in [`src/`](src/) estimates the bond count $n(t)$, binding rate $k_\mathrm{on}$,
loss rate $\gamma = k_\mathrm{off} + k_\mathrm{dig}$, anchor mobility $D_\mathrm{anchor}$
and number of binding sites $N$ (6 or 18).

### 1 · Relate diffusion to bond count

Each anchor contributes the same membrane drag. The phage body adds a fixed drag.
The diffusion coefficient for $n$ bonds is

$$
D_n = \frac{D_\mathrm{anchor}}{n+\beta} = \frac{D_1}{1+\alpha(n-1)},
\qquad \alpha = \frac{1}{1+\beta},
\qquad D_1 = \alpha D_\mathrm{anchor}.
$$

Steps with known bond counts give $\alpha = 0.79$–$0.84$ ($\beta = 0.19$–$0.27$).
Pure $1/n$ scaling would give $\alpha = 1$. The phage body contributes about a fifth to a quarter
of the drag of one anchor.

### 2 · Fit a quantized-diffusion HMM

[`bondhmm.py`](src/bondhmm.py) assigns each bond count a diffusion coefficient.

| Component | Model |
|---|---|
| Hidden state | Bond count $n = 1, \dots, N$ |
| Step along each axis | $\Delta x \sim \mathcal{N}(0, 2D_n \Delta t + 2\sigma^2)$. If the state changes within a frame, the model averages the two variances. |
| Bond gain | $n \to n+1$ at rate $k_\mathrm{on} c(t)(N-n)$, where $c(t)$ is the remaining relative LPS concentration |
| Bond loss | $n \to n-1$ at rate $\gamma n$, where $\gamma = k_\mathrm{off} + k_\mathrm{dig}$ |
| Track end | Detachment ($1 \to 0$) ends the track. The model also accounts for missed frames and tracking loss. |
| Particle variation | Each particle has a lognormal scale factor for $D$. We integrate over it with 3-point Gauss–Hermite quadrature. |

[`fit_all.py`](src/fit_all.py) maximizes the likelihood for each movie with L-BFGS-B.
A Numba implementation of the forward algorithm evaluates the likelihood.
Each fit uses up to 100 k steps per movie (50 k for $N = 18$) and takes 4–8 min.

### 3 · Choose the site count and decode each track

[`solve_all.py`](src/solve_all.py) selects the model and writes the submission.

- **Binding sites.** We compare the full-data likelihoods of the $N = 6$ and $N = 18$ fits
  and check that $\alpha_{18} \ge 0.55$.
- **Bonds per frame.** [`decode_mixture.py`](src/decode_mixture.py) combines 7 values of the
  per-track $D$ scale with 2 rate multipliers. We report the median of the resulting mixture posterior.
- **Loss rates.** Motion identifies only the sum $\gamma = k_\mathrm{off} + k_\mathrm{dig}$.
  We set $k_\mathrm{dig} = 0$.

The script runs the provided `score.py` against the public answers.
[`results/decoder_variants.csv`](results/decoder_variants.csv) compares decoders on the 3 labelled movies.

### 4 · Cross-check rates with bond-fluctuation spectroscopy

We estimate rates from the autocorrelation of squared steps without detecting individual events.
The autocorrelation decays as

$$
A e^{-\lambda\tau} + B, \qquad \lambda = k_\mathrm{on} c + k_\mathrm{off} + k_\mathrm{dig}.
$$

We calibrate the raw $\lambda$ on 40 simulations
([`results/fcs_calibration.json`](results/fcs_calibration.json)).
The HMM occupancy then lets us split the calibrated rate into $k_\mathrm{on} c$ and $\gamma$.

The first test was [`fcs_lead_test.py`](src/fcs_lead_test.py). The analysis uses
[`fcs.py`](src/fcs.py), [`fcs_all.py`](src/fcs_all.py) and [`fcs_calibrate.py`](src/fcs_calibrate.py).

## Setup

```bash
conda env create -f environment.yml && conda activate bondkin      # or micromamba

# data: Zenodo record 24957323 (md5 16cca1c05ed7f1a813003d18117a3ddb, check it: one of our downloads was corrupt)
wget https://zenodo.org/records/24957323/files/Phage_tracking_kinetics_hackaton.zip
unzip Phage_tracking_kinetics_hackaton.zip -d data_raw
export BONDKIN_DATA=$PWD/data_raw/Phage_tracking_kinetics_hackaton/public   # folder with score.py, data/, test/
```

All scripts read from `$BONDKIN_DATA` (default `./data/public`) and write to `./results`.

## Run

To reproduce the submission and scores, run the `solve_all.py` command below.
It reuses the cached fits in `results/fits/`. The full workflow includes fitting, validation and figures.

```bash
python -I src/fit_all.py --testN 6,18          # HMM fits (hours; cached fits are in results/fits)
python -I src/fcs_all.py; python -I src/fcs_calibrate.py
python -I src/eval_examples.py; python -I src/validate_synthetic.py --n 10; python -I src/score_synthetic.py
python -I src/solve_all.py                     # variants, N choice, decoding, submission, score.py
python -I src/summarize.py; python -I src/resolvability.py
python -I figures/make_figure.py               # paper figure
python -I figures/render_compare.py; python -I figures/make_final.py   # truth-vs-model movie, slides
python -I figures/make_banner.py               # README banner
```

The figure scripts also read `results/decoded_v2/8PXAOX_N6_hmm.parquet`.
The repository includes this file. `solve_all.py` writes the full set of decoded tracks.

## Results

### Bond counts and single events

We scored 3 labelled example movies. MAE is the mean absolute error in bonds.

| Quantity | Value | Source |
|---|---|---|
| Exact fraction / MAE (`score.py`, posterior median) | 0.564 / 0.465 | `results/scores_bonds.csv` |
| Pooled exact fraction / fraction within ±1 / MAE | 0.564 / 0.971 / 0.465 | `results/decoder_variants.csv` (fineRates, median) |
| Single-event recall / precision (±2 frames, posterior mode) | 0.09–0.17 / 0.17–0.39 | `results/examples_bonds_scores.csv` |

### Binding kinetics

`score.py` reports the mean absolute log₁₀ error across 3 example movies. We set $k_\mathrm{dig} = 0$.

| Variant | $k_\mathrm{on}$ | $k_\mathrm{off}$ | $k_\mathrm{dig}$ | $D_\mathrm{anchor}$ | Source |
|---|---|---|---|---|---|
| HMM (submitted) | 0.059 | 0.280 | 1.32 | 0.032 | `results/scores_params.csv` |
| Spectroscopy | 0.085 | 0.354 | 1.32 | 0.032 | `results/scores_params.csv` |
| Hybrid | 0.050 | 0.312 | 1.32 | 0.032 | `results/scores_params.csv` |

| Quantity | Value | Source |
|---|---|---|
| HMM fitted / true for $k_\mathrm{on}$ · $\gamma$ · $D_\mathrm{anchor}$ | 0.81–0.93 · 0.90–1.03 · 0.89–0.98 | `results/examples_kinetics_recovery.csv` |
| Spectroscopy fitted / true for $\lambda$ · $k_\mathrm{on}$ · $\gamma$ | 0.83–1.24 · 0.79–1.22 · 0.91–1.26 | `results/fcs_examples_kinetics.csv` |
| HMM on 10 of our simulations, \|log₁₀ error\| for $k_\mathrm{on}$ · $\gamma$ · $D_\mathrm{anchor}$ | 0.044 · 0.027 · 0.017 | `results/scores_params_synthetic.csv` |
| Spectroscopy $\lambda$ on 40 simulations, leave-one-out median / max \|log₁₀ error\| | 0.055 / 0.30 | `results/fcs_calibration.json` |

### Model structure

| Quantity | Value | Source |
|---|---|---|
| $\alpha$ from steps with known bond counts | 0.79–0.84 | `results/examples_true_Dn.csv` |
| $\beta$, mean over all fitted movies | 0.29 | `results/movie_params.csv` |
| $N$ correct on data movies with known $N$ | 23 / 23 | `results/n_choice.csv` |
| Test movies assigned $N = 18$ | 10 / 75 | `results/n_choice.csv` |

### P22 versus 9NA

Each entry gives the rate ratio P22 / 9NA and its 95 % confidence interval.

| Matched conditions | $k_\mathrm{on}$ | $\gamma$ | Source |
|---|---|---|---|
| 6× particles (C02 vs C13) | 0.46 [0.39–0.54] | 0.64 [0.58–0.71] | `results/p22_vs_9na.csv` |
| 1/6× particles (C14 vs C07) | 0.39 [0.35–0.43] | 0.84 [0.77–0.91] | `results/p22_vs_9na.csv` |

See `results/condition_summary.csv` for estimates by condition and
`results/movie_params.csv` and `results/params_variants.csv` for estimates by movie.
`results/decoder_variants.csv` lists the sensitivity tests, starting with `fit, mode`.
Only the `fineRates, median` row corresponds to the submission.

## Submission files

| File | Contents |
|---|---|
| `results/submission/params_data.csv`, `params_test.csv` | $k_\mathrm{on}$, $k_\mathrm{off}$, $k_\mathrm{dig}$, $D_\mathrm{anchor}$ and $N$ per movie |
| `results/submission/bonds/<movie>.parquet` | Bond count per frame from the mixture posterior median (150 movies) |

## Limitations

- **Timing individual events.** A bond count persists for ~7 frames. Distinguishing $n$ from $n+1$
  requires 19–218 frames (`results/thresholds_table.csv`, `results/resolvability.csv`).
  Rate estimates remain accurate because they average over thousands of events.
- **Separating loss rates.** Motion cannot distinguish $k_\mathrm{off}$ from $k_\mathrm{dig}$.
  The submission sets $k_\mathrm{dig} = 0$ and $k_\mathrm{off} = \gamma$.
- **Matching conditions.** Rates differ by ~5× across the three “standard” 9NA conditions.
  We compare P22 and 9NA only at matched particle concentrations.
- **Simulated data only.** All labelled examples have $N = 6$ and a sampling interval of 1 s.

## License

MIT, see [`LICENSE`](LICENSE).
