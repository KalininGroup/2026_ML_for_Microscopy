# Stage 9: neural emission models and hybrid neural/CT-HMM decoding

Code:
- `phagekin/neural.py`: features, BiLSTM / TCN / per-row MLP models, hybrid decoding;
- `scripts/run_stage9.py`: main pipeline and ablations;
- `scripts/run_stage9_tune.py`: nested tuning of logistic regression and BiLSTM;
- `scripts/run_stage9_figure.py`.

Results: `results/stage9/` (`lomo_results.csv`, `lomo_summary.csv`, `tune_logreg.csv`, `tune_bilstm.csv`, `accuracy_summary.csv`). Figure: `figures/stage9/s9_neural_vs_physical.png` (F10).

Runtime: CPU torch in `E:\…\.venv`. All statements are model-recovery results on a synthetic or semi-synthetic dataset.

## Question

Can a learned emission model, alone or combined with the physical CT-HMM, infer bond numbers better than the physical model?

## Design

**Features.** All label-free, computed within tracks:
- step log-displacements (in and out) and frame gaps;
- multiscale centred displacements over lags 2–32;
- rolling local-MSD level, slope and intercept;
- context: relative movie time, log dt, σ²/(A·dt), track position and length.

Lengths are scaled by the label-free mobility scale A, from the first-step ladder without calibration.

**Models.**
- BiLSTM, 2 × 64, bidirectional (main).
- Dilated non-causal TCN.
- Per-row MLP on short-range features only (a true "local emission").
- Multinomial logistic regression with neighbour-stacked features.

**Training.**
- *Simulation only:* 14 simulated movies with randomised kon, koff, D, δ, σ and heterogeneity.
- *Sim + fine-tune:* pre-trained on simulations, then fine-tuned on the two training movies.
- *Real only:* trained from scratch on the two training movies.

All evaluation is leave-one-movie-out on the 3 labelled movies.

**Hybrid decoding.** The scaled likelihood p_nn(k|x)/π(k), raised to a tempering power λ, enters the CT-HMM forward–backward as a node potential:
- *neural + CT transitions:* the physical displacement emission is switched off;
- *neural × physical (product of experts):* the physical emission is kept;
- in both cases integrated exactly over the per-track mobility mixture.

**Nested selection.** With only three labelled movies, every hyper-parameter (λ, regularisation C, hidden size, learning rate, epochs) is chosen inside the two training movies: train or fine-tune on one, score on the other, both ways. The held-out movie is used once, for the reported number.

Two design errors were found and corrected during development:
1. **Double counting.** A BiLSTM output is already a posterior given the whole track. Feeding it untempered as a per-frame likelihood multiplies correlated evidence hundreds of times: the first product-of-experts attempt scored 0.43, below physical alone.
2. **Leaky λ selection.** Choosing λ on the movies the network was fine-tuned on overfits. The nested selection fixes this.

## Results (held-out exact accuracy, mean over the 3 movies; see F10)

| model | accuracy | NLL | ECE |
|---|---|---|---|
| **physical CT-HMM, heterogeneous (reference)** | **0.556** | **0.99** | **0.017** |
| BiLSTM, simulations only | 0.490 | 1.12 | 0.030 |
| BiLSTM, sim + fine-tune | 0.490 | 1.13 | 0.035 |
| BiLSTM, real movies only | 0.484 | 1.15 | 0.038 |
| BiLSTM, nested hyper-parameter tuning (3 × 2 × 2 grid) | 0.487 | 1.14 | 0.031 |
| TCN, sim + fine-tune | 0.496 | 1.12 | 0.032 |
| logistic regression (nested C) | 0.405 | 1.37 | – |
| per-row MLP (local emission) | 0.299 | 1.62 | 0.053 |
| BiLSTM + CT transitions (nested λ) | 0.464 | 1.57 | 0.26 |
| BiLSTM × physical (nested λ) | 0.556 | 0.99 | 0.017 |
| logistic regression × physical (nested λ) | 0.556 | – | – |

**Ablations** (BiLSTM, simulation-trained):

| variant | accuracy |
|---|---|
| all features | 0.490 |
| no multiscale | 0.502 |
| no local MSD | 0.490 |
| no context | 0.485 |
| step features only | 0.484 |
| absolute units (no A scaling) | **0.508** |
| TCN architecture | 0.497 |

## Interpretation

1. **The physical model is at the information limit.** On simulations the heterogeneous CT-HMM matches the Bayes-oracle accuracy (0.543 vs 0.544, Stage 3). No emission model can be more accurate on data from the same process. On the real labelled movies the best neural model (0.508) stays about 5 points below it, and is less well calibrated.
2. **Neural evidence adds nothing to the physical model.** Nested selection chose λ = 0 (no neural weight) for both the BiLSTM and the logistic regression on all three held-out movies. Anything the networks extract from the displacements is already in the physical likelihood.
3. **The simulator is realistic enough to train on.** Simulation-only training equals sim + fine-tune (0.490 vs 0.490) and beats real-only (0.484). Fine-tuning on real labels gains nothing, an independent confirmation of the generative model (alongside the Stage 8 posterior predictive checks).
4. **The network learns from raw steps.** Removing engineered feature groups barely matters (0.484–0.508). The BiLSTM rediscovers the multiscale and local-MSD information from step sequences. Normalising by the noisy label-free A slightly hurts (absolute units 0.508).
5. **Context is what the networks need.** Per-row models (MLP 0.30, logistic regression 0.41) are far below sequence models (about 0.49). Bond number is identifiable only by pooling many displacements, which the HMM does explicitly and the BiLSTM learns.
6. **Hyper-parameter tuning does not help.** The nested 12-configuration grid picked different settings per movie (H = 32, lr 2e-4, 2 epochs twice; H = 128, lr 1e-3, 5 epochs once). Held-out accuracy was 0.487, against 0.490 for the default. With two training movies, the inner validation signal is too noisy to tune on.

## Verdict

**Stage 9 complete; result negative in a useful way.** The neural extension was implemented, trained, ablated and combined with CT-HMM decoding under leak-free nested evaluation. It does not improve bond-state inference; the physical CT-HMM remains the submitted model.

The neural results support the physical model: networks trained only on its simulations transfer to the real movies without loss.

## Failure modes and caveats

1. Three labelled movies (about 1.1 M positions, but only 3 independent movies). Movie-to-movie spread (about ±0.03) is comparable to the differences between neural variants, so their ranking is not significant.
2. Networks were trained for N = 6 only. N = 18 movies would need a separate model.
3. CPU-only training limited model size and epochs (BiLSTM 2 × 64, ≤ 6 pre-training epochs). Larger models might close part of the gap to the physical model, but cannot exceed the information limit set by the physical likelihood.
