# Can we trust the atoms? A raw-data trust layer for enhanced STEM images

**Team MicroSapiens:** Jorge Reig Calatayud, Miguel Baeza Sánchez, Luis Álvarez Mira, José Francisco Cánovas Cerezo, Carmen Vidal Amorós, Jesús Ortiz Perona

*Microscopy Hackathon 3 · Challenge 1.18 · two-page summary · code, notebook and all tables:
https://github.com/Jesus-OP/can-we-trust-the-atoms. All numbers come from the challenge's official
scorer (a predicted column matches a reference within 2 px; an image "fails" if its F1 < 0.8).
F1 = harmonic mean of precision and recall of detected columns; errors are in pixels.*

## Question and approach

Denoising makes atomic-resolution scanning transmission electron microscopy (STEM) images look
cleaner, but it can shift, merge, **invent or erase** atomic columns. We ask whether every column
reported after enhancement is still supported by the **raw counts**, and turn the answer into
calibrated per-column probabilities, position uncertainties, an image-level confidence, and
explicit *invented* / *erased* flags.

**1. A physics-based column finder (F\*).** It estimates the local shot noise, smooths with a
filter matched to the column shape, accepts a peak only if it stands a fixed number of noise
standard deviations above its surroundings, and suppresses duplicates at a distance scaled to the
lattice spacing measured in each image. It needs no labels.

**2. Going back to the raw data.** With candidate positions fixed, the raw image is modelled as
background plus one Gaussian per column, `I(x) = B(x) + Σ A_k·G(x − p_k)`, fitted jointly with
the measured noise model (Poisson shot noise + read noise). For each column this gives
(i) a likelihood-ratio score *z* — does the raw image need this column, given its neighbours? —
(ii) the Cramér–Rao bound (CRLB), the best position precision the data allow, and (iii) the local
fit residual. A column invented between two real ones has no evidence of its own; a column a
denoiser erased keeps its evidence.

**3. Calibration, on synthetic validation data only.** A gradient-boosted classifier maps these
features to `P(true column)`, recalibrated so that "0.8" means right 80 % of the time. The image
confidence is the F1 expected from those probabilities; the position uncertainty is the CRLB
rescaled to match observed errors. An *enhancer-agnostic* version that sees only raw-data features
is applied unchanged to neural networks it never saw.

**4. Learned detector.** An ensemble of three U-Nets predicting column heatmaps, trained only on
the challenge's 10 000-image training archive. Our submission (**trust-fused**) pools U-Net, F\*
and raw-data candidates and keeps those with `P > 0.5`.

**Rigour.** Every choice was made on the synthetic validation split (96 scenes; noise variants of
a scene never separated). The method was then frozen — SHA-256 hashes of the tuned parameters and all model files, checked by
the prediction script — before the synthetic test and experimental images were scored once.
Confidence intervals resample whole scenes. Anything decided later is labelled *post hoc*.

## Results

| Data | Method | F1 | Error (px) | Failed images |
|---|---|---|---|---|
| Synthetic test, 4848 images | Starter (Gaussian) | 0.956 | 0.461 | 126 |
| | F\* | 0.980 | 0.383 | 46 |
| | **Trust-fused** | **0.996** | **0.275** | **23** |
| Experimental, 10 images | Starter, raw / Gaussian | 0.944 / 0.927 | 0.410 / 0.261 | 0 / 0 |
| | **Trust-fused** | **0.963** | **0.192** | 0 |
| Low-dose experimental, 60 images *(stress test)* | Starter (Gaussian) / F\* | 0.586 / 0.598 | 0.738 / 0.652 | 37 / **47** |
| | **Trust-fused** | **0.784** | **0.474** | **24** |
| Wei benchmark, 94 images *(other materials)* | Starter (Gaussian) / F\* | 0.583 / **0.783** | 0.762 / 0.610 | 53 / 31 |
| | Trust-fused | 0.767 | 0.656 | 31 |

* **Detection and position improve together.** On experimental images F1 rises above the best
  starter variant (0.944 → 0.963) while the error falls below the best one (0.26 → 0.19 px).
* **Attribution.** Most of the detection gain comes from the learned U-Net (alone: 0.9955 /
  0.276 px on synthetic test); the trust filter adds almost nothing to F1. Its contribution is the
  probabilities, uncertainties, flags and image ranking. An ablation (same U-Net detections, confidence = mean heatmap peak height) shows that most of the image-ranking gain is also the detector's: the trust-layer confidence ranks failures better on synthetic data (AURC 0.00029 vs 0.00043; AURC = area under the risk–coverage curve, lower means failures are ranked better) but not on real data (experimental 0.034 vs 0.033, low dose 0.089 vs 0.087; not run on Wei).
* **F\* alone breaks at low dose**: it fails 47 of 60 thinned images, more than the starter (37).
* **Denoisers through the same finder** do not beat F\* on raw data (synthetic F1: non-local means 0.978, BM3D block-matching filter
  0.981, U-Net denoiser 0.983, total-variation 0.964). A denoiser with a misspecified noise level erases columns
  (F1 0.751). On the 10 experimental images the well-configured denoisers barely change anything,
  so our real-data erasure example uses that misspecified denoiser on purpose.
* **Erased columns.** With the misspecified denoiser, the flags recover 96 % of the columns it
  erased on the experimental images (91 % of flags correct) and 89 % on synthetic data.
* **Uncertainty.** The predicted 95 % circles contain 95 % of errors (synthetic) and 94 %
  (experimental); 77 % fall inside the 68 % circles on experimental images.

**Invented-column detection, by dataset** (AUROC: 1 = perfect, 0.5 = chance):

| | Synthetic test | Experimental | Low dose | Wei |
|---|---|---|---|---|
| Trust-fused | 0.977 | 0.721 | 0.733 | 0.729 |
| All methods (range) | 0.977–0.997 | 0.623–0.772 | 0.670–0.974 | 0.729–0.759 |

**Reliability versus coverage** — share of failed images (F1 < 0.8) among those accepted when
keeping only the most confident 25–100 %:

| | 25 % | 50 % | 75 % | 100 % |
|---|---|---|---|---|
| Synthetic test, starter (Gaussian) | 6.9 % | 4.4 % | 3.2 % | 2.6 % |
| Synthetic test, trust-fused | 0 % | 0 % | 0 % | 0.5 % |
| Wei, starter (Gaussian) | 50 % | 36 % | 42 % | 56 % |
| Wei, trust-fused | 12.5 % | 21 % | 21 % | 33 % |
| Low dose, starter (Gaussian) | 33 % | 40 % | 49 % | 62 % |
| Low dose, trust-fused | 0 % | 0 % | 20 % | 40 % |

None of the 10 original experimental images fails, so selection cannot be tested on them. At low
dose, the same U-Net detections with a simple peak-height confidence give the same failure rates.

![Erased columns flagged on a real image. Left: raw image with reference columns. Middle: after a deliberately misspecified non-local-means denoiser, the finder (green) loses the weak columns of the particle; the trust layer flags 14 raw-supported columns as erased (blue: 13 are reference columns; red: 1 is not). Right: total-variation denoising, 1 flag.](../figures/fig_erasure_experimental.png)

## Limitations — what the data do not establish

* **The flags degrade outside the calibration domain.** Invented-column AUROC drops from 0.98 on
  synthetic data to about 0.73 on Wei, and erased-flag precision falls from 91 % to 39 % at low
  dose (12 % for our own output). Off the synthetic domain a flag is a hint, not a verdict. On the
  10 experimental images the "false" columns are mostly real edge columns the references leave
  unannotated: all 52 false positives lie within 4 px of the border (post hoc, ignoring a 3 px
  border: trust-fused 0.998, starter raw 0.980).
* **Wei.** Our scale normalisation measured the unit-cell period, which for dumbbell or sublattice
  crystals is 2–3× the column spacing, so columns merged. *Post hoc*, a column-spacing estimator
  designed on our own simulated lattices (not on Wei) and run once raises trust-fused to 0.802
  (failures 31 → 26; GaN dumbbells 0.22 → 0.76) but hurts some simple lattices (Al₂O₃ 0.88 → 0.35).
* Synthetic scenes are procedural Gaussian lattices, not dose-calibrated simulations; the
  experimental references are approximate. No physical units are claimed.
* **Use of AI.** Code, experiments and documents were developed with an AI coding assistant
  (Claude Code, Anthropic) under the team's direction; design decisions, rigour rules and
  results were reviewed by the team.

**Take-home:** don't trust the prettier image — trust the evidence in the raw counts.
