# Noise-aware confidence: first results (2026-12-15)

Settings frozen on validation before the test run: see FROZEN.md.
Detector is the unchanged starter; scores come from the official `atoms_challenge.cli evaluate`.

## Ladder test, full (404 scenes x 12 noise levels = 4848 images) -- headline numbers

Run: `trust_layer/run_ladder500.sh`, table: `trust_layer/compare.py`. Tuning scenes (validation) are excluded.

| Method | Pooled F1 | Spearman(conf, F1) | AURC | Fail rate top 25/50/75% | Reliable yield @75% |
|---|---|---|---|---|---|
| Starter raw | 0.829 | 0.26 | 0.249 | 0.191 / 0.208 / 0.234 | 0.575 |
| Trust raw (same detections) | 0.829 | 0.89 | 0.051 | 0.005 / 0.007 / 0.070 | 0.698 |
| Trust raw + z filter | 0.896 | 0.86 | 0.031 | 0.005 / 0.006 / 0.032 | 0.726 |
| Starter Gaussian | 0.956 | 0.04 | 0.075 | 0.068 / 0.044 / 0.032 | 0.726 |
| Trust Gaussian | 0.956 | 0.47 | 0.008 | 0.007 / 0.010 / 0.012 | 0.741 |

- Per-detection AUROC (real vs false atom): raw 0.647 -> 0.940, Gaussian 0.467 -> 0.856.
- Noise model a vs true 1/dose: median ratio 0.97-1.01 at every noise level 01-11.
- Raw images passing F1 >= 0.8, starter -> z filter: noise-07 82% -> 94%, noise-08 54% -> 83%, noise-09 25% -> 60%, noise-10 14% -> 31%; unchanged at low noise.

## Ladder test, 30-scene subset (21 scenes x 12 noise levels = 252 images) -- first check

| Method | Pooled F1 | Spearman(conf, F1) | AURC | Fail rate top 25/50/75% | Reliable yield @75% |
|---|---|---|---|---|---|
| Starter raw | 0.843 | 0.16 | 0.247 | 0.19 / 0.21 / 0.27 | 0.548 |
| Trust raw (same detections) | 0.843 | 0.91 | 0.044 | 0 / 0 / 0.058 | 0.706 |
| Trust raw + z filter | 0.907 | 0.89 | 0.023 | 0 / 0 / 0.005 | 0.746 |
| Starter Gaussian | 0.969 | -0.03 | 0.024 | 0.016 / 0.008 / 0.005 | 0.746 |
| Trust Gaussian | 0.969 | 0.45 | 0.000 | 0 / 0 / 0 | 0.750 |

Per-detection AUROC (real vs false atom): raw 0.577 -> 0.946, Gaussian 0.440 -> 0.930.
Noise model recovers 1/dose within about +/-5% (validation, levels 01-11).

## Experimental (10 real images, no image fails F1 >= 0.8)

- Ranking cannot be tested: no failures. Estimated precision saturates at 1.0 (every detection has z > 5).
- Per-detection AUROC only 0.60-0.63: the false positives here are not noise.
- 96% of experimental false positives lie within 4 px of the image edge, about one lattice spacing (median 11 px) from the nearest labelled atom: edge-cut columns the reference labels omit. Experimental F1 is capped by an annotation convention, not by detector noise.

## Limitations / next

- Done: full 404-scene test run confirms the subset (see headline table).
- Confidence saturates at 1.0 on clean images (73% of Gaussian, 42% of raw validation images). Tie-breakers (10th/25th percentile or median z) were tested on the full validation split and made ranking WORSE (Gaussian AURC 0.0028 -> 0.010-0.013; raw 0.0485 -> 0.055-0.057). Rejected; estimated precision kept as is.
- Edge exclusion on experimental (done): ignoring a 2 px border, raw precision 0.924 -> 0.996 (56 -> 3 false positives), F1 0.944 -> 0.980; Gaussian precision 0.927 -> 1.000, F1 0.927 -> 0.962. Gaussian keeps 51 missed columns vs 25 for raw (smoothing loses real columns).
- Wei benchmark (104 experimental images): not used. Its Materials Data Facility page only serves files through a JavaScript app, so there was no scriptable download.

## Precision check: Cramer-Rao lower bound (CRLB)

Code: `trust_layer/crlb.py`, run: `trust_layer/run_crlb.py`. Per column: 2D Gaussian PSF (width fitted per image) on background, shot-noise variance a*mu + b from the fitted noise model; full 5-parameter Fisher information (x0, y0, amplitude, background, width). Label-free: columns are the starter's Gaussian detections with z > 5. Bound reported as the expected mean error truncated at the 2 px matching tolerance, so it compares like-for-like with the challenge's mean error.

Synthetic ladder, 30-scene test subset (252 images): achieved / bound, median per noise level

| Noise | Bound (px) | Gaussian error (px) | Gaussian / bound | Raw error (px) | Raw / bound |
|---|---|---|---|---|---|
| 01 | 0.079 | 0.215 | 2.8 | 0.394 | 5.4 |
| 03 | 0.143 | 0.305 | 2.1 | 0.611 | 4.4 |
| 05 | 0.210 | 0.413 | 2.0 | 0.753 | 3.6 |
| 07 | 0.289 | 0.514 | 1.8 | 0.899 | 3.0 |
| 09 | 0.382 | 0.678 | 1.8 | 1.028 | 2.6 |
| 11 | 0.475 | 0.901 | 1.7 | 1.110 | 2.3 |

- Confirmed at scale: every 4th test scene of the full ladder (101 scenes, 1209 images, `out/crlb-ladder500-test-every4`). Achieved error is never below the bound (0/1209 for raw, 0/1209 for Gaussian); Gaussian / bound 1.8-2.9, raw / bound 2.4-5.4 at noise 01-11.
- Validity: achieved error is above the bound in 252/252 images for both methods (physics never beaten). The bound at detected and at reference positions agrees within ~10% (up to 25% at noise-11).
- Meaning: the Gaussian centroid sits about 2x above the physical limit; raw is 2.3-5.4x. A fitting estimator (e.g. Gaussian MLE) has up to 2x precision headroom. At zero noise both methods keep a ~0.17 px floor from the centroid method itself.
- Gaussian smoothing does not create precision beyond physics on synthetic data: its gain over raw is real and stays above the bound.

Experimental images (10):
- Noise is spatially correlated: whiteness ratio 1.7-7.9 (white synthetic noise: ~1.0-1.25). The white-noise bound is therefore invalid there (it gives 0.006-0.06 px, far below any plausible limit).
- Two single-image correlated-noise estimators were tried (column-fit residuals; atom-free background) and both FAILED validation on synthetic data (bound beaten in 8-30% of images). Rejected; not used for claims.
- Consequence: from single frames we cannot certify whether the Gaussian finder's 0.26 px agreement with the experimental labels is within physical limits. That needs an independent noise measurement (repeat frames of the same area, or a vacuum / dark reference).

## Accept/reject rule with a certified failure rate (`accept_rule.py`)

Calibrated on the full validation split (96 scenes, 1152 images) and applied unchanged to the 404-scene test split (4848 images). Fixed-sequence scan over coverage 20%, 25%, ... 100%; one-sided Clopper-Pearson bound at 90% confidence; n counts scenes, not images (the 12 noise variants of a scene are dependent). Fail = image F1 < 0.8.

| Images | Target | Certified bound (val) | Test accepted | Test failure rate among accepted |
|---|---|---|---|---|
| Raw | 5% | 4.0% | 65.4% | 1.6% |
| Raw | 10% | 6.8% | 70.5% | 4.0% |
| Raw + z filter | 5% | 4.0% | 70.5% | 1.9% |
| Raw + z filter | 10% | 8.2% | 79.8% | 5.6% |
| Gaussian | 5% | 4.0% | 95.4% | 1.6% |
| Gaussian | 10% | 5.5% | 100% | 2.6% |

- Every target holds on test.
- The starter's confidence cannot certify any target, even at 20% coverage: its most confident images already fail too often.
- Limit: with 96 calibration scenes the smallest certifiable rate is about 2.4% (0 failures in 96 at 90% confidence). Tighter guarantees need more calibration scenes.

## Enhancement audit (`denoise_audit.py`)

Same fixed finder (starter local max + centroid, no extra smoothing) on each enhanced image. NLM, TV and BM3D run on Anscombe-stabilised data using the per-image noise model; their parameters were fixed a priori (NLM h=0.8, TV weight 0.6, BM3D sigma 1 in stabilised units), not tuned on test. 30-scene test subset (252 images) and the 10 experimental images; official evaluator.

Synthetic (252 images)

| Enhancer | F1 | Precision | Recall | Mean error (px) | False atoms | False atoms unsupported by raw data (z <= 5) |
|---|---|---|---|---|---|---|
| Raw | 0.843 | 0.766 | 0.936 | 0.728 | 4704 | 78% |
| Gaussian | 0.971 | 0.987 | 0.956 | 0.458 | 211 | 68% |
| NLM | 0.910 | 0.960 | 0.864 | 0.595 | 590 | 76% |
| TV | 0.955 | 0.976 | 0.935 | 0.649 | 387 | 38% |
| BM3D | 0.975 | 0.997 | 0.955 | 0.375 | 42 | 74% |

Mean error vs the CRLB at selected noise levels:

| Noise | CRLB | Gaussian | BM3D | NLM | TV |
|---|---|---|---|---|---|
| 03 | 0.143 | 0.315 | 0.305 | 0.529 | 0.575 |
| 07 | 0.289 | 0.547 | 0.429 | 0.726 | 0.778 |
| 11 | 0.475 | 0.885 | 0.693 | 0.964 | 0.946 |

- No enhancer beats the physical bound; BM3D comes closest (about 1.5x), Gaussian about 1.9x.
- NLM erases real columns at high noise (recall 0.864; F1 0.57 at noise-11).
- TV keeps detections but displaces them (error 0.65 px). Its false atoms are mostly *supported* by raw intensity (only 38% unsupported): they are displaced real peaks, not invented ones. A support test alone cannot catch this failure mode; the position-error check can.
- Filtering enhanced detections by raw z > 5 lowers F1 (Gaussian 0.971 -> 0.951): 4-6% of true columns have raw z <= 5 at high noise. For enhanced images, use z for confidence, not for deletion.

Experimental (10 images)

| Enhancer | F1 | Mean error vs labels (px) |
|---|---|---|
| Raw | 0.944 | 0.410 |
| Gaussian | 0.939 | 0.263 |
| NLM | 0.942 | 0.406 |
| TV | 0.940 | 0.406 |
| BM3D | 0.942 | 0.378 |

- F1 is the same for all enhancers (it is limited by the unlabelled edge columns).
- Ranking reversal: on synthetic data BM3D localises best; on real images the Gaussian agrees best with the reference labels. One hypothesis consistent with this: the experimental labels may themselves carry a smoothing bias. It cannot be tested without independent ground truth, so we report it, not claim it.

## Joint Gaussian fit and calibrated error bars (`mle.py`, `run_mle.py`, `errorbars.py`)

Joint fit of all columns on the RAW image: block coordinate descent with neighbour subtraction, shot-noise-weighted Gauss-Newton on (x0, y0, A, B), PSF width fitted per image. Error bar: sigma_total^2 = sigma_CRLB^2 + sigma_sys^2. sigma_sys = 0.23 px comes from the noiseless validation images. The radius is then scaled by the split-conformal quantile of err / sigma_total on validation (q95 = 2.86 for the Gaussian finder, 3.18 for raw z > 5). Calibrated on 96 validation scenes; test = full 404 scenes.

Official evaluator, full test (4848 images):

| Method | F1 | Mean error (px) | Fail @25% | Reliable yield @75% |
|---|---|---|---|---|
| Starter Gaussian | 0.956 | 0.461 | 0.068 | 0.726 |
| Gaussian finder + joint fit (+ trust conf) | 0.955 | **0.346** | 0.009 | 0.740 |
| Starter raw | 0.829 | 0.738 | 0.191 | 0.575 |
| Raw z > 5 + joint fit (+ trust conf) | **0.923** | **0.349** | 0.008 | 0.742 |

Mean error by noise level (Gaussian finder): noise-03 0.310 -> 0.268, noise-07 0.532 -> 0.383, noise-11 0.846 -> 0.607 px. Against the CRLB (0.295 px at noise-07), the fit sits at about 1.3x the physical limit; the centroid sits at about 1.8x.

Error-bar coverage on test: the 95% circles cover 94.2% overall and 93.1-95.2% at every noise level. The 68% circles are NOT calibrated (87% at noise-00 down to 46% at noise-11): the error distribution is heavy-tailed (most columns fit to ~0.06 px; a minority have large errors). Only the 95% level is claimed.

Experimental (10 images, labels as reference):

| Method | F1 | Mean error vs labels (px) | 95% circle coverage |
|---|---|---|---|
| Starter raw | 0.944 | 0.410 | - |
| Starter Gaussian | 0.927 | 0.261 | - |
| Gaussian finder + joint fit | 0.927 | **0.198** | 95.7% |
| Raw z > 5 + joint fit | **0.946** | 0.208 | 96.5% |

The fit on raw data beats smoothing on real images too. Error bars calibrated only on synthetic data transfer (95-97% coverage against the labels).

## Digital-twin study: certifying error bars under correlated noise (`twin_study.py`)

Ground truth: noise-free HAADF-STEM image of an SrTiO3 grain boundary (224 x 224 px, 0.223 A/px, 337 columns: bright Sr and dim Ti-O) from the TEM-view digital twin (challenge 1.10 kit, pinned commit). TEM-view's headless acquisition returns noise-free data (see `docs/temview_noise_finding.md`), so **the noise is ours**:
- Poisson counts at c counts/px per frame (mean).
- "Correlated" condition: counts blurred along the fast-scan axis (Gaussian, sigma 0.8 px), a detector-bandwidth model. It gives a nearest-neighbour noise correlation of 0.67 along x.

Truth positions come from the same joint fit on the noise-free image, so estimator bias cancels. The same fitted positions (on the mean of N frames) get two error bars:
- **naive:** a single-image white-noise estimate;
- **repeat:** noise variance and spatial correlation measured from frame-to-frame residuals, then the sandwich covariance of the weighted fit.

Coverage = fraction of true columns inside their 95% error ellipse (Mahalanobis). 10 noise realisations per cell, 337 columns each.

| Noise | Counts/px/frame | Frames | Naive coverage | Repeat coverage | RMS error (px) | Repeat sigma (px) | CRLB sigma (px) |
|---|---|---|---|---|---|---|---|
| White | 2 | 4 | 94.6% | 94.6% | 0.149 | 0.101 | 0.101 |
| White | 10 | 16 | 93.4% | 94.0% | 0.034 | 0.021 | 0.021 |
| White | 50 | 16 | 93.1% | 93.7% | 0.018 | 0.009 | 0.009 |
| Correlated | 2 | 4 | **20.6%** | **94.9%** | 0.145 | 0.097 | 0.097 |
| Correlated | 10 | 16 | **20.8%** | **93.1%** | 0.034 | 0.020 | 0.020 |
| Correlated | 50 | 16 | **20.4%** | **92.9%** | 0.018 | 0.009 | 0.009 |

(Full grid in `out/twin/certification.csv`: all 12 cells, naive 20-22% under correlated noise, repeat 93-95.5% everywhere.)

- Under correlated noise the single-image noise estimate is about 6x too low: its 95% ellipses contain the truth only about 20% of the time. That is the same trap the real ParticleLocSeg images set (whiteness ratio 1.7-7.9).
- Measuring the noise from repeat frames restores honest error bars (93-95%) with no labels.
- The joint fit is efficient on this twin: the actual error spread equals the Cramer-Rao bound (sigma_repeat = sigma_CRLB). On the synthetic ladder it sat at 1.3x, which we attribute to PSF-shape mismatch there.
- At the highest total dose (800 counts/px) coverage dips to 93%: with sigma at 0.009 px, a small systematic floor (fit-weight and pixelisation effects) becomes visible.
- Caveat: the correlated-noise model is a simple fast-scan blur, not a measured detector response; real scan noise (line jitter, drift) would need its own model. The repeat-frame estimate does not assume a model, which is why it transfers.

## Trust-driven acquisition agent (`twin_agent.py`)

Task: "locate 90% of columns within r* = 0.04 A (each at 95% confidence) and confirm every column at 5 sigma, with as little dose as possible." Frames carry 1 count/px. The agent checks in at 3, 4, 6, 8, 11, 16, 22, 32, 45 and 64 frames. Verification uses the truth positions, which no policy sees: success if >= 95% of columns are found and >= 90% lie within r*. 8 runs per policy and condition.

| Noise | Policy | Frames | Claims target met | Truly within r* | Runs passing |
|---|---|---|---|---|---|
| Correlated | Single-image ("naive") agent | 3 | yes | 49% | **0/8** |
| Correlated | Trust agent (repeat-frame error bars) | 32 | yes | 99% | **8/8** |
| Correlated | Fixed 16 frames | 16 | - | 94% | 7/8 |
| Correlated | Fixed 64 frames | 64 | - | 100% | 8/8 (2x the trust agent's dose) |
| White | Naive agent | 32 | yes | 99% | 8/8 |
| White | Trust agent | 32 | yes | 99% | 8/8 |

- Under correlated noise the naive agent stops roughly 10x too early and reports success it does not have. The trust agent always meets the target, at half the dose of the fixed plan that is safe.
- White-noise control: the two agents agree, so the difference comes from noise correlation, not from the agent logic.
- With a check-in at every frame (animation, `make_agent_anim.py`) the trust agent stops at 27 frames, with 98% of columns within target.
- The agent is a decision rule (accept / acquire more / flag) driven by the trust layer's error bars. It runs on the TEM-view twin image with our noise model; on a live microscope the same loop would call `acquire()`.
