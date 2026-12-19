# Can we trust the atoms? Cross-view agreement as a failure indicator for atom-column detection

*Hossein Moheb — ML for Microscopy Hackathon 3, challenge 1.18*

## Question

When an atom-column finder fails, its own confidence should say so. We test a model-free indicator.
The same fixed classical detector (the official starter baseline) is run on two views of each image:

* the raw image;
* a Gaussian-smoothed copy (σ = 1 px).

We then ask two questions:

* **Reliability (primary):** does agreement between the two detection sets rank images by
  trustworthiness, in particular putting failed images (F1 < 0.8) last?
* **Fusion (secondary):** does combining the views improve detection or localization?

## Design

* **Data.**
  * Official starter synthetic noise ladder: 30 base scenes × 12 noise levels, split by base scene
    into validation (9 scenes, 108 images) and test (21 scenes, 252 images).
  * 10 experimental images with approximate references.
  * Supplementary: 470 further base scenes from the same generator (5640 images), never extracted,
    viewed or evaluated before the replication.
* **Methods (pre-specified).**
  * Raw and Gaussian views. Cross-view matching uses the official matcher (2 px).
  * Fusion candidates: union, plus filtered union with threshold t ∈ {0.5, 0.7, 0.85}: matched
    columns are always kept at the Gaussian coordinate; unmatched columns from **either** view are
    kept only if that view's per-column confidence is ≥ t.
* **Image scores.**
  * Agreement = 2M/(N_raw + N_gauss), where M is the number of matched columns.
  * Combined = Agreement × exp(−median displacement / 0.5 px). This was the **pre-registered
    primary hypothesis**: fixed in the frozen configuration, but chosen after exploratory analyses
    on the experimental images (see Limitations).
  * Comparators: the official image confidence of each view, and random ranking (1000
    permutations).
* **Selection and freezing.**
  * The fusion policy was selected on validation only (maximum F1, then lowest error, then the
    simplest). The configuration was then frozen and hashed before the frozen synthetic-test and
    experimental evaluations. The experimental data had been explored beforehand (see
    Limitations), so experimental results are not confirmatory.
  * All rankings are applied to the same final predictions.
  * Evaluation uses the unmodified official evaluator and selective curves.
  * Spearman and pooled-metric confidence intervals use a base-scene bootstrap (2000 resamples).
* **Replication protocol.** It was written and hashed before replication data existed. No
  parameter was tuned afterwards.

## Results

**Detection.** Validation selected **Gaussian-only**, the only candidate within 0.002 of the best
F1.

* Synthetic test:
  * Gaussian-only: F1 **0.969** [0.956, 0.980], mean error 0.454 px, **1** failure in 252 images.
  * Union: F1 0.863, 53 failures.
  * Raw: F1 0.843.
* Replication (5640 images): Gaussian-only F1 **0.956** [0.951, 0.960], error 0.461 px, 145
  failures (2.6%) in 72 of 470 scenes. Union reached 0.849.
* Fusion therefore did **not** help on synthetic data, because the Raw view's extra columns are
  mostly spurious.
* Experimental (10 images): Union had the higher F1 (0.946 vs 0.927 for Gaussian-only) at a
  slightly higher error (0.274 vs 0.261 px).

**Reliability (Gaussian-only predictions).**

* Synthetic test, ρ(score, F1) with 95% CI:

  | Score | ρ(F1) | 95% CI |
  |---|---:|---|
  | Agreement | +0.61 | [0.53, 0.69] |
  | Combined | +0.39 | [0.30, 0.49] |
  | Official (Gaussian view) | −0.03 | [−0.25, +0.25] |

  Correlations with error are −0.91 (Agreement), −0.89 (Combined) and −0.24 (official).
* Replication:
  * Spearman ρ with F1 / with error: Agreement +0.59 / −0.89, Combined +0.35 / −0.90, official
    Gaussian +0.02 / −0.33.
  * Failure rate among the 25% most-trusted images:

    | Ranking | Failure rate |
    |---|---:|
    | Agreement | 0.14% |
    | Combined | 1.49% |
    | Random | 2.56% |
    | Official Gaussian | 6.88% |

    The official confidence does **worse than random**.
  * Combined has the lowest mean matched error among the retained 25% (0.225 vs 0.247 px for
    Agreement).
  * The original "0 failures at 25% coverage" for both Agreement and Combined rested on a single
    test failure. The replication shows non-zero, but low, failure rates.
* **Within each nominal noise level** (replication, 470 images per level):
  * Agreement keeps a positive F1 correlation at all 12 levels (+0.26 … +0.85).
  * The official confidence is negative at all levels.
  * Combined is near zero above the lowest noise level.
* **Saturation (mechanism identified post hoc on the test failure; the saturation counts in the
  replication were pre-specified in the protocol).**
  * The official noise estimate (MAD of a high-pass residual) collapses to exactly 0 on heavily
    clipped images, where 95–99.6% of pixels sit at the minimum. The official confidence then
    becomes 1.
  * All such images were failures: 1 of 252 in the test set and 18 in the replication.
  * The official confidence ranks the test failure as the most trustworthy image (1/252).
    Agreement ranks it 243 and Combined 201.
* **Experimental.** There are no official failures, so failure ranking cannot be assessed. For
  error correlation:
  * the official confidences are best (ρ = −0.85 and −0.87);
  * Combined reaches −0.75;
  * Agreement is in the wrong direction (+0.18), with n = 10.

**Post-hoc, descriptive.**

* *Column level.* "Detected in one view only" flags Raw false positives well: AUROC 0.93 on the
  test set and 0.92 in the replication, and 82–85% of Raw-only detections are false. It barely
  flags errors in the final Gaussian output (AUROC 0.56–0.58 synthetic, ≈0.5 experimental). The
  signal is image-level, not per-column for the output.
* *Border.* All 51 experimental Gaussian false positives lie within 2 px of the image border; only
  1 of 651 true positives does. With a symmetric 4 px border margin, Gaussian-only has 0 false
  positives (F1 0.962), and Raw (0.980) and Union (0.982) exceed it because smoothing misses
  interior columns.

## Interpretation

1. Cross-view agreement is the most consistent image-level failure ranking on synthetic data, in
   both the original test set and a 22× larger held-out replication.
2. The pre-registered Combined score is supported for localization-error ranking. It is not
   supported as the best overall failure indicator.
3. Disagreement means different things in different domains:
   * synthetic: spurious Raw detections;
   * experimental: genuine columns suppressed by smoothing.

   Agreement is also partly an indirect measure of image difficulty via the Raw view.
4. The official image confidence should not be used to rank synthetic failures. Its saturation
   failure mode is concrete and reproducible.

## Limitations

* **Prior exposure before the formal freeze (disclosed).** Exploratory analyses (the earlier
  "Pampam" notes, 15 Dec 2026) had already been run on the same 10 experimental images:
  * the official Raw and Gaussian baselines;
  * an exploratory Raw+Gaussian union (F1 0.9457);
  * the image-level Agreement and Combined (τ = 0.5 px) scores, with their Spearman correlations
    against F1 and localization error;
  * an exploratory detector-threshold tuning (σ = 0.7, threshold 0.15, min_distance 5; F1 0.9569),
    which was not adopted.

  These explorations informed the study design, including the choice of Combined with a fixed
  τ = 0.5 px as the primary hypothesis and the filtered-union candidate grid. The aggregate Raw and
  Gaussian synthetic-test metrics published in the starter documentation (`docs/baseline-results.md`)
  had also been seen.

  The subsequent frozen pipeline then worked as follows:
  * the configuration was selected on synthetic validation only and frozen;
  * every synthetic-test and experimental result was then computed reproducibly by the frozen pipeline;
  * no per-image synthetic-test output, fusion candidate or reliability score on the synthetic test
    set was computed before the freeze.

  The experimental results are therefore **not an independent confirmatory test**. The experimental
  reliability correlations reported here are identical to the exploratory values. The experimental
  set must not be regarded as unseen.
  Selection itself used synthetic validation only, and it chose the method that is worse on the
  experimental baselines.
* Only 10 experimental images, with approximate references and no failures. Experimental
  reliability is therefore barely assessable, and the experimental results (Union > Gaussian,
  official confidence best for error, agreement uninformative) differ from the synthetic ones.
* The replication uses the same procedural generator. It tests sampling variability, not
  experimental domain shift or real-world generalization.
* The within-noise results show information beyond the *nominal* noise index, not independence
  from the actual noise characteristics.
* Agreement cannot see common-mode failures, where both views are wrong. Six replication scenes
  fail even at `noise-00`, and Agreement places 2 of those 6 images among its 25% most-trusted
  (ranks 248 and 1366 of 5640).
* The border false positives suggest a boundary or annotation-convention effect, not a confirmed
  annotation error.
* All post-hoc analyses are descriptive. `raw_count` was a post-hoc comparator; its direction was
  fixed before the replication.
* The scope is one classical detector at one smoothing scale, with no learned models.

## Reproducibility

* All outputs come from hashed, frozen code and configuration (`config/frozen_config.json`
  `efba10ea…`).
* `scripts/reproduce_all.py` recomputes every prediction and evaluation metric from the prepared
  data (all except the descriptive post-hoc analyses) and matches the cached results exactly,
  including the replication. Prediction and per-image CSVs are
  byte-identical.
* `notebooks/submission.ipynb` reproduces all tables and figures from the cached results.
