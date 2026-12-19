# When does another SEM image improve carbide area measurement?

Single-participant team (online)

Code [CODE_URL] · Video [VIDEO_URL]

## Abstract

We evaluated whether a scanning electron microscopy (SEM) acquisition policy could estimate eutectic carbide area and decide when to accept an estimate, acquire more images or hold the result. A random forest (RF) shared across detector views estimated area from pixel masks. Fusing two high-dwell views reduced mean absolute area error to **5.76 percentage points (pp)**. The sequential policy reached that error at the reported precision for about **67%** of the always-fused replay cost, while its acceptance signal frequently admitted errors above tolerance. <!-- csv mae_all_pp/rf_high_pair cost_pct_of_fusion/rf_sequential/0.75 -->

## 1 Problem

The challenge starts with a low-dwell backscattered-electron (BSE) image of each region of interest (ROI). Extra views consume an acquisition budget, and the policy must decide whether the current estimate is acceptable. We used the starter's registered crops from the HCCI SEM dataset, which comprise **12** ROIs across three high-chromium cast iron specimens. Every view of a region shares its binary eutectic carbide reference. Holding out entire specimens keeps matched images of the same material region together in the test split. <!-- csv n_rois/training_mean -->

## 2 Approach

We fit one RF across low BSE, high BSE and high secondary-electron (SE) images. Features include percentile-normalized intensity, multiscale Gaussian and derivative filters, structure-tensor features and detector and dwell indicators. Uniformly sampled training pixels determine the forest, which then predicts on each whole crop. The fused estimate thresholds the average of the high BSE and high SE pixel probabilities. The fraction of pixels in the resulting mask is the area estimate.

In each outer training split, we calibrated accept cutoffs for the low and fused estimates by alternating which training specimen was held out for validation. The low-view signal was the standard deviation of the individual trees' area estimates. After upgrading, it was the maximum of the two high-view tree standard deviations and the difference between their area estimates. Each cutoff maximized inner-validation acceptance with zero errors above the **5 pp** tolerance. In Replay, the policy resolves each ROI in order. It accepts on low BSE if eligible, otherwise requests the high pair if a slot is available and uses its updated signal to accept or hold. <!-- csv tolerance_pp -->

The starter quality gate ranks all low BSE images before allocating high BSE. The RF random control instead matches the sequential policy's realized high-pair spend within each specimen and applies the same acceptance cutoffs. Replay charges the first low image and each distinct added view using metadata dwell multiplied by the registered crop pixel count. This cost accounts for the fact that a fused upgrade adds two images.

## 3 Results

We averaged errors within each specimen and gave each specimen equal weight. All-region MAE includes the latest estimate for held ROIs. The training-set mean reached **14.26 pp**, the starter's fitted low-BSE threshold **20.06 pp** and its fixed high-BSE policy **20.97 pp**. Fixed RF estimates reached **15.36 pp** on low BSE and **8.54 pp** on high BSE. <!-- csv mae_all_pp/training_mean mae_all_pp/starter_low mae_all_pp/starter_high mae_all_pp/rf_low mae_all_pp/rf_high_bse -->
The selected example in Figure 2 shows how an upgrade changed an area estimate and its pixel mask.

At cap **0.50**, sequential RF reached **7.96 pp** at a cumulative replay cost of **130.86 million µs·px**, equal to the cost of fixed RF high BSE and the starter gate at full cap. At cap **0.75**, sequential RF accepted **5** ROIs, of which **4** exceeded tolerance. Its accepted-only MAE was **9.34 pp**. At full cap, further upgrades raised sequential all-region MAE to **6.53 pp**. <!-- csv upgrade_fraction_cap/rf_sequential/0.5 mae_all_pp/rf_sequential/0.5 cost_million/rf_sequential/0.5 upgrade_fraction_cap/rf_sequential/0.75 n_accepted/rf_sequential/0.75 n_wrong/rf_sequential/0.75 mae_accepted_pp/rf_sequential/0.75 mae_all_pp/rf_sequential/1 -->

Pooling accepted ROIs at the selected cap gave an **80.0%** wrong-stop rate. The specimen-weighted rate was **83.3%**, averaging across specimens with accepted regions. Acceptance varied by specimen. AsCast accepted no ROIs at any cap. <!-- csv wrong_accepted_pooled_pct/rf_sequential/0.75 wrong_accepted_pct/rf_sequential/0.75 -->

## 4 Robustness and blind checks

The experiment froze its configuration before outer scoring. For each fold, only training references were available to fitting and calibration. The evaluator saved predictions, mask hashes, choices, acquisition requests and costs before opening the held-out references for scoring. In the second-stage real-data test, replacing those references with random masks in memory changed the scoring references while leaving blind decision CSVs byte-identical and prediction masks pixel-identical in all folds.

At cap **0.25** and cap **0.75**, sequential MAE was below the minimum of the cost-matched random runs. At cap **0.50**, **6** of the **20** matched seeds had lower all-region MAE, showing that the advantage varied with budget. <!-- csv upgrade_fraction_cap/rf_sequential/0.25 upgrade_fraction_cap/rf_sequential/0.75 upgrade_fraction_cap/rf_sequential/0.5 random_beats_sequential/rf_random_matched/0.5 n_runs/rf_random_matched/0.5 -->

## 5 Limitations and next steps

The evaluation covers registered crops from a single dataset, with shared references based on WEKA segmentation and expert corrections. The two training specimens offer few regions for calibrating acceptance. For two outer folds, inner validation yielded no low-view cutoff, making upgrade allocation depend on ROI order. Correlated errors across trees or detector views are a possible reason that agreement failed to flag large errors. Additional held-out specimens would help assess whether the acceptance cutoffs generalize. The cost proxy combines metadata dwell and crop pixel count. Separate acquisition comparisons would help disentangle the contributions of dwell and detector choice.

## References

- Björn-Ivo Bachmann, Marie Stiefel, Martin Müller and Frank Thomas Mücklich. *A Systematically Designed Open-Access SEM Dataset and Robustness Benchmark for Machine Learning-Based Microstructure Segmentation: A High-Chromium Cast Iron Case Study*. HCCI SEM v1, Zenodo, CC BY 4.0. [Dataset DOI](https://doi.org/10.5281/zenodo.21931379)
- MicHack3 challenge contributors. *Know when to stop: reliable SEM measurement challenge starter*. MIT. [Pinned starter and protocol](https://github.com/DL4EM/michack3-reliable-sem/tree/9521d94c5ecef9b7bf823643dae11a317b577593)

![All-ROI area error versus cumulative replay cost](../figures/fig2_cost_vs_error.png)

*Figure 1. Sequential RF and the starter quality gate follow their budget sweeps. The RF random allocation matches realized high-pair spend. Its bars show the minimum and maximum over the fixed seeds.*

![Low BSE crop, starter threshold mask, RF fusion mask and reference mask](../figures/fig4_example_roi.png)

*Figure 2. Registered crops from the Q980_0h_WC overview with Nital etching. The raw view shows the measured region, with reference area provided for context. White pixels in the masks indicate eutectic carbide.*
