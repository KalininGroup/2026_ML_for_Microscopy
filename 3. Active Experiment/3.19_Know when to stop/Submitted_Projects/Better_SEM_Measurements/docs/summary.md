# Better SEM Measurements, Unreliable Stopping Decisions

**Microscopy Hackathon 3 · Challenge 3.19 "Know when to stop: reliable SEM measurement"** · Single-participant team (online)
Code: {{CODE_URL}} · Video: {{VIDEO_URL}}

## Abstract

We estimate the eutectic carbide area fraction in high-chromium cast iron (HCCI) SEM images and decide, region by region, whether to accept, reacquire or abstain. A WEKA-style pixel random forest (RF) was evaluated three times, each time holding out one of the three specimens and training on the other two. Fusing high-dwell BSE and SE images cut the all-region mean absolute error (MAE) of the area fraction from 15.36 pp (RF on low-dwell BSE) to 5.76 percentage points (pp); the threshold from the organizers' starter code scores 20.06 pp and the training mean 14.26 pp. A sequential policy allowed to reacquire up to 75% of the regions (budget 0.75) matched the 5.76 pp at about 67% of the imaging cost of fusing every region, partly by coincidence (Section 3). However, four of the five regions it accepted exceeded the 5 pp tolerance. Measurement improved substantially, but our uncertainty signal did not support reliable stopping.

## 1. Problem

The measured quantity is the eutectic carbide area fraction of each region, judged against a tolerance of 5 pp. The starter selects 48 images of 12 regions from three specimens (AsCast, Q980_0h_WC, Q980_9h_AC) in HCCI SEM v1 [1, 2]: low-dwell backscattered-electron (BSE) images at 0.3/0.5 µs, and high-dwell BSE and secondary-electron (SE) images at 10 µs. Reference masks come from WEKA segmentation with expert correction. The starter's Replay serves stored images in place of a live microscope; its cost proxy is dwell (µs) × pixel count, summed over acquisitions. The starter's own baselines set the bar: every supplied image-based method loses to simply predicting the training-mean area fraction, so a useful method must first beat a constant.

## 2. Approach

**Segmentation.** Three outer leave-one-specimen-out folds train exclusively on the other two specimens. Within each fold, one forest serves all image types. WEKA-style features [3] use per-image 1st–99th-percentile normalization; Gaussian, Laplacian, gradient magnitude and the two structure-tensor eigenvalues at 1, 2, 4 and 8 px; adjacent-scale Gaussian differences; and detector/dwell indicators. The forest has 32 trees, depth 14, minimum leaf size 16 px, and is trained on 4,096 uniformly sampled pixels per image (seed 267) [4].

**Trust signal and policy.** For low BSE, uncertainty is the standard deviation of tree-level area fractions. After acquiring high BSE and SE, averaged pixel probabilities are binarized, and uncertainty is the maximum of the two tree-level standard deviations and the between-detector area-fraction difference. Inner leave-one-specimen-out validation on the eight training-side regions selects the uncertainty threshold that maximizes acceptance with zero accepted errors above 5 pp; if no threshold qualifies, nothing is accepted at that stage. Regions are processed in ID order. Each starts with low BSE; if it is not accepted and budget remains, high BSE and SE are acquired, then the region is accepted or held. Held regions still count in the all-region MAE. Decisions use only current and past observations. Budgets allow reacquiring 0, 0.25, 0.50, 0.75 or 1.00 of the regions.

![Figure 1](../figures/fig4_example_roi.png)

**Figure 1.** One Q980_0h_WC region: low-BSE input and masks, with carbide area fractions: starter threshold 58.12 pp, RF fusion 22.62 pp, reference 21.83 pp.

## 3. Results

We first reproduced all ten result checks published with the starter. With MAE computed over all regions of each specimen and averaged over the three specimens, RF on low BSE alone reached 15.36 pp, still worse than the training mean (14.26 pp); the starter low-BSE threshold reached 20.06 pp. RF on high BSE reached 8.54 pp and BSE+SE fusion 5.76 pp, with intersection-over-union of 0.598, 0.667 and 0.679 for low BSE, high BSE and fusion. Fusion improved 9 of 12 regions and worsened 3; on Q980_9h_AC it raised the error from 6.30 pp (low BSE) to 6.94 pp, above high BSE alone (5.79 pp).

At budget 0.75, the sequential policy reached the same 5.76 pp at the reported precision for 172.81 versus 256.69 million µs·px, about one third less proxy cost (Figure 2). The tie is partly coincidental. At 0.75, one AsCast region was left unfused and its low-BSE estimate happened to be closer (AsCast 4.33 vs 6.20 pp with fusion), offsetting two wrong low-BSE acceptances on Q980_0h_WC (6.46 vs 4.15 pp). At 1.00 the AsCast gain disappears and MAE rises to 6.53 pp. Against cost-matched random RF (same high-pair spend, random upgrade targets, seeds 0–19), the policy beat all 20 runs at budgets 0.25 and 0.75, but six runs beat its 7.96 pp at 0.50.

![Figure 2](../figures/fig2_cost_vs_error.png)

**Figure 2.** All-region MAE versus cumulative Replay cost. Blue line: RF sequential policy (labels are budgets); bars: cost-matched random RF (median, min–max); dashed: the starter's quality gate, which upgrades regions to high BSE in priority order.

**Stopping failed.** At budget 0.75 the policy accepted 5 of 12 regions, and 4 were false acceptances: 80% of accepted regions and 33.3% of all regions; the cost-matched random runs had a median of 25.0% of all regions. Accepted-only MAE was 9.34 pp. In the AsCast and Q980_9h_AC folds, inner validation found no low-BSE threshold at all; in the Q980_0h_WC fold, both low-BSE acceptances were wrong. Zero false acceptances on the training side did not transfer to a new specimen, and raising the budget added acceptances that were mostly wrong (Figure 3).

![Figure 3](../figures/fig3_acceptance.png)

**Figure 3.** Accepted regions (solid) and accepted regions with error above 5 pp (hatched) for the sequential policy, summed over the three held-out specimens, at each budget.

## 4. Robustness and blind checks

All settings were committed at 2026-12-15 18:34:35 UTC (commit 90be7e2), before any outer held-out result was viewed; every run checks the working configuration byte-for-byte against that commit, and the file is unchanged in the released revision. Replacing the held-out reference masks with random masks left predictions, decisions, acquisition order and cost CSVs byte-identical in all three folds, and the predicted binary masks matched at every pixel, so held-out labels cannot leak into decisions along the tested paths. Six added tests and the 22 starter tests pass; the full evaluation takes 8 min 37 s on four CPU cores.

## 5. Limitations and next steps

Only three specimens and 12 regions were evaluated, and images of the same region share one reference mask, so the 48 images are not 48 independent cases. Cost is a proxy, and fusion mixes a longer dwell with an extra detector, so the two effects are not separated. Trees and detectors may share errors, in which case their agreement does not certify accuracy on an unseen specimen; this is a hypothesis, not a demonstrated mechanism. Until the signal is calibrated, an accepted region should be treated as a candidate for review, not a final measurement. Next steps are calibration across more specimens and direct prediction of measurement error, tested on additional held-out specimens.

**Disclosure.** No participant work from before the official start was used; external resources were the challenge starter (MIT), the public dataset (CC BY 4.0) and open-source Python libraries, including scikit-learn for the forest. AI assistance was used for coding and writing; challenge selection, configuration freezing and result checking were done by the participant.

## References

1. B.-I. Bachmann, M. Stiefel, M. Müller, F. T. Mücklich. *HCCI SEM v1*. Zenodo, doi:10.5281/zenodo.21931379, 2026. CC BY 4.0.
2. MicHack3 challenge contributors. *michack3-reliable-sem* (commit 9521d94). github.com/DL4EM/michack3-reliable-sem. MIT.
3. I. Arganda-Carreras et al. Trainable Weka Segmentation. *Bioinformatics* 33(15), 2017.
4. F. Pedregosa et al. Scikit-learn: Machine learning in Python. *JMLR* 12, 2011.
