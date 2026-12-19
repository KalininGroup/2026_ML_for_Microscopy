# Reading graphene cascades: parameter identification and experimental transfer

Twisting two graphene sheets near the magic angle creates narrow electronic bands in which interactions reshape the spectrum. Scanning tunnelling conductance maps record this spectrum against bias and gate-controlled filling. Their cascades - peaks approaching the Fermi energy, remaining pinned and then resetting - offer clues to twist angle θ, environmental dielectric constant ε and interlayer tunnelling ratio w₀/w₁. Extracting those parameters requires accounting for measurement distortions and the approximations of the theoretical model [1,2].

We first compare experimental cascade features with the topological heavy-fermion model, which couples localized and itinerant electrons. Its spectra are calculated using dynamical mean-field theory, a local many-body approximation, with an iterated perturbation theory (IPT) solver. We then learn parameter recovery from distorted synthetic spectra and project predictions onto the supplied physical grid. This recovers all 60 development triples, establishing known-grid performance under the simulated observation model. Finally, we apply the predictor to experimental maps without using measured angles during inference. The resulting angle comparisons and repeated-panel differences highlight limits on drawing physical conclusions from spectral agreement.

## Task 1. Comparing cascade features

We estimate a strongest-peak energy at each filling from the maximum of the smoothed spectrum. A peak within 4 meV of zero defines a pinned column; neighboring energy jumps above 8 meV mark reset candidates. These descriptors connect the observed peak motion to the cascade picture, while their interpretation depends on support, calibration and peak identity.

For seven STM panels, we compare experiment and theory on common support while holding each selected physical candidate fixed. Fitting six measurement nuisance parameters - gate offset, scale and nonlinearity, bias offset, tip slope and broadening - increases correlation in all seven comparisons. For broad Wong Fig. 1c [4], Pearson correlation rises from 0.093 to 0.218. Thus observation distortions materially affect descriptive agreement even at the same physical point; fitted correlation alone does not determine the parameters.

The organizer's quantum Monte Carlo (QMC) reference supplies a complementary many-body calculation [1]. The reference is a local total spectrum for an unstrained symmetric phase at 11.6 K, whereas our IPT comparison uses localized plus 0.15 times itinerant spectral weight. The organizer identifies narrower pinned windows and earlier resets in IPT. Spectral projection and physical conditions therefore qualify this qualitative solver comparison when interpreting screening from cascade features.

## Task 2. Identifying the generating physical point

Our ResNet18 parameter regressor is a convolutional neural network that learns spatial patterns directly from spectral maps [3]. Intensities are scaled using the 1st and 99th percentiles; observed gate columns are placed on a 188 × 101 grid, zero-filling missing columns. The grayscale map is repeated across three channels and channel-normalized for ImageNet-initialized weights. Training uses 8,600 distorted realizations and validation 1,720: 100 and 20 realizations of each of the same 86 physical points. We optimize standardized-parameter mean squared error with AdamW, learning rate 10⁻⁴ and validation-based checkpoint selection over 30 epochs. After undoing target scaling, we select the nearest official triple by Euclidean distance in training-standardized coordinates. Grid projection is part of inference.

The organizer's nominal-calibration correlation matcher normalizes gate columns, smooths energy and selects the theoretical candidate with highest Pearson correlation under the nominal gate-to-filling conversion. Our forward-template matcher fits gate offset, scale and nonlinearity, bias offset, tip slope and broadening while optimizing correlation. These compare direct spectral registration with a learned representation.

All three methods are evaluated on the official development set: 60 spectra, 20 per difficulty (Fig. 1). Exact recovery is 43/60 for nominal calibration, 49/60 for forward-template fitting and 60/60 for projected ResNet18. Weighted near-hit scores are 0.8333, 0.9500 and 1.0000. A near hit requires |Δθ| ≤ 0.02°, |Δε| ≤ 1 and matching w₀/w₁; easy, medium and hard rates receive weights 1:2:3 [1]. Before projection, ResNet18 mean absolute errors are 0.00110° for θ, 0.0296 for ε and 0.00173 for w₀/w₁. Small continuous errors and exact projected recovery establish generating-point identification in these evaluated distorted spectra, within the supplied physical library and observation model.

**Figure 1. Development-set parameter recovery.** Bars show weighted near-hit scores; in-bar labels give exact triples among the same 60 spectra. ResNet18 includes nearest-grid projection. Training and validation use realizations of the same physical grid.

## Task 3. Transferring spectral inference to experiment

We transfer the regressor to seven STM panels from Wong, Oh and Choi [4-6]. Published gate calibrations convert gate voltage to filling; interpolation places each experimental map on the training grid, and unobserved support is zero-filled. Predictions are fixed before comparison with the authors' measured angles. The projected angle mean absolute error is 0.04286° over seven dependent panels (Fig. 2).

Same-device comparisons give a direct view of consistency. Wong Device A yields projected angles 1.02° and 1.04° for broad and detail panels, versus measured 1.06°. Wong Device B yields 1.04° at both 0 and 9 T, versus 1.05°. Oh's panels yield 1.04° and 1.02° versus 1.13°, beyond the 1.00-1.10° training grid. Observed support spans 2.1-76.2%; the narrow Oh panel covers only 2.1%. These comparisons involve changed support and, for Wong Device B, changed magnetic field. Across papers, local stacking site, temperature and strain also differ: Wong's AA spectra are near 6 K, while Oh's are near 0.2-0.25 K. Panel agreement is consequently a condition-dependent diagnostic.

The broad Wong map gives (θ, ε, w₀/w₁) = (1.02°, 6, 0.8) with projected ResNet18 and (1.06°, 10, 0.7) with forward-template fitting. For broad Oh, the candidates are (1.04°, 8, 0.8) and (1.04°, 8, 0.7). Template correlations are 0.377 and 0.289, with broadening and tip slope near fitting bounds. These method-conditioned candidates show that spectral registration and learned synthetic inference can select different physical interpretations. Angle comparison tests one parameter; screening and tunnelling remain conditional on the observation model and solver. The spectral maps support a useful inverse representation on the synthetic grid, while experimental inference exposes the interplay of physical assumptions and measurement conditions.

**Figure 2. Blind angle predictions and experimental support.** Projected ResNet18 angles are compared with published values after inference. Panel labels identify documented within-paper devices; percentages quantify observed training-grid support. The seven panels include repeated measurements, so their errors are dependent.

## References

[1] A. Ustyuzhanin et al., *Cascade Hunters*, MIC Hackathon 3 challenge (2026). [Organizer documentation](https://github.com/omniscale-ai/cascade-hunters).

[2] G. Rai, L. Crippa et al., “Dynamical Correlations and Order in Magic-Angle Twisted Bilayer Graphene,” *Phys. Rev. X* **14**, 031045 (2024). [DOI](https://doi.org/10.1103/PhysRevX.14.031045).

[3] K. He et al., “Deep Residual Learning for Image Recognition,” *CVPR*, 770-778 (2016). [Paper](https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html).

[4] D. Wong et al., “Cascade of electronic transitions in magic-angle twisted bilayer graphene,” *Nature* **582**, 198-202 (2020). [DOI](https://doi.org/10.1038/s41586-020-2339-0).

[5] M. Oh et al., “Evidence for unconventional superconductivity in twisted bilayer graphene,” *Nature* **600**, 240-245 (2021). [DOI](https://doi.org/10.1038/s41586-021-04121-x).

[6] Y. Choi et al., “Interaction-driven band flattening and correlated phases in twisted bilayer graphene,” *Nature Physics* **17**, 1375-1381 (2021). [DOI](https://doi.org/10.1038/s41567-021-01359-0).
