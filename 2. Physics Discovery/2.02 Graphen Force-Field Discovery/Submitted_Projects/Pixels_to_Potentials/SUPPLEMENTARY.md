# Supplementary information

**Pixels to Potentials: a validated Si–C force law measured from noisy STEM movies of graphene**
Dithik Ilapperuma, Jonghun Lee, Alexander Bluff (Team HRD, supervised by Dr Alex Eggeman). ML for Microscopy Hackathon 3 (2026), Challenge 2.2.

This page supports the 2-page write-up. Reference numbers [n] are those of the write-up (listed at the end). Other supporting material: [`results_log.md`](results_log.md) (every step and its outcome), [`results/`](results/) (all numbers), [`literature/valency_query_log_background.md`](literature/valency_query_log_background.md) and [`literature.md`](literature.md) (Valency MCP Bond search log), [`src/`](src/) (code).

**Contents:** [S0 Values](#s0-summary-of-values) · [S1 Data and noise](#s1-data-calibration-and-noise-budget) · [S2 U-Net](#s2-our-atom-finder-u-net) · [S3 Pixel fit](#s3-pixel-level-image-fit) · [S4 Digital twin](#s4-digital-twin-and-bias-calibration) · [S5 Physics checks](#s5-physics-checks) · [S6 Negative results](#s6-negative-results-and-audits) · [S7 Valency MCP Bond](#s7-literature-with-valency-mcp-bond) · [S8 Reproducibility](#s8-reproducibility)

## S0. Summary of values

| Quantity | This work | Reference |
| --- | --- | --- |
| Projected Si–C (consensus of 4) | 1.587 ± 0.036 Å | MACE 1.591 Å |
| 3D Si–C r<sub>eq</sub> | 1.80 ± 0.03 Å | DFT 1.762 Å [6]; exp. 1.68 ± 0.07 Å [5] |
| Si–C stiffness k | 32 ± 5 eV/Å² (MACE) | bulk SiC: MACE +3% vs experiment |
| C–C stiffness (MACE) | 45.0 eV/Å² | 43.8 eV/Å² (DFT Morse [7]) |
| Si in-plane vibration | 52 meV (C-calibrated) | 55 meV, DFT + vibrational EELS [14] |
| Pixel fit on abTEM test images | 1.597 Å | truth 1.591 Å (+0.006) |
| Si–C by hole-edge neighbours (0/1/2) | 1.557 / 1.562 / 1.541 Å | no trend |
| Si–C by movie half | 1.560 / 1.552 Å | stable |
| Single-bond scatter real vs twin | 0.26 vs 0.13 Å | ~0.22 Å real variation beyond noise |

## S1. Data, calibration and noise budget

Data: 3DStack13-1 (50 frames, 512 × 512 px, HAADF-STEM) with per-frame labels (row, column, class) [1]. Calibration on the median C–C nearest-neighbour distance gives 0.1569 Å/px. 965 of 970 Si labels are brighter than the 99th percentile of C. Only 365 Si labels are 3-coordinated; most others sit at hole edges. Noise: vacuum counts follow Poisson statistics with gain 0.0184 per count; at lattice intensities the variance is ~1.3× higher (gain 0.025), which the twin uses. The Cramér–Rao bound for C positions is 0.086–0.108 Å per axis, implying a noise-only C–C spread ≥ 0.12 Å; the provided coordinates show 0.088 Å and the fluctuation variance after noise subtraction is negative, so bond stiffness cannot be measured from fluctuations in this movie.

![Figure S1](figures/fig3_noise_budget.png)
*Figure S1. Noise budget: measured versus noise-only spreads of positions and bond lengths.*

## S2. Our atom finder (U-Net)

A three-level U-Net (16/32/64 channels, two heat-map outputs for C and Si) trained for 12 epochs × 1,200 synthetic 128 × 128 frames (lattice at random angle, holes, contamination patches, 1% Si plus 6% at edges, 0.05 Å jitter, ±15% brightness, ±10% width, measured noise), ~6 min on 4 CPU cores. Synthetic test: recall 99.7%, precision 91% (false peaks mostly at image borders and contamination), Si/C class 98.6%/99.99%, position error 0.12 Å. Real movie: 97.4% of labelled atoms recovered. Si–C from our coordinates: 1.585 ± 0.010 Å; twin bias −0.013 ± 0.005 Å; corrected 1.598 ± 0.012 Å (236 Si). It adds ~310 atoms per frame, mostly along contamination edges; at the label-audit sites it fills 36% of C-like empty sites but only 2–4% of vacuum-like ones. A second version trained with amorphous contamination changed little. Code: [`src/atom_finder.py`](src/atom_finder.py).

![Figure S2](figures/fig19_atom_finder_before_after.png)
*Figure S2. Frame 33: provided labels (left, red: empty sites that look like C) and our U-Net v1 and v2 (green: atoms not in the labels; white crosses: labelled atoms not found).*

## S3. Pixel-level image fit

One image model renders all 275 lattice-Si patches (45 × 45 px) as Gaussian atoms with shared Si–C length L1, ring pushes for shells 2–5, shared widths and heights, background and per-patch offsets, and is fitted by Adam on the Poisson negative log-likelihood (~560 parameters, 160 s). Result L1 = 1.572 Å (Fisher error 0.007 Å, frame-bootstrap s.d. 0.026 Å). On abTEM multislice images of the MACE structure with known L1 = 1.591 Å it returns 1.597 Å. Outer pushes (0.11–0.25 Å) are not reproduced on test images and are not used. Code: [`src/image_fit.py`](src/image_fit.py).

![Figure S3](figures/fig14_image_fit.png)
*Figure S3. Average of 76 same-orientation Si patches, the fitted model, and L1 against optimisation step.*

![Figure S4](figures/fig15_loss_landscape.png)
*Figure S4. Loss landscape (misfit vs Si–C length and second-ring push) with the gradient-descent path; one clear valley.*

## S4. Digital twin and bias calibration

Each frame is rendered from the provided layout with the three C neighbours of each lattice Si moved to the law's projected length (1.553 Å for r<sub>eq</sub> = 1.77 Å, the value at the time; the bias test does not depend on it), measured shapes and noise; pixels more than 2.6 Å from any label are copied from the real frame. Biases: Gaussian fits −0.023 Å, pixel fit +0.012 Å, U-Net −0.013 Å. Corrected real values: 1.632 ± 0.024, 1.559 ± 0.026 and 1.598 ± 0.012 Å; the provided coordinates give 1.556 ± 0.007 Å. Consensus 1.587 ± 0.036 Å (standard deviation of the four), r<sub>eq</sub> = √(1.587² + 0.85²) = 1.80 ± 0.03 Å. A logistic-classifier "Turing test" (real vs twin patches) separated them at 66–83% for every bond length tried, driven by patch-level brightness and noise differences, and was not usable to judge the law.

![Figure S5](figures/fig16_twin_check.png)
*Figure S5. Same-pipeline check on the twin: each method's bias and per-bond scatter in real vs twin.*

## S5. Physics checks

**abTEM.** Multislice simulation (60 kV, 30 mrad, 80–200 mrad detector, 0.18 Å source size) predicts Si peak width 0.370 Å vs 0.374 Å measured, and shows Gaussian fits read the Si–C bond only ~0.01 Å short. **MACE stiffness.** Breathing-mode scan 26.5, single-bond stretch 36.5 and force matching 34.4 eV/Å² give k = 32 ± 5 eV/Å². **Bulk checks.** MACE bond-stretch stiffness from elastic constants: SiC 18.4 vs 17.9 eV/Å² experiment (+2.9%), diamond 30.8 vs 29.5 (+4.1%); shear constants are soft, consistent with [15]. **Vibrations.** Calibrated on the C optical mode, the MACE Si in-plane peak is 52 meV vs 55 meV from DFT + vibrational EELS [14].

![Figure S6](figures/fig11_abtem_check.png)
*Figure S6. abTEM check of the image model used for training and the twin.*

![Figure S7](figures/fig12_energy_wells.png)
*Figure S7. The force law as energy wells: sideways stiffness of a lattice C (67.5 eV/Å²) and of the Si (37.3 eV/Å²).*

## S6. Negative results and audits

- **CNN length reader.** Trained on synthetic patches it returns its training prior on real data (1.569/1.607/1.654 Å for ranges centred at 1.55/1.60/1.65 Å): a synthetic-to-real gap, not used.
- **VAE on Si patches.** The latent space sorts patches by surrounding brightness (vacuum vs contamination), not by coordination.
- **Label audit.** For 53% of Si with two labelled neighbours, the empty third site is as bright as a C atom: the labels miss edge atoms.
- **Twin "Turing test".** See S4.
- **Boltzmann inversion.** See Figure 3 of the write-up: C–C κ 97 (real) vs 99 Å⁻² (frozen twin); Si–C 16 vs 26 Å⁻²; 300 K stiffness 2.5 and 0.4 eV/Å² vs 45 and 32.

![Figure S8](figures/fig13_label_audit_view.png)
*Figure S8. Label audit on frame 33: empty third sites next to Si that look like C atoms (red).*

## S7. Literature with Valency MCP Bond

All literature work used Valency's MCP server (MCP Bond) from Claude: 22 logged query rounds (semantic search, title search, similar papers, citing papers, BibTeX export, ID look-ups). Full log: [`literature/valency_query_log_background.md`](literature/valency_query_log_background.md) and [`literature.md`](literature.md).

| Use | What Valency returned | Effect on the work |
| --- | --- | --- |
| Prior work and gap | Chakraborty 2020 [2]; citing papers: 5, none redo it; similar papers from the same group | Defined the open problem |
| Reference values | Nosraty-Alamdary 2017 [6], Hofer 2018 [5], Kalosakas 2013 [7] | DFT/experimental Si–C, C–C stiffness for validation |
| Precision limits | den Dekker 2013 [12], StatSTEM [13] | Noise budget (S1) |
| Independent checks | Bao 2023 [14], Deng 2024 [15] | Vibration check; expected MACE softening |
| Methods citations | abTEM [9], U-Net [10], DL atom finders [11], Boltzmann inversion [16] | Context for our own ML |
| Reference check | All references re-verified by ID on 17 Dec | Correct titles, authors, venues |

## S8. Reproducibility

All scripts are in [`src/`](src/), with run commands in the [README](README.md); [`results/`](results/) holds every number quoted here and [`results_log.md`](results_log.md) lists each step with its outcome. Data are downloaded by `data/fetch_data.sh`. Runtime on a 4-core CPU: about 2 h for everything except the optional MACE phonon and CNN ensemble runs.

## References (numbering as in the write-up)

1. S. V. Kalinin, O. Dyck, S. Jesse, M. Ziatdinov, Exploring order parameters and dynamic processes in disordered systems via variational autoencoders, Sci. Adv. 7, eabd5084 (2021). [arXiv:2006.10267](https://arxiv.org/abs/2006.10267)
2. M. Chakraborty et al., Reconstruction of the interatomic forces from dynamic STEM data, J. Appl. Phys. 127, 224301 (2020). [arXiv:2002.05689](https://arxiv.org/abs/2002.05689)
3. T. Susi et al., Silicon–carbon bond inversions driven by 60 keV electrons in graphene, Phys. Rev. Lett. 113, 115501 (2014). [arXiv:1407.4274](https://arxiv.org/abs/1407.4274)
4. M. Tripathi et al., Electron-beam manipulation of silicon dopants in graphene, Nano Lett. (2018), doi:10.1021/acs.nanolett.8b02406. [arXiv:1712.08755](https://arxiv.org/abs/1712.08755)
5. C. Hofer et al., Direct visualization of the 3D structure of silicon impurities in graphene, doi:10.1063/1.5063449 (2019). [arXiv:1809.08946](https://arxiv.org/abs/1809.08946)
6. D. Nosraty-Alamdary, J. Kotakoski, T. Susi, Structure and energetics of embedded Si patterns in graphene, Phys. Status Solidi B (2017), doi:10.1002/pssb.201700188. [arXiv:1704.08019](https://arxiv.org/abs/1704.08019)
7. G. Kalosakas et al., In-plane force fields and elastic properties of graphene, J. Appl. Phys. (2013), doi:10.1063/1.4798384. [arXiv:1211.5095](https://arxiv.org/abs/1211.5095)
8. I. Batatia et al., A foundation model for atomistic materials chemistry (MACE-MP-0). [arXiv:2401.00096](https://arxiv.org/abs/2401.00096) (2023).
9. J. Madsen, T. Susi, The abTEM code: transmission electron microscopy from first principles, Open Res. Europe (2021), doi:10.12688/openreseurope.13015.2
10. O. Ronneberger, P. Fischer, T. Brox, U-Net: convolutional networks for biomedical image segmentation. [arXiv:1505.04597](https://arxiv.org/abs/1505.04597) (2015).
11. M. Ziatdinov et al., Deep learning of atomically resolved STEM images: chemical identification and tracking local transformations, ACS Nano (2017), doi:10.1021/acsnano.7b07504
12. A. J. den Dekker et al., Estimation of unknown structure parameters from high-resolution (S)TEM images: what are the limits?, Ultramicroscopy 134, 34–43 (2013).
13. A. De Backer et al., StatSTEM, Ultramicroscopy 171, 104–116 (2016).
14. D.-L. Bao et al., Phonon vortices at heavy impurities in two-dimensional materials. [arXiv:2310.08399](https://arxiv.org/abs/2310.08399) (2023).
15. B. Deng et al., Overcoming systematic softening in universal machine learning interatomic potentials by fine-tuning. [arXiv:2405.07105](https://arxiv.org/abs/2405.07105) (2024).
16. T. C. Moore, C. R. Iacovella, C. McCabe, Derivation of coarse-grained potentials via multistate iterative Boltzmann inversion, J. Chem. Phys. (2014), doi:10.1063/1.4880555
