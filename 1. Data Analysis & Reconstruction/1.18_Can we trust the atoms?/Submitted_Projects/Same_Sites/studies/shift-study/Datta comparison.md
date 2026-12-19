# How Same Sites differs from Datta et al.

Reviewed on 16 December 2026 using the 26-page [Research Square preprint, version 1](https://doi.org/10.21203/rs.3.rs-11485423/v1), its 14-page supplementary information and the [public code snapshot](https://github.com/INQUIRELAB/Hybrid-STEMSeg-Centroid-Robust-Atomic-Site-Localization-in-Noisy-STEM-Images/tree/2431dd35d7cc2d7f56584c146e020b784e978521). The preprint was posted on 11 November 2026. This is a comparison of methods and reported evidence. We did not reproduce their training.

## Where the studies overlap

Datta, Sharif and Banad already connect detection errors with structural measurements. Section 2.3, Table 2, Figure 4 and Table S6 propagate predicted coordinates to nearest-neighbour errors. Their evaluation includes Gaussian noise, Poisson noise, mixed corruptions and a blur sweep. Their ablations show that the relative performance of different networks depends on the target definition and the degradation. Adding a Transformer did not consistently improve the coordinate measurements. It would be inaccurate to claim that Same Sites first showed that good detection can coexist with poor metrology.

| Question | Datta et al. | Same Sites |
|---|---|---|
| What changes? | Architecture, corruption strength, training labels and access to target examples. | We hold the finder fixed within each comparison. We change processing, the reference used to score a prediction, or the sublattice position in a simulation. |
| What is the target? | Centroid accuracy, segmentation and frame-averaged downstream descriptor errors. | Each specific raw reference pair keeps its identity. We count losses and gains separately and compute distance error on the intersection. |
| What is the validation unit? | Three repeated 9/2/3 parent splits for headline robustness. A separate 11/3 split supplies the descriptive structural comparison. | Synthetic scene groups for the starter. Ten experimental images for the crossing of pass and loss. Repeated Wei annotations stay within groups. Twenty time blocks in one S2 acquisition cannot establish specimen-level transfer. |
| What counts as a match? | Greedy one-to-one centroid matching with a default six-pixel tolerance, plus a sensitivity analysis. | The starter comparison follows the challenge's two-pixel assignment. The signed simulation separately requires all five correct sites. |
| What decision is supported? | Which localizer to test for a new domain and how target supervision changes performance. | Which original distance needs inspection even if the image passes, and how much of an imposed signed movement survives the readout. |

## A comparison a reader can check

Table 2 reports, at Gaussian standard deviation 1.0 in normalized intensities, nearest-neighbour errors of 0.40 px for Hybrid-STEMSeg and 0.29 px for its no-Transformer variant. These values cannot be ranked against the 0.222 px in our README. We smooth the image with a one-pixel spatial kernel. Their experiment adds intensity noise. We condition that error on 450 retained experimental pairs, while their table averages by parent frame. Table S6 explicitly allows unavailable estimates. Our added step is an accounting of **which** measurements enter and leave the support set.

The distinction matters on frame 04. There are 40 raw measurable pairs and 42 after smoothing, but just 38 in common. A count increase of two hides the loss of two original pairs and acquisition of four different ones. See the [archived frame rows](../benchmark/evidence/atoms/results/experimental/frames.csv).

## Limits and reproducibility

Sections 3.5–3.9 and supplement sections 8, 9 and 14 emphasize the choice of coordinate targets and the small number of independent frames. We share the Wei benchmark family and work on Sm-doped BFO. We do not assume that the parent keys or emitted coordinates match. The manuscript lists the Sm-BFO deposit 4555978. The inspected reproduction README describes a COM-only subset and points to a different deposit, 4876786. Resolving those manifests would be necessary before a head-to-head comparison. We did not verify an identical pair-identity implementation in their inspected code. Absence of such a check in a particular bundle cannot establish priority.

The value of the signed experiment is that we prescribe the direction and magnitude independently of the detector. A simulated response is conditional on the scattering and sampling model. Neither a reference fitted to the same image nor an ideal crystal certifies experimental accuracy. The noise variants, the choice of image and the source of the reference all remain part of the measurement definition.
