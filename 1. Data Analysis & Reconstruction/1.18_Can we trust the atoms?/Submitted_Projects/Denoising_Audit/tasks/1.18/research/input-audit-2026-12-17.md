# Task 1.18 input and run audit, 17 December 2026

Bashir Kazimi’s task asks whether processing an atomic-resolution image preserves measurable column positions and whether confidence identifies unreliable measurements. The organizer allows direct raw-image methods as a separate comparison. The public task channel contained eight joins and no data posts when checked. [Task statement](../../../shared/brief/problems.md) · [Slack channel](https://mic-hackathon.slack.com/archives/C0CS8MK0945) · [Organizer starter and submission list](https://github.com/DL4EM/michack3-trustworthy-atoms/tree/cd3a2869)

## Source inventory

| Source | Available material | Previous use or limitation |
|---|---|---|
| ParticleLocSeg experimental | Ten annotated STEM images of supported nanoparticles, 1,329,340 bytes | All ten evaluated on the M5 laptop. Approximate coordinates, no per-image pixel calibration. |
| ParticleLocSeg noise ladder | 500 procedural scenes × 12 variants, 1,052,906,581 bytes | Full source downloaded on the laptop. Its starter run prepared 30 scenes, with 108 validation images and 252 test images in disjoint groups. |
| Optional synthetic training | 10,000 images, 5,981,153,392 bytes | Omitted from the laptop baseline. Karla’s task inventory records no complete copy. |
| Optional Wei transfer | 233,921,879-byte HDF5 with 104 metadata-experimental records | Updated organizer importer excludes ten misaligned raw records and groups repeated coordinates. Use 94 raw images for scored transfer, grouped by dependence and reported by material. No verified team score found. |
| Additional Zenodo material | 968 TIFFs in various_exp_data.zip and four published model-weight files | Karla’s cache has the complete 41,089,350-byte ZIP, AtomAI weights and fine-tuned AtomSegNet weights. The localization and segmentation weight files are incomplete or absent in that inventory. The ZIP lists only TIFFs, with repeated-frame series and no separate coordinate file. Any use as a scored set requires a verified reference mapping. |

The local starter was pinned to a7647e7f. Upstream cd3a2869 adds the Wei correction. The organizer converter verifies the pinned ParticleLocSeg files and writes numeric NPZ arrays. A separate export from a human is unnecessary. [Organizer data guide](https://github.com/DL4EM/michack3-trustworthy-atoms/blob/cd3a2869/data/README.md) · [Zenodo inventory](https://zenodo.org/records/10887716) · [Wei record](https://doi.org/10.18126/E73H-3W6N)

## What prior runs established

The laptop measured raw versus Gaussian smoothing. Synthetic test F1 increased from 0.8429 to 0.9692. Across ten experimental images F1 fell from 0.9436 to 0.9274, missed columns increased from 25 to 51, extras fell from 56 to 51, and matched-only mean position error improved from 0.4103 to 0.2609 pixels. All ten passed the shared F1 threshold of 0.8, so those images demonstrate column-level failures but cannot distinguish confidence rankings by the binary failure rate. The P7 script includes an explicitly labeled experimental-label oracle, useful only as a retrospective upper bound. [Measured laptop report](../../../shared/dl4em/BASELINE.md) · [P7 script](../solutions/p7/atoms_p7.py) · [Organizer evaluation protocol](https://github.com/DL4EM/michack3-trustworthy-atoms/blob/cd3a2869/docs/evaluation.md)

Karla’s earlier execution job restricted runs to standalone numeric validation exports or generated scenes, prohibited access to the mixed source and test inputs, and set 16 lead starts, 55 compute-minutes and a review reserve of six. Round 9 pursued tenfold missed-site recovery on private synthetic scenes. It recovered 270 of 4,823 misses against its prior method. These are historical internal targets and synthetic results. The organizer’s protocol instead preserves scene groups and freezes choices before experimental evaluation. The M5 historical results and the 21 original test scenes are already exposed. [Karla run history](experiments/1.18.md)

The restart decisions were pending at the time of this audit.

The subsequent Karla run prepared the 6,000-image ladder and 94-image corrected Wei manifests and replayed the ten experimental images. See the [current task](../README.md) for progress and the [approved brief](../RESTART.md) for scope.
