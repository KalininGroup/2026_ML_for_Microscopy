# Spatially supported recovery of weak MoS₂ peaks

**Modality note.** The visual crops from Zenodo 11065629 are HRTEM, as described in the [source paper](https://pubs.acs.org/doi/abs/10.1021/acs.nanolett.4c02391). Their results are separate from the STEM validation.

On Exp-000-7 and Exp-000-9, the coarse anchor missed 901 and 921 author-model reference points. At any inspected smoothing scale between 0.018 and 0.040 nm, at most 26 and 33 of those missing positions, respectively, lay within two pixels of a suitably separated raw-image detection. Relaxing cross-scale agreement alone therefore cannot recover most of the discrepancies. The underlying images and references can also disagree on weak sulfur sites.

The experimental repair requires matching weak peak candidates at two narrower scales, 0.022 and 0.034 nm, within 0.75 pixels. A new peak must be 0.145 nm or farther from every retained detection and have three or more retained neighbors within 0.24 nm. The maximum angular gap between those neighbors must be no more than 165°, so candidates supported from only one side are excluded. Existing detections are preserved. The rule was frozen before scoring the fresh crops.

## Observations

| Cohort | Coarse anchor matches / unmatched | Local repair matches / unmatched |
| --- | ---: | ---: |
| 68 Dynamic STEM-EELS replay views | 30,835 / 1,476 | 30,839 / 1,476 |
| Two fresh visually transcribed crops | 48 / 0 | 48 / 0 |

Replay recall increased from 45.551% to 45.556%, with no increase in unmatched detections. None of the four recovered matches was in the two original problem frames. In the fresh crops, three of the four missing visual marks were more than 13 source pixels from either readout's closest peak. The fourth was 0.20 pixels away on the finer scale and 15.11 pixels away on the coarser one. The local rule added no detections to these crops.

The new crops are nonoverlapping 96×96 windows from the same real monolayer TIFF. Their published clean-region mask only specifies where to analyze. Coordinates were visually transcribed point by point by the assistant on a lightly smoothed view with axes, recorded and committed before running the detector. This is a small AI-annotated reference with no human validation. The dataset itself does not provide complete human column labels. Nominal sampling was taken from the lattice calibration example in the archive and applied to this comparison. [Source images and author code](https://zenodo.org/records/11065629)

The search did not verify an open, fresh MoS₂ dataset with fully human-placed column labels. The AtomID-Net data documentation describes automatic Findfoci labels, and the autonomous fabrication project describes 55 hand-labelled support examples for classification. Neither establishes full manual localization ground truth for fresh images. [AtomID-Net methods](https://onlinelibrary.wiley.com/doi/10.1002/smsc.202300031) · [Autonomous fabrication annotation method](https://www.nature.com/articles/s41524-026-02025-w)

```sh
PYTHONPATH=src python -m atoms_challenge.mos2_visual \
  --archive data/raw/mos2-author-source.zip --out outputs/mos2-local-visual
```
