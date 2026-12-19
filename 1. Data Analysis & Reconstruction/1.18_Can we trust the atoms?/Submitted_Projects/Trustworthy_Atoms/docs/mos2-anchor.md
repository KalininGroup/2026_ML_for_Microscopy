# Localization precision after cross-scale corroboration

The original 68-view MoS₂ evaluation had two frames where consensus increased unmatched detections relative to the earlier hexagonal readout. On Exp-000-7 all 11 unmatched consensus peaks were 2.02–3.29 native pixels from the nearest author coordinate. On Exp-000-9, 11 of 12 were 2.10–2.63 px away and the remaining peak was 8.65 px away. Five unmatched peaks in Exp-000-7 and four in Exp-000-9 were within 1 px of detections already produced by the earlier method. The tolerance is 2 px. The distances suggest localization or reference disagreement for most cases, with one clear spatial outlier. Independently verified coordinates would be needed to distinguish these causes.

The modified readout preserves the same one-to-one pairs between the fine and coarse scales. It returns the coarse coordinate for each pair and omits coordinate averaging. Both scales still need to detect the column. The detector settings and scoring radius are fixed. The original experimental modes remain accessible.

| Model-annotated replay | Averaged TP / FP | Coarse anchor TP / FP | Earlier hexagonal TP / FP |
| --- | ---: | ---: | ---: |
| Exp-000-7 | 869 / 11 | 870 / 10 | 818 / 10 |
| Exp-000-9 | 862 / 12 | 864 / 10 | 788 / 7 |
| All 68 views | 30,777 / 1,534 | 30,835 / 1,476 | 30,577 / 2,157 |

On those 68 development views, recall moves from 45.46% to 45.55% and precision from 95.25% to 95.43% relative to averaging. Exp-000-9 still has three more unmatched peaks than the earlier hexagonal detector, which detects fewer reference columns.

## Fresh experimental figure cross-check

The separate Speckmann et al. sequence provides four previously unused unfiltered HAADF-STEM panels with published overlays. The extractor reads the authors’ circle positions in the vector overlay, then maps them onto the unfiltered images. The 2 Å scale bar gives the original sampling. For the frozen detector comparison we crop native pixels [64,448) on both axes and resample with antialiasing to the development sampling of 0.015625 nm/pixel. A common four-pixel boundary exclusion and two-pixel matching radius apply at that scale. The four images are successive observations of one area.

The authors used a CNN to locate atomic positions and manually set thresholds for vacancy classification. This is a separate, partly human-reviewed reference. A fresh dataset with complete, independently human-placed column coordinates was not verified. The cross-check cannot establish human-reference accuracy. [Methods, Figure 1 and source PDF](https://arxiv.org/abs/2302.10529)

Both versions matched the same 72 of 148 markers and produced no unmatched predictions. The fresh sequence showed no recall improvement from coarse anchoring. The result remains an experimental alternative.

```sh
# PDF SHA-256: 41a3d95fd0004c52b80cab76ee26cb83fa2fa1c3175fe3459d146c0ef562082f
pdftocairo -f 6 -l 6 -svg paper.pdf figure.svg
PYTHONPATH=src python -m atoms_challenge.mos2_figure --svg figure.svg --out outputs/mos2-anchor-external
```
