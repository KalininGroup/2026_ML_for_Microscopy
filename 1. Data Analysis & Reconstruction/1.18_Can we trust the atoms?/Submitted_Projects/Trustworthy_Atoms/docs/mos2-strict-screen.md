# Tightening the MoS₂ candidate screen

The previous screen added 607 matches and 17 unmatched peaks on the 68 previously examined Dynamic STEM-EELS frames. All 17 lie 2.02–2.77 native pixels from the nearest author-model coordinate. Twelve occur in Exp-000. They are outside the fixed two-pixel scoring tolerance, and their proximity leaves possible image-to-reference localization disagreements. The diagnostic CSV records their coordinates, nearest reference, local contrast and neighbor geometry.

The additional screen uses the existing thresholds and asks for positive contrast against a wider 0.09 nm ring (normalized contrast at least 0.10), a minimum neighbor distance of 0.15 nm and a maximum angular gap of 130°. These criteria were selected on the 68 previously examined views. The test on these frames is a retrospective replay. [Reference experiment](https://zenodo.org/records/10798656)

## Independent STEM image cross-check

Two new, nonoverlapping crops come from the published STEM–ADF image of monolayer MoS₂ by Jinhua Hong et al. The crop excludes colored labels and the scale bar. Pixel sizes are estimated from the 1 nm bar and crops are antialiased and resampled to 0.015625 nm/pixel. The detector and crop coordinates were committed before testing. The assistant transcribed the evaluation points before viewing any predictions. This is a visual proxy without expert adjudication.

The edge-only method matches 26 of 49 visual points, with zero unmatched detections. The old and stricter screens both match 35 of 49, with zero unmatched detections. The test uses two crops from one published acquisition. The image is distributed under CC BY 4.0 and is linked here with credit. [Hong et al. image and license](https://commons.wikimedia.org/wiki/File:MoS2_vacancies.jpg)

A complete human-labelled MoS₂ STEM set could not be verified. The autonomous fabrication paper describes a small hand-labelled classification set. Dynamic STEM-EELS exports model predictions. The new figure therefore does not meet the expert-reference criterion. The crops used in earlier visual checks from Zenodo 11065629 are HRTEM according to the source publication and should not be counted as STEM validation. [Classification labels](https://www.nature.com/articles/s41524-026-02025-w) · [Earlier archive modality](https://pubs.acs.org/doi/abs/10.1021/acs.nanolett.4c02391)

```sh
PYTHONPATH=src python -m atoms_challenge.mos2_visual --strict-screen \
  --figure data/raw/MoS2_vacancies.jpg --annotations results/mos2-hong-visual.json \
  --out outputs/mos2-strict-hong
```

## Replay result

| Version | Matched | Unmatched | Recall | Precision |
| --- | ---: | ---: | ---: | ---: |
| Edge-only | 30,839 | 1,477 | 45.56% | 95.43% |
| Previous screen | 31,446 | 1,494 | 46.45% | 95.46% |
| Stricter screen | 31,132 | 1,477 | 45.99% | 95.47% |

The stricter screen eliminates the net increase in unmatched detections and preserves 293 of the previous 607 additional matches. This is roughly 48% of the earlier recall gain. The experimental option stays opt-in while independent expert labels remain unavailable.
