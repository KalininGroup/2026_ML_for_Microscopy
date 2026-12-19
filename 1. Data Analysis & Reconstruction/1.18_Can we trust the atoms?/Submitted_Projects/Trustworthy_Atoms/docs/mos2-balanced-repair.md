# Restoring detections rejected by the strict MoS₂ screen

The strict screen removed 314 author-reference matches and all 17 added unmatched detections relative to the preceding version on 68 Dynamic STEM-EELS frames. Of the 314 removed matches, 285 failed the 130° angular-gap limit, 40 failed the minimum neighbor distance and 13 failed the outer contrast test. These reasons overlap.

The new option relaxes the angular limit to 135° only when the standard deviation of the three neighbor distances is at most 0.009 nm and normalized peak contrast against a 0.115 nm ring is at least 0.05. All other strict requirements still apply. The branch was selected retrospectively on the 68 previously examined frames. Those data use author-model coordinates. [Reference experiment](https://zenodo.org/records/10798656)

## Frozen visual cross-check

Two new experimental STEM–ADF regions from the Hong et al. antisite figure were selected for a separate, untuned check. The crops are within experimental panels b and c. The simulated and calculated panels were excluded. The 0.5 nm scale bar was measured on the figure and the images were resampled to 0.015625 nm/pixel. The assistant placed points before scoring and committed the points and rule. On these regions both the strict and the new readout match 16 of 22 visual marks, with zero unmatched detections. No gain was measured on these new regions.

This is a figure-based visual check without verification by a human expert. A public fresh dataset of MoS₂ STEM images with complete human point labels was not verified. The published fabrication examples contain manually labelled classification examples and AtomID-Net describes automatically obtained column coordinates. These sources document different annotation tasks. [Hong et al. figure and CC BY 4.0 license](https://commons.wikimedia.org/wiki/File:MoS2_antisites.jpg) · [Fabrication label scope](https://www.nature.com/articles/s41524-026-02025-w) · [AtomID-Net methods](https://onlinelibrary.wiley.com/doi/pdfdirect/10.1002/smsc.202300031#page=3)

```sh
PYTHONPATH=src python -m atoms_challenge.mos2_visual --balanced-screen \
  --figure data/raw/MoS2_antisites.jpg --annotations results/mos2-antisites-visual.json \
  --out outputs/mos2-balanced-fresh
```

## Replay results

| Version | Matched | Unmatched | Recall | Precision |
| --- | ---: | ---: | ---: | ---: |
| Strict | 31,132 | 1,477 | 45.99% | 95.47% |
| Balanced shell exception | 31,236 | 1,477 | 46.14% | 95.48% |

The exception restores 104 of the 314 lost matches across 43 images. The unmatched count is unchanged in every replay image. The exception stays opt-in pending evaluation against a complete human expert reference.
