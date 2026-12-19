# Screening weak interior detections in MoS₂

**Modality note.** The visual crops from Zenodo 11065629 are HRTEM, as described in the [source paper](https://pubs.acs.org/doi/abs/10.1021/acs.nanolett.4c02391). Their results are separate from the STEM validation.

The previous fine-window recovery added 3,704 matches and 3,823 unmatched detections on the 68 previously examined Dynamic STEM-EELS frames. A two-scale peak can persist on scan texture or a shoulder. Loose neighborhood support also allows an interstitial peak when three nearby anchors occupy an uneven shell.

We compared candidates against the separately published model coordinates. A candidate's contrast is its intensity above the upper quartile of a 12-point ring at 0.065 nm, divided by the median center-to-ring contrast of retained columns in the frame. The median for matched additions was 0.276, compared with 0.166 for unmatched additions. The median maximum angle between adjacent neighbors was 132.5° for matched additions and 148.5° for unmatched additions. These are associations with the reference, which can itself contain localization errors.

The new screen applies only to extra interior candidates. It requires normalized contrast ≥0.30, three nearest neighbors within 0.19 nm, standard deviation of their distances ≤0.015 nm, and maximum angular gap ≤135°. The cutoff grid was explored on experiments 000, 002, 004, and 007. The selected setting maximized matched additions among the tested settings with at most 4% unmatched additions in those groups. Experiments 001, 003, 006, and 008 were reserved for this cutoff comparison. All 68 frames had previously been evaluated with the older rule, so this is a grouped retrospective replay. [Reference data](https://zenodo.org/records/10798656)

## Frozen visual cross-check

Two new, nonoverlapping crops came from the same real monolayer TIFF as earlier visual checks. The assistant placed points visually before running any detector on these crops. Coordinates and code were committed before scoring. The screen retained the same one extra match and zero unmatched detections as the unscreened interior variant, moving from 51 to 52 matches out of 55 marks relative to the edge repair. These annotations have no human adjudication. [Image archive](https://zenodo.org/records/11065629)

The search did not verify an open, fresh MoS₂ series with complete human point labels. In particular, AtomID-Net reports automatic labeling, STEM2Crystal provides ideal crystal structures, and the 4D-STEM archive provides diffraction images. They do not establish exhaustive human column coordinates for this task. [AtomID-Net methods](https://onlinelibrary.wiley.com/doi/10.1002/smsc.202300031) · [STEM2Crystal](https://huggingface.co/datasets/gary23ai/STEM2Crystal-Bench) · [4D-STEM archive](https://zenodo.org/records/13340734)

```sh
PYTHONPATH=src python -m atoms_challenge.mos2_visual --screen-interior \
  --archive data/raw/mos2-author-source.zip \
  --annotations results/mos2-visual-crops-contrast.json --out outputs/mos2-screen-fresh
```

## Results on the 68 previously examined frames

| Cohort | Edge repair matches / unmatched | Screened repair matches / unmatched |
| --- | ---: | ---: |
| Cutoff development groups | 19,118 / 662 | 19,504 / 677 |
| Reserved groups for this cutoff | 11,721 / 815 | 11,942 / 817 |
| All eight groups | 30,839 / 1,477 | 31,446 / 1,494 |

Overall recall rose from 45.56% to 46.45%, with precision moving from 95.43% to 95.46%. In reserved groups, recall moved from 44.78% to 45.63% and precision from 93.50% to 93.60%. The screened rule retains 607 of the unscreened method's 3,704 additional matches and 17 of its 3,823 additional unmatched detections. Unmatched counts still increase relative to edge repair. On the original two visual crops the screen preserves one of the three interior recoveries and produces no unmatched detections. The feature remains experimental pending human-annotated validation.
