# Weak-column recovery and transfer to an FEI Titan

In the v4 audit, six successful crops were sent to review because estimated occupancy was 0.650–0.730, below 0.75. Five had zero false positives and one had three. They missed 41–59 fitted columns. Lowering the threshold alone would admit a known failure in Sm_20_1 with occupancy 0.666. The missing weak peaks motivate rerunning the detector with the existing close-weak-peaks preset when occupancy is below 0.75.

The revised detector retains the 0.75–1.15 occupancy band and checks the rescue geometry. Rescue detections go to review when more than 2% have another detection closer than 0.19 nm. The distance is below the expected projected separation of the two cation sublattices. The two percentages were chosen on the earlier Sm-BFO acquisitions. The rule only reruns sparse detections; a crop already above the upper limit remains in review.

## Locked microscope transfer

Evaluate every audited experimental SrTiO₃[001] view in Wei at its native resolution, with the original calibrated pixel sizes, the same nominal 0.4 nm repeat for the two projected cation sublattices, and the same cutoffs. The Wei paper identifies the instrument as a probe-corrected FEI Titan at 200 keV. The prior Sm-BFO series used an Oak Ridge Nion UltraSTEM at 200 kV. Reference coordinates on Wei were manually located and refined by Gaussian fitting. Retain the supplied reference grouping, as some views repeat the same field. Use two-pixel matching and four-pixel boundary exclusion, and define a successful view as F1 ≥ 0.8. The Wei archive had been examined in earlier project iterations and informed prior detector work. Its images and references were excluded from tuning the v5 rescue policy. The transfer mixes material, microscope and annotation differences.

- [Wei dataset and coordinates](https://acdc.alcf.anl.gov/mdf/detail/foundry_wei_atom_locating_benchmark_v1.1/)
- [Wei acquisition and annotation](https://arxiv.org/abs/2207.10173)
- [Sm-BFO materials and characterization](https://www.nature.com/articles/s41524-021-00613-6) and [microscope methods](https://www.nature.com/articles/s41524-020-00396-2)

```sh
PYTHONPATH=src python -m atoms_challenge.smbfo_rescue --source wei \
  --source-dir data/prepared/wei-experimental --out outputs/confidence-v5-wei
```

## Results

| Previously rejected Sm-BFO crop | Missed columns, v4 → v5 | F1, v4 → v5 |
| --- | ---: | ---: |
| Sm_10_1-0-1 | 41 → 6 | 0.870 → 0.977 |
| Sm_20_1-0-1 | 56 → 1 | 0.821 → 0.997 |
| Sm_20_1-1-2 | 53 → 3 | 0.830 → 0.992 |
| Sm_20_1-2-2 | 59 → 0 | 0.805 → 1.000 |
| Sm_20_1-3-0 | 57 → 29 | 0.803 → 0.872 |
| Sm_20_1-3-1 | 50 → 1 | 0.840 → 0.997 |

The development replay recovered all six. On those 48 Sm-BFO crops the new detector produced 46 successful results, with 42 accepted. Both remaining failures went to review. Pooled detector F1 rose from 0.768 to 0.916. These figures describe development data.

On the FEI Titan, 37 images provided both successes and failures. V4 accepted 25 successes and three failures. V5 accepted 26 successes and three failures and routed eight failures to review. Pooled detector F1 moved from 0.8971 to 0.8985. The three accepted failures were already above the occupancy floor with the original detector, so the rescue path did not affect them. In this cohort the occupancy band allows some sufficiently dense but poorly localized results. Treat the cross-instrument figures as a transfer check on this specific cohort.
