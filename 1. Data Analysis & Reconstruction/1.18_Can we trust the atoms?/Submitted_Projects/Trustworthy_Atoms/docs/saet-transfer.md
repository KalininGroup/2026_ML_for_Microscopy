# Transfer check on a Nion UltraSTEM 100

Tian et al. provide two separate Re-doped MoS₂ areas with 13 ADF-STEM tilt projections each, recorded at 60 kV on a Nion UltraSTEM 100. These areas are new to this project. They differ in material and acquisition from the FEI Titan SrTiO₃ and Sm-BFO validation. The same area contributes all projections within a series. [Acquisition and processing](https://www.physics.ucla.edu/research/imaging/Publications/pdf/sAET_2020.pdf) · [Data files](https://www.physics.ucla.edu/research/imaging/sAET/)

The comparison evaluates the published raw projections against approximate bright-column coordinates extracted from the corresponding author-denoised and deblurred projections. This processed-image reference shares the underlying measurement and can miss weak columns or reflect alterations introduced by processing. The downloaded files do not provide full independent 2D annotations for both fields. We use 0.03434 nm/pixel as the nominal sampling from the authors’ dataset-A MATLAB refinement script and also apply that scale to the second archive series. The 2 px match tolerance is defined in native pixels. We drop the raw stack’s additional fourteenth entry, align dimensions by trimming one raw pixel from each edge, and require central smoothed raw/processed correlation above 0.90. A fixed central 240×240 region and the usual 4 px boundary exclusion define the scored area.

Series 1 is development. Series 2 is held out as a whole. The published files and development split are pinned before scoring. The proposed material-specific change uses a hexagonal one-visible-column lattice with repeat 0.316 nm and a detector minimum peak separation of 0.16 nm. It keeps the existing 0.75–1.15 occupancy band and 5% cap on peaks within 0.19 nm of a neighbor. The holdout result measures that corrected configuration as a whole, including its effect on the detected coordinates.

```sh
PYTHONPATH=src python -m atoms_challenge.saet_transfer --source-dir data/raw/saet \
  --cohort 2 --correction results/saet-correction.json --out outputs/saet-holdout
```

## Results at the fixed threshold

| Area and method | Successful / failed projections | Accepted successful / failed | Pooled F1 |
| --- | ---: | ---: | ---: |
| Development, V6 | 11 / 2 | 5 / 0 | 0.9094 |
| Development, hexagonal | 11 / 2 | 11 / 0 | 0.9196 |
| Held out, V6 | 11 / 2 | 3 / 0 | 0.9222 |
| Held out, hexagonal | 11 / 2 | 11 / 1 | 0.9110 |

The V6 failures on held-out projections 6 and 11 had 404 and 552 false detections. In those projections 80% and 91% of detections, respectively, had another peak within 0.19 nm. V6 sent both to review. After the material-specific change, across the held-out area, false detections fell from 1,597 to 97 and missed columns rose from 120 to 1,602. The method raised specificity at the expense of recall. Failure identities also changed. The new configuration incorrectly accepted projection 8. Its occupancy of 0.764 cleared the cutoff and it had no close pairs, but 273 reference points were missed and F1 was 0.7991. Projection 1 had F1 0.6606 at occupancy 0.597 and went to review. These results depend on the processed-image reference and choice of evaluation tolerance.

The hexagonal correction is archived as an experiment. Its higher coverage came with an accepted failure and lower pooled F1 in the held-out region. The established V6 perovskite policy remains scoped to its earlier validation.
