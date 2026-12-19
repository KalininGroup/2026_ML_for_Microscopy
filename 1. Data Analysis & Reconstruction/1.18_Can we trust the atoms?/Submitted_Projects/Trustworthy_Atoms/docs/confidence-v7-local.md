# Local occupancy review for incomplete detections

Global occupancy and the nearest-neighbor spacing guard missed two crops from Sm_7_3. In a 4×4 grid, the sparsest cells had five and four detections, respectively. Their fitted references had eight and ten as the minimum over the cells. Both crops were below F1 0.8. The weak-peak preset improved F1 to 0.777 and 0.874, respectively, and retained at least 99% of base detections within two pixels.

V7 tests a review trigger on primary-detector results. Divide the four-pixel-trimmed image into a fixed 4×4 grid. The expected count per cell uses its physical area and the same two-column 0.4 nm projected lattice model as V6. If any cell has less than half its expected count, send the crop to review. V7 retains the existing rescue path, spacing veto and detector coordinates.

| Cohort | V6 accepted good / failed | V7 accepted good / failed |
| --- | ---: | ---: |
| 72 Sm-BFO development crops | 68 / 2 | 66 / 0 |
| 37 FEI Titan replay crops | 26 / 0 | 26 / 0 |
| 72 fresh Sm-BFO crops | 71 / 0 | 65 / 0 |

Sm_7_1 and Sm_10_0 were selected before scoring. The threshold and original file hashes were committed before evaluating either field. The protocol uses the fixed 6×6 interior grid, four-pixel exclusion, two-pixel matching and F1 ≥ 0.8 success criterion. The fitted coordinate extent defines the test region. Crops within an acquisition are dependent. Both versions caught the one failure in this panel. The local rule added six false rejections, so V7 is an experimental option and V6 remains the recommendation for this application. [Archive and fitted coordinates](https://zenodo.org/records/4555979)

The archive names the Sm_10_0 image `SM_10_0_HAADF.h5`. Provide it under the local name `Sm_10_0_HAADF.h5` along with the other three HDF5 files.

```sh
PYTHONPATH=src python -m atoms_challenge.smbfo_rescue --source smbfo-v7 \
  --policy results/confidence-v7-local.json --source-dir data/raw/smbfo-v7 \
  --out outputs/confidence-v7-unseen
```
