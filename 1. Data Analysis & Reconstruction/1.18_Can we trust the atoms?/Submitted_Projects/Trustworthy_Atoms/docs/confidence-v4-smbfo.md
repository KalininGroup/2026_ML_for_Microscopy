# Sm-BFO confidence review by projected column occupancy

The v3 confidence score rejected all 15 good crops in the previously evaluated Sm_7_2 field. Its strict-peak agreement term contributed −0.85 log-odds to each of those crops, and its learned detection-density term contributed about −0.90 to −0.46. The crop with the detector failure had the highest v3 score in the field (0.826). It found 89 peaks for 172 fitted columns, but the strict and smoothed variants largely retained the same subset. Agreement between detector settings cannot expose columns missed by all settings.

The new rule compares the number of detected interior peaks to the expected count of projected heavy cation columns. Expected count is twice the interior area divided by the square of a nominal 0.4 nm repeat. This uses the Bi/Sm and Fe sublattices imaged in the published geometry and the calibrated physical pixel size. The detector and matching tolerance remain fixed. The admissible occupancy range is 0.75–1.15 inclusive. The lower bound was chosen on the two previously scored fields; the upper bound guards against large numbers of extra peaks. The score is a physical occupancy ratio. An out-of-range crop is routed to review. The criterion requires known Sm-BFO acquisition geometry and does not apply to unfamiliar materials.

Sources: [Ghosh et al., detector reference fits and acquisition](https://www.nature.com/articles/s41524-021-00613-6), [experimental files](https://zenodo.org/records/4555979), and [published lattice parameter measurements](https://pmc.ncbi.nlm.nih.gov/articles/PMC9057518/).

## Locked external protocol

Sm_7_0, Sm_10_1 and Sm_20_1 were selected before scoring, one unseen acquisition from each of three compositions. Exact raw and label files are pinned by published MD5 sums. The same 4×4 grid in the fitted reference extent is used on each acquisition, with a four-pixel boundary exclusion and a two-pixel matching radius. The label extent defines the test region. The score and acceptance decision use only the image detections and calibrated scale. F1 ≥ 0.8 is a success. Crops from the same field are dependent. These fields are new within the same archive and experimental series.

Place the six archive files specified in the policy in one folder and run with the project's `wei` extra installed.

```sh
PYTHONPATH=src python -m atoms_challenge.smbfo_occupancy \
  --source-dir data/raw/smbfo-v4 --out outputs/confidence-v4-external
```

## Development replay

Sm_7_2 went from 0 to 15 accepted successful crops with its single failure still sent to review. Successful crops had occupancy in the range 0.815–0.959. The failed crop had occupancy 0.474 and missed 88 reference columns. Sm_13_0 went from 6 to 15 accepted successful crops, with its single failure still sent to review. The previous score's feature contributions and the full comparison are recorded in the development CSVs.

## External results at the locked cutoff

| Field | Successful crops / failures | Successful crops accepted, v3 → v4 | Failures accepted, v3 → v4 | Pooled detector F1 |
| --- | ---: | ---: | ---: | ---: |
| Sm_7_0 | 0 / 16 | 0 → 0 | 14 → 0 | 0.682 |
| Sm_10_1 | 16 / 0 | 3 → 15 | 0 → 0 | 0.968 |
| Sm_20_1 | 12 / 4 | 8 → 7 | 4 → 0 | 0.850 |
| All | 28 / 20 | 11 → 22 | 18 → 0 | 0.768 |

The fixed rule accepted 79% of successful crops and sent all 20 failures to review. It still sent six good crops to review, mostly in Sm_20_1. Results cover three fresh acquisitions from one experimental series. Sixteen of the 20 failures come from one field. Matching the expected count can still conceal localization errors if missed columns are offset by false detections. Extension to other imaging conditions and specimens requires a separate evaluation.
