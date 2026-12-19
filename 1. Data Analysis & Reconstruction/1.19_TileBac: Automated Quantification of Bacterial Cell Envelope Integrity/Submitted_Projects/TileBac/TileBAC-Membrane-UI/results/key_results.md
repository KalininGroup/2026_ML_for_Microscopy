# TileBac key results

Sources are [summary.json](summary.json) and [results.json](results.json). IM means inner membrane and OM means outer membrane.

## Synthetic recovery

Across 96 injections, each membrane experiment included eight cells per split and three target lengths per cell (10, 20 and 40 px). Each table entry averages 24 trials. The two OM rows score the same injections at different processing stages. F1 measures recovery of injected contour length. MAE is mean absolute length error.

| Experiment | Validation F1 | Test F1 | Validation MAE | Test MAE |
|---|---:|---:|---:|---:|
| IM signal loss | 93.45% | 93.62% | 2.01 px | 2.24 px |
| OM mask omission before filtering | 99.49% | 99.77% | 0.23 px | 0.09 px |
| OM mask omission after contrast-to-noise filtering | 12.33% | 8.33% | 20.84 px | 22.96 px |

The raw OM detector recovered the injected omissions closely. Most did not survive contrast filtering. The experiment cannot establish how that filter handles genuine biological disruptions.

## Real cryo-EM images

The dataset contains 18 validation and 52 test images. The table pools YOLOv11 results across both splits. Records refer to segmented cell candidates. Analyzed populations differ between membranes.

| Measure | IM | OM |
|---|---:|---:|
| Analyzed records | 61 | 85 |
| Records with retained candidate gaps | 34 | 3 |
| Initial candidate gaps | 142 | 109 |
| Retained candidate gaps | 68 | 6 |
| Polar / lateral | 29 / 39 | 2 / 4 |
| Total estimated gap length | 2,270.58 nm | 1,085.65 nm |
| Mean estimated continuity | 98.69% | 99.68% |

- Across 61 eligible cell records, no IM–OM pairs matched at 10 px. One pair matched at 20 px. Only four OM candidate gaps were eligible.
- Across all 52 test images, mean IM Dice was 91.30%. Mean raw OM Dice was 14.18% and reconstructed OM Dice was 91.53%. These measure region overlap. Reconstruction changes the mask representation.
- Overall image-level detection agreement with annotation-derived calls had F1 of 65.31% on 39 of 70 images. The other 31 were excluded. These calls are derived from segmentation annotations and cannot establish biological accuracy.

High continuity can coexist with short localized gaps. Neither the synthetic scores nor the real-image counts establish that a membrane is biologically intact or damaged.
