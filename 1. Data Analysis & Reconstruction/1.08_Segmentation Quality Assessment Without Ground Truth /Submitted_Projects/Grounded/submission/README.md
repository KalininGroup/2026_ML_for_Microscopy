# Ranking of the 3D masks

| File | Contents |
|---|---|
| [vesicle_ranking.csv](vesicle_ranking.csv) | 47 volumes with 8 masks each |
| [placenta_ranking.csv](placenta_ranking.csv) | 20 volumes with 10 masks each |

- Each CSV has a single column named `file` containing bare filenames without directory prefixes.
- The masks for each volume appear consecutively, with the highest-ranked mask in the top row. The order of volumes has no meaning.
- All volumes are included, including the 7 volumes with published ground truth. Judge v7 produced every ranking without reading ground truth.

Running `grounded run FOLDER --ranking` reproduces both files byte for byte. See [the evidence notes](../evidence/README.md) for accuracy on the 7 labelled volumes.
