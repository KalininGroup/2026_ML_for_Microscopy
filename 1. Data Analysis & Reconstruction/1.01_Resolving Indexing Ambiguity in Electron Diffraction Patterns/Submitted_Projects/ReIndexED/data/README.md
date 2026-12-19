# Data

Data files are not committed. Put them here locally:

```
data/frames/       serial ED frames (*.tif), 512 x 512, from the hackathon dataset
data/datainfo.txt  acquisition metadata provided with the challenge
```

Acquisition parameters used by default (`reindexed.config.Experiment`):

| Parameter | Value |
|---|---|
| Microscope | JEOL JEM-F200, 200 kV |
| Wavelength | 0.02508 Å |
| Precession semi-angle | 1° |
| Calibration | 0.00583 Å⁻¹ / pixel |
| Detector | 512 × 512 counting, chip gap around rows/columns 254–258 |
| Cell (P2₁/c) | a = 11.429, b = 6.597, c = 11.395 Å, β = 95.750° |

Reference structures (CIF) may be used to validate results but never inside the pipeline.
