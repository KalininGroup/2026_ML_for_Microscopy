# Ferroelectric Domain Dynamics in PZT Ceramics

**Links**

- Video: https://youtu.be/W79L0ZIla3Y
- Two-page summary: [summary/summary.pdf](summary/summary.pdf) ([download](https://github.com/chen1923/mic-hackathon3-pzt-domains/raw/main/summary/summary.pdf))
- Slides: [video/slides.pptx](video/slides.pptx)
- Data: R. Proksch, Zenodo, https://doi.org/10.5281/zenodo.23320090
- Code: https://github.com/chen1923/mic-hackathon3-pzt-domains

Microscopy Hackathon 3, challenge 2.1, "Physics of Ferroelectric Domain Dynamics" (Sergei Kalinin, University of Tennessee, Knoxville; Roger Proksch, Oxford Instruments Asylum Research).

**Question.** What controls where and when a ferroelectric domain switches in PZT ceramics under an applied tip bias?

**Approach.** We measure the switching bias of each pixel and the domain wall motion from time-resolved piezoresponse force microscopy (PFM) images, and compare them with a phase-field model that starts from the first measured image.

**Results.**
- Switching occurs by growth of existing domains: 98.9% of the newly switched area is connected to favored area of the previous frame (15% for random placement).
- The wall velocity depends on the bias history: at the same bias, the last visit is about half as fast as the first. Walls keep moving after the bias is decreased.
- A field factor for each grain, similar to the Schmid factor, reduces the error of the fitted area curves from 0.074 to 0.042 and predicts the switching sequence better than the distance to the initial domains (rank correlation +0.52 against +0.39).
- The model does not reproduce the motion after the bias is decreased. Adding thermal noise (`src/thermal.py`) did not improve this. Its transfer to the second series (CC) is limited.

![Measured and simulated switching bias](figures/summary_maps.png)

The two-page summary is in `summary/`. All numbers, checks and negative results are in `NOTES.md`.

## How to run

Requirements: Linux, macOS, or Windows with WSL; Python 3.11 or newer; a C compiler (`gcc` or `clang`). No GPU is needed.

```
git clone https://github.com/chen1923/mic-hackathon3-pzt-domains.git
cd mic-hackathon3-pzt-domains
pip install -r requirements.txt
python run.py all
```

| Command | What it does | Time |
|---|---|---|
| `python run.py data` | downloads the PFM series from Zenodo (300 MB), checks and extracts them | depends on the network |
| `python run.py test` | checks the C solver against known results (no data needed) | seconds |
| `python run.py figures` | repeats the image analysis and draws the figures | about 1.5 min |
| `python run.py verify` | repeats the best simulation and compares it with the stored one | about 1 min |
| `python run.py all` | the four steps above | |
| `python run.py ml` | machine-learning test (needs xgboost) | about 1 min |
| `python run.py fit` | repeats the full model fit | 28 min on 96 cores |

The result of the full fit is stored in `results/model_grain.npz`, so the figures do not need a cluster. The solver is compiled on first use; set the variable `CC` to choose another compiler. The times are from a laptop, except for the fit. The steps `data`, `test`, `figures`, and `verify` were checked from a clean copy on macOS (Python 3.11, clang) and Linux (Python 3.12, gcc 11).

## Code

| File | Content |
|---|---|
| `run.py` | entry point |
| `solver/tdgl.c`, `solver/test_tdgl.py` | phase-field (TDGL) solver and its checks |
| `src/load.py`, `src/register.py` | reading of the `.ibw` files, drift correction |
| `src/switching.py`, `src/boundaries.py` | switching bias map, grain boundaries (waypoints read by eye from the topography) |
| `src/microstructure_stats.py` | growth, distance and boundary statistics |
| `src/model_grain.py`, `src/verify.py` | model with a field factor per grain, fit and tests |
| `src/model.py` | first model version and shared functions |
| `src/creep.py` | wall displacement per frame |
| `src/thermal.py` | model with thermal noise: fit on frames 1-19, test on later frames (1620 runs, about 1.6 h on 96 cores) |
| `src/predict_ml.py` | machine-learning test |
| `src/summary_doc.py`, `src/video_slides.py` | build the summary, the slides, and the movie |
| `figures/`, `results/`, `summary/`, `video/` | figures, stored fit, two-page summary, slides and movie |
| `reference/` | official challenge material |

## Data

Source: R. Proksch, "Time-Resolved PFM Images of Ferroelectric Domain Switching in PZT Ceramics", Zenodo, DOI [10.5281/zenodo.23320090](https://doi.org/10.5281/zenodo.23320090), CC BY 4.0.

The files are Asylum Research `.ibw` images from a Cypher AFM. Per-frame metadata are in `reference/output/pfm_series_metadata.csv`.

| Series | Frames | Field of view | Pixels | DC bias |
|---|---|---|---|---|
| CC | 81 | 4 µm | 256 x 256 | Triangular sweep, about ±10 V (+10.5 to -9.5 V) |
| DD | 80 | 4 µm | 256 x 256 | Triangular sweep, about ±20 V (+20.5 to -19.5 V) |
| HH | 39 | 10 µm | 512 x 512 | Stepwise increase from 1 V to 11.5 V, with intermediate steps back down |

The data are not tracked in git. `python run.py data` places the files in `data/raw/`.

## Disclosure

**Work before the official start.** The hackathon started on December 15, 2026. On December 14, after the challenges were released, we did the data loading and quality checks, the switching bias map, the grain boundary map, the microstructure statistics, and the first version of the solver and model with a uniform field. The model with a field factor for each grain, the machine-learning test, the wall displacement analysis, and the summary were done from December 15. The commit history shows the dates. The plotting style (`src/originstyle.py`) comes from earlier work of the author.

**AI assistance.** An AI coding assistant was used for writing code, analysis, and text.

**External material.** The PFM data and the files in `reference/` are by others, as stated below. No pretrained models are used.

## License

The code and results in this repository are released under the MIT License (see `LICENSE`). The material in `reference/` is copied from [KalininGroup/2026_ML_for_Microscopy](https://github.com/KalininGroup/2026_ML_for_Microscopy) and remains under that repository's MIT License. The PFM data (not included) are from Zenodo, DOI [10.5281/zenodo.23320090](https://doi.org/10.5281/zenodo.23320090), under CC BY 4.0. The Ohio State logo in `video/` is a trademark of The Ohio State University and is not covered by the license.
