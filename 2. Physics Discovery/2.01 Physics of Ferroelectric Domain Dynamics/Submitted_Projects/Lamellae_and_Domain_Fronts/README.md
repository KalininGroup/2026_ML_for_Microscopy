# Lamellae can guide domain fronts in PZT

Challenge 2.1, Machine Learning for Microscopy Hackathon 3.

**Authors:** Miguel Baeza Sánchez, Carmen Vidal Amorós, Jesús Ortiz Perona, José Francisco Cánovas Cerezo, Luis Álvarez Mira, Jorge Reig Calatayud  (University of Alicante)

In two PZT areas, domain fronts advance 2 to 3 times more readily along ferroelastic lamellae than across them under positive bias. We do not detect this in a later series under negative bias. Seeing this meant checking the data first: one recorded microscope setting reverses the sign of 23 of the 80 DD frames. This repository finds and corrects that change, runs the lamella test, and predicts where the HH front goes next.

![DD phase offset](results/DD_summary.png)

## Results

- **DD, frame 57:** the phase offset goes from +90° to −90°. With the starter notebook's method, the last frame is 96% switched as recorded and 4% with the offset corrected.
- **PFM Guard:** found 120 of 120 injected sign flips and 113 of 120 uniform offsets at 40% of the typical signal. At 10% it found only 36 of 120.
- **HH, lamellae:** at matched local shape, the front is 3.0 times more likely to advance along the lamellae than across them (95% interval 2.1 to 4.2; at most 1.5 with shifted topography).
- **CC, lamellae:** the same test on frames 0–38 gives 1.9 to 2.6 depending on the zero level, always above 200 shifted-topography controls.
- **Image direction:** allowing for a preferred image direction, the ratio is 3.3 in HH (2.4 to 4.8) and 2.2 in CC (1.8 to 2.7).
- **HH, speed:** the mean front speed is 2.9 nm/min along the lamellae and 0.8 nm/min across.
- **CC and DD, same area:** at the points crossed in both series, the ratio is 2.9 (2.4 to 3.6) in CC, under positive bias, and 1.1 (0.8 to 1.5) in DD, under negative bias. With only DD frames at or below 10.5 V, the CC maximum, it is 1.2 (0.9 to 1.5).
- **HH, kinetics:** an empirical law whose rate also falls with the remaining area fits the area within about 0.3 µm². The data do not fix its exponent: 0.25 to 2 fit almost equally well.
- **HH, forecast:** trained on frames 0–19, the model overlaps the measured change at frame 38 by 0.54. Without topography the overlap is 0.42; uniform shrinking gives 0.39, and 81 shifted topographies reach at most 0.46. At frame 29 the gain over no topography is not resolved (−0.01 to 0.14).

![HH forecast](results/HH_summary.png)

## Run it

1. Download the three archives from [Zenodo](https://doi.org/10.5281/zenodo.23320089) into one folder. You can leave them zipped.
2. Install the packages (tested with Python 3.13): `pip install -r requirements.txt`
3. Run everything, about 25 minutes on 2 CPU cores: `python run_all.py PATH_TO_DATA output`

To check your own Asylum Research files, install only the detector and run it on a folder:

```
pip install .
pfm-guard FOLDER_WITH_IBW_FILES PREFIX
```

Without installing: `python src/pfm_guard.py FOLDER_WITH_IBW_FILES PREFIX`

To try other bias curves, open `demo/index.html` in a browser.

## Where things are

| File | What it does |
|---|---|
| `src/pfm_guard.py` | Flags setting changes, sign inversions and uniform background; corrects the sign |
| `src/guard_test.py` | Tests PFM Guard with injected faults |
| `src/lamella_test.py` | Front motion along and across the lamellae |
| `src/cc_replication.py` | The same test in CC, with several zero levels |
| `src/direction_test.py` | CC and DD compared at the same points; angle dependence |
| `src/relief_pinning.py` | Whether the front stalls at steep relief (yes in HH, not in CC) |
| `src/cc_forecast.py` | The HH forecast recipe applied to CC (it does not work there yet) |
| `src/robustness_checks.py` | Equal bias range, block size, image direction and bias lag |
| `src/forecast_controls.py` | The HH forecast against 81 shifted topographies |
| `src/creep_exponent.py` | Creep law and how well the data fix its exponent |
| `src/front_model.py`, `src/hybrid_model.py` | Learned front model and kinetic rate law |
| `src/blind_test.py` | Forecast of frames 20–38 and baselines |
| `src/confidence.py` | Switching probabilities and their calibration |
| `results/run_log.txt` | Output of a full run |

## Limits

- The forecast rests on one 39-frame series. Training never used frames 20–38, but we had explored the full video before choosing the model's inputs.
- CC and DD differ in bias direction, switching history (DD had already reached 20.5 V) and background. We cannot yet tell which one removes the lamella effect.
- The forecast does not yet transfer: in CC the same recipe overpredicts the area and does not beat uniform shrinking.
- PFM Guard corrects sign but only flags background. Its thresholds were set by hand and checked on these three series.
- The model is overconfident: where it says 95%, 82% of the points switched. Logistic and isotonic corrections learned from frames 0–19 made it worse.
- Bias and time rise together in HH, so the rate-law parameters are not material constants. The demo's what-if results have not been tested by experiment.

## Credits

Data: Roger Proksch, [doi.org/10.5281/zenodo.23320089](https://doi.org/10.5281/zenodo.23320089), CC BY 4.0. Earlier work on pinning by ferroelastic walls: [Liu et al. (2021)](https://doi.org/10.1002/adma.202103680). Developed with assistance from Claude (Anthropic)
