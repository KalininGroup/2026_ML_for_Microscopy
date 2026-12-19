# WaveMode segmentation: materials and lamellae, with confidence

For challenge 1.13 (data segmentation in force spectroscopy). Takes Nanosurf WaveMode NMA `.nhf` scans of PS-LDPE and gives:

- a map of stiff domains (probably PS) and matrix (probably LDPE)
- a map of the lamellae (needles) inside the matrix, with a confidence for every pixel
- the estimated number of materials, and a table of properties per phase

![All seven scans](example_output/overview_all_scans.png)

## Run it

```
pip install -r requirements.txt
python segment_wavemode.py results scan1.nhf scan2.nhf
```

Allow a few minutes per scan the first time. Maps are cached in `results/cache`, so later runs are faster.

In a notebook:

```python
from segment_wavemode import segment, figure
r = segment("scan.nhf", cache="results/cache")
figure(r)
r["summary"]       # the numbers
r["confidence"]    # 512 x 512, probability that a pixel is lamella
r["lamella"]       # True where confidence is at least 40%
```

| Output | What it holds |
|---|---|
| `overview_all_scans.png` | phase maps of every scan, and the FFT spectra |
| `segmentation_<scan>.png` | eight panels: inputs, FFT and Sato responses, confidence, phases |
| `labels_<scan>.npz` | phase map (0 matrix, 1 possible lamella, 2 lamella, 3 stiff, 4 edge or particle), confidence, cleaned slope |
| `segmentation_summary.csv` | areas, number of materials, agreement with the backward pass, properties per phase |

## How it works

![Pipeline](example_output/pipeline_diagram.png)

1. **Materials.** k-means with two groups on the unloading slope. Two groups separate better than three or four in all seven scans.
2. **Lamella response.** After removing scan-line drift and the stiff domains, two filters look for thin bright lines in the slope map: an FFT band-pass applied in 16 directions, and a Sato ridge filter.
3. **Confidence.** Both responses are converted to a probability using hand-labelled patches. 40% or more is mapped as lamella, 20–40% as possible lamella.
4. **Check.** The same steps run on the backward pass. A real feature is in the same place in both.

**Why an FFT.** The lamellae are a fine, repeating texture. At ~96° the matrix has a hump of FFT power at about 30–120 nm that is missing at 106°. The filters pick out that band, and applying them direction by direction separates lines from blobs and noise.

## Results on the seven scans

| Scan | Size | Stiff area | Lamellae, share of matrix | Lamella agreement with backward pass* |
|---|---|---|---|---|
| 1. 106.0°, 22 Feb 12:31 | 20 µm | 32.7% | 2.1% | 0.33 |
| 2. 95.4°, 22 Feb 17:05 | 20 µm | 32.6% | 18.5% | 0.47 |
| 3. 104.9°, 22 Feb 19:28 | 20 µm | 31.6% | 1.0% | 0.49 |
| 4. 96.5°, 22 Feb 22:28 | 5 µm | 4.4% | 33.0% | 0.81 |
| 5. 106.0°, 23 Feb 09:00 | 5 µm | 3.1% | 1.5% | 0.44 |
| 6. 95.4°, 23 Feb 11:41 | 5 µm | 5.5% | 36.4% | 0.78 |
| 7. 106.0°, 23 Feb 12:57 | 5 µm | 4.0% | 0.4% | 0.68 |

*Cohen's kappa: 1 is identical, 0 is chance. For the stiff domains it is 0.92–0.99 in every scan.

- **Two materials in every scan.** The stiff domains also lose less energy per tap and release the tip earlier than the matrix in all seven scans. Neither was used to find them.
- **Three mechanical phases at ~96°, two at ~105°.** The lamellae are most likely crystalline LDPE, not a third material.
- "deg" in the file names is read here as temperature in °C. The files do not say so; the lamellae disappearing near 105 and returning near 96 is what suggests it.

## How good is it

Scored on six hand-labelled patches (four with lamellae, two without), always on a scan the method had not seen.

| At 40% confidence | 5 µm scans | 20 µm scans (labels resampled) |
|---|---|---|
| Mapped pixels that were labelled lamella | 69% | 61% |
| Labelled lamella pixels that were found | 67% | 58% |
| Falsely mapped area in patches without lamellae | 0.7% | 0% |

Many misses are at the edges of lines. If a line may be off by one pixel, the 5 µm figures become 84% and 85%.

![Calibration](example_output/calibration.png)

Other methods on the same held-out 5 µm scans, with the one-pixel allowance:

| Method | F1 |
|---|---|
| FFT response above 0.005 | 0.82 |
| **FFT + Sato confidence (this code)** | **0.84** |
| Random-forest pixel classifier | 0.84 |
| Small U-Net | 0.84 |

The trained models were no better, so they are optional (`optional/train_lamella_models.py`).

## Taken from the `phase_separation` notebook

| Idea | Outcome |
|---|---|
| Needles are visible at 20 µm | Correct, and now mapped |
| Filter sizes set in nm, not pixels | Adopted |
| Energy loss and release time | Adopted to describe the phases |
| Forward/backward agreement as a check | Adopted |
| Needles from topography, top 15% of ridge response | Not used. It also draws needles at ~105° (0.2–0.3 µm/µm², against 0.5 at 95°), because the cut-off is relative. The slope map separates the two temperatures better |
| Five-feature Gaussian mixture for the materials | Not used. Forward/backward agreement (adjusted Rand index) was as good on scans 1 and 2 but lower on the rest (0.58–0.84, against 0.89–0.98 for slope alone) |

## Limits

- **Labels.** Six patches by one person, drawn mainly on the slope image, which favours methods based on slope. Coverage in a single patch was off by up to 17 percentage points (48% labelled, 31% mapped).
- **Scores are slightly optimistic.** Filter sizes and the 40% cut-off were chosen using the same six patches.
- **20 µm scans are less certain.** Their 41 nm pixels are wider than many lamellae, so close neighbours merge and the 18.5% is not comparable with the 5 µm values. Their confidence comes from 5 µm labels resampled to that pixel size, and reads somewhat too high above about 65%. About 4% of the scan 2 lamella map is probably scan-line noise.
- **Lamella area is not crystallinity.** The drawn width depends on the tip and the filters.
- **Slope is uncalibrated.** Values above 1 on PS show that. A curve on a hard reference such as sapphire is needed for real stiffness or modulus.
- **Scan 1, near (17, 8) µm:** a patch mapped as stiff is probably unmelted LDPE.
- **Made for 512 × 512 pixels** and 612 samples per cycle. Other scans stop with an error. Changing `N` and `M` alone is not enough, because other sample positions in the code are fixed for 612 samples too. Use [`on_the_fly_analysis`](../on_the_fly_analysis) for them: it reads all sizes from the file.
- **Units.** Studio 16 files store the free wave in metres, Studio 18 files in volts. Both are converted correctly since 17 December 2026; earlier versions of this code read volts as metres.

## Add more labels

More labels are the most useful improvement, especially from another person.

```
python labels/make_labelling_page.py results new_page.html scanA.nhf scanB.nhf --seed 2
python calibrate_confidence.py lamella_labels.json results scanA.nhf scanB.nhf
```

The first command makes a web page for tracing lamellae. The second writes `results/calibration.json`; copy it over the one in this folder to use it.

## Files

| File | Purpose |
|---|---|
| `segment_wavemode.py` | the segmentation; settings are at the top |
| `nhf_to_images.py` | reads the `.nhf` file and turns waveforms into force and slope |
| `calibration.json` | response-to-confidence calibration |
| `calibrate_confidence.py` | makes that calibration from labels |
| `labels/` | hand labels, the page they were drawn on, and a script to make new pages |
| `optional/` | pixel classifier and U-Net |
| `example_output/` | results for the seven scans |
