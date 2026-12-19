# 1.14 · Rebuild AFM force curves from a few points

An AFM force curve here has 150 samples. We keep 15 of them and rebuild the rest with a model learned from **full curves measured first**: 7,000 curves of the same map in the headline test. For another material it only works with new full curves of that material (see "Where it loses"). **The reduced sampling is done in software**: every curve was measured in full and we hide 135 of its 150 samples. No instrument recorded fewer points, and whether an instrument can do that is not tested.

```sh
uv run reproduce.py
```

This needs [uv](https://docs.astral.sh/uv/) and nothing else. The data is the SBS-PS example map inside the `nanosurf` 2.0.7 Python package (MIT licence), so it arrives with the install. The first run downloads many packages, including Qt, and took about 2 minutes here. Later runs take about 15 seconds. Without uv: `pip install -r requirements.txt`, then `python reproduce.py` (Python 3.12).

## What it gives: the useful operating point and the headline

One map of 10,000 curves, 15 of 150 points, every byte counted (calibration curves, model, kept values; details in "Data size" below). Median curve error in % of each curve's range.

| | Calibration curves | Size | Against lossless 1,660 kB | Curve error | Rows |
|---|---:|---:|---:|---:|---|
| Straight lines | 0 | 320 kB | 5.2 times smaller | 5.70 | development |
| **Final method, small calibration set** | **200** | **451 kB** | **3.7 times smaller** | **1.25** | development |
| **Final method** | **1,000** | **667 kB** | **2.5 times smaller** | **1.12** | development |
| Final method, the headline model | 7,000 | 2,287 kB | **0.73, larger than lossless** | **1.07** (straight lines 7.21 on the same rows) | final rows 75-99, scored once |

- The useful point is **200 to 1,000 calibration curves**: 451 to 667 kB against 1,660 kB for ordinary lossless compression of all curves, at 1.25 to 1.12 % curve error (straight lines: 5.70 %). These two errors are **development-row numbers** (rows 0-69, mean of 5 random draws of the calibration curves), not final-row numbers.
- The headline 7.21 to 1.07 % on the final rows comes from the model trained with 7,000 calibration curves. **That model is bigger than lossless compression for a map of 10,000 curves** (2,287 against 1,660 kB). Straight lines need no calibration curves.
- Same map, neighbouring rows, not independent cases (see the box below).

## Which rows the numbers come from

The map has 100 rows of 100 curves.

| Rows | Used for | How to score them |
|---|---|---|
| 0-69, development | learning, all choices, the default command | `uv run reproduce.py` |
| 70-74 | left unused as a gap | |
| 75-99, final | **the headline number**, scored once on 16 Dec 2026 | `uv run reproduce.py --final` |

We did not run `--final` ourselves after that one run. The code path was tested with development rows in place of the final ones. The saved output is [final/locked.txt](final/locked.txt) (only the folder path in its last part was shortened), made by [final/check.py](final/check.py).

**The same map, neighbouring rows.** The 2,500 final curves are 25 neighbouring rows of one 100 x 100 map, from the same sample, probe and scan as the 7,000 curves the model learned from. They are **not 2,500 independent cases**, and this is not a test on another sample, probe or instrument. Before this work, older and simpler methods had been scored on rows 50-99 and on the whole map, so earlier versions had seen part of these final rows. The honest unit is 5 blocks of 5 rows: ours was better than straight lines in 5 of 5 blocks, curve error difference -5.67 points [-10.72, -4.31] at 15 points. [final/check.py](final/check.py) itself warns that with 5 blocks these intervals are rough and probably too narrow. Anything about other maps comes from the second and third dataset below, and those tests used the simpler version.

## Results on the final rows

Median error over 2,500 curves, in % of each curve's own range. "Ours" is [a/a.py](a/a.py), chosen as the main version before the final run ([final/CHOICE.txt](final/CHOICE.txt)). It learned from 7,000 Forward curves in rows 0-69.

| Scan | Points | Curve, straight lines | Curve, ours | Adhesion, straight lines | Adhesion, ours | Peak, straight lines | Peak, ours |
|---|---:|---:|---:|---:|---:|---:|---:|
| Forward | 8 | 15.94 | **1.52** | 6.02 | **0.74** | 22.34 | **0.13** |
| Forward | 15 | 7.21 | **1.07** | 4.94 | **0.53** | 0.12 | 0.13 |
| Forward | 38 | 3.80 | **0.63** | 1.26 | **0.00** | 0.63 | **0.00** |
| Backward | 15 | 6.18 | **1.07** | 6.15 | **0.45** | 0.10 | 0.11 |

- **Same map, neighbouring rows, not independent cases**, see the box above the table of rows.
- At 15 points the peak is a **tie**. The even grid happens to contain sample 74, where most peaks sit.
- 0.00 means that the exact extreme point was measured on more than half of the curves. It is not model skill.
- With evenly spaced points, a different model ([b/b.py](b/b.py), kernel ridge regression) reaches 1.28 % at 15 points. That is the saved final-rows number for "learned, even points". The final model itself was never scored with even points on rows 75-99.

## How much comes from learning, how much from the choice of points

One ladder, 15 of 150 points, [results/ladder.json](results/ladder.json), made by [ladder/ladder.py](ladder/ladder.py) from [results/ladder_rows.csv.gz](results/ladder_rows.csv.gz). Median curve error in % of each curve's range. **Development rows 0-69, every step scored on the same 7,000 curves**, seven tests of ten rows. The mean curve is the average of the calibration curves with the kept samples copied in. "Mean + lines" draws straight lines through the difference between the kept samples and the mean curve. Learned = the final model [a/a.py](a/a.py), with even or with chosen points.

| Step | 8 points | 15 points | 38 points | Final rows, 15 points (saved) |
|---|---:|---:|---:|---:|
| Mean curve only | 14.59 | 14.26 | 12.95 | not scored (locked) |
| Mean curve + straight lines | 8.63 | 6.40 | 3.35 | not scored (locked) |
| **Straight lines** (the baseline) | 13.94 | 5.70 | 2.62 | 7.21 |
| Cubic spline | 14.63 | 5.51 | 2.93 | not scored (locked) |
| Learned, even points | 2.01 | 1.33 | 0.72 | 1.28 (other model, kernel ridge) |
| **Learned, chosen points (final method)** | **1.51** | **1.06** | **0.62** | **1.07** |

- **Learning gives about 94 to 96 % of the gain, the choice of points the rest.** At 15 points on the development rows: 5.70 to 1.33 is 4.38 points (factor 4.3), 1.33 to 1.06 is 0.26 points (6 %, factor 1.25). With 8 points 96 % and 4 %, with 38 points 95 % and 5 %. On the final rows the same split is 7.21 to 1.28 to 1.07, so 97 % and 3 %, using the other model for the even-point step. The even-point version of the final model is a bit worse than that other model (1.33 against 1.19 on the development rows), so point choice is worth between 3 and 6 % of the gain, depending on which even-point model is the reference.
- **The prior alone does not explain it.** The calibration average alone has 14.26 %, 2.5 times worse than straight lines. The gain comes from a model that links the 15 kept values to the other 135 samples, not from the shared shape of the curves.
- **Cubic is not a stronger baseline.** It is a little better than straight lines at 15 points (5.51 against 5.70, better in 5 of 7 tests) and worse at 8 and 38 points. Straight lines stay the baseline.
- Mean curve, cubic and the final model with even points were not scored on the final rows. Those rows are locked and are not scored again.
- The development numbers carry some selection optimism (about 60 variants were compared on those rows). Rebuild everything with `python3 -m unittest test_ladder_datasize`.

## Data size, everything counted

One map of 10,000 curves, 15 of 150 points. A learned method must first measure full **calibration curves**, and it needs a stored **model**. [results/datasize.json](results/datasize.json), made by [datasize/datasize.py](datasize/datasize.py) from [measurements/cost.txt](measurements/cost.txt), [measurements/ntrain_final_method_15.txt](measurements/ntrain_final_method_15.txt) and [datasize/model_bytes.json](datasize/model_bytes.json). Bytes per curve: raw one channel 302 (150 int16 and 2 for the baseline value), ordinary lossless compression (difference, byte shuffle, zlib) 166, 15 kept values 32. Model: simpler version 8,715 bytes, final method 76,851 bytes (8 components, float32, rebuilt from the stored numbers and checked in [datasize/model_bytes.py](datasize/model_bytes.py)). Calibration curves are counted at the raw 302 bytes.

| Method | Calibration curves | Curve error, % | Total | Against raw 3,020 kB | Against lossless 1,660 kB |
|---|---:|---:|---:|---:|---:|
| Straight lines, 15 points | 0 | 5.70 (development rows) and 7.21 (final rows) | 320 kB | 9.4 | 5.2 |
| Simpler version | 200 | 2.21 (development rows) | 383 kB | 7.9 | 4.3 |
| Simpler version | 500 | 2.14 | 464 kB | 6.5 | 3.6 |
| Final method | 200 | 1.25 | 451 kB | 6.7 | 3.7 |
| Final method | 1,000 | 1.12 | 667 kB | 4.5 | 2.5 |
| Final method | 5,000 | 1.06 | 1,747 kB | 1.7 | **0.95, larger** |
| **Final method, the headline model** | **7,000** | **1.07 (final rows)** | **2,287 kB** | 1.3 | **0.73, larger** |

- **The headline model (7,000 calibration curves) needs more bytes than ordinary lossless compression for a 10,000-curve map**: 2.29 MB against 1.66 MB. It only becomes smaller for maps of more than 14,678 curves. The old "9.4 times fewer bytes per curve" counted only the 15 stored values and is withdrawn. 302 against 32 bytes is true for the stored values only, and only straight lines come without calibration curves and model.
- With fewer calibration curves the trade is real: 200 curves cost 451 kB for 1.25 %, 1,000 curves 667 kB for 1.12 %. Straight lines cost 320 kB for 5.70 % on the development rows (the rows of the 1.25, 1.12 and 1.06 %) and 7.21 % on the final rows (the rows of the 1.07 %).
- If the calibration curves are themselves stored with lossless compression (166 bytes) the totals are smaller, see `total_bytes_calibration_lossless` in the json (final method, 1,000 curves: 531 kB, 3.1 times smaller than lossless; 7,000 curves: 1,335 kB, 1.24 times).
- Accuracy next to each size is a **measured** value only: final method rows 0-69, calibration curves drawn at random from the training rows, mean of 5 draws (5,000 means every training curve of a test, about 5,000 to 5,500); simpler version rows 0-69; 7,000 is the final-rows number, on a different set of rows. Curves picked from consecutive rows give slightly worse numbers ([measurements/ntrain_final_method_15.txt](measurements/ntrain_final_method_15.txt)).
- Reusing calibration curves for another map is not measured, and the new-material test below shows that it can fail. The simple save of bytes per map is therefore only the single-map case.

## Where it loses or does not help

| Test | Straight lines | Learned | Source |
|---|---:|---:|---|
| New material, no new full curves, curve error % | **4.02** | 10.79 | [results/new_material.json](results/new_material.json) |
| The same, plus 50 full curves of the new material | 4.02 | **3.17** | same file |
| Third dataset, **planned main claim** (5, 10 and 25 % of the points): better than straight lines on curve and adhesion error on all 4 areas | | **failed** (2, 1 and 1 of 4 areas), 2.4 times worse on PS-LDPE at 25 % | [results/third_dataset.json](results/third_dataset.json), [third_dataset/final3.txt](third_dataset/final3.txt) |
| Stiff/soft map agreement with the full map, 15 points (1 = identical) | 0.00 | 0.77 | [results/measurements.json](results/measurements.json) |
| The same, 38 points | | 0.90 | same file |

The first four numeric rows use a **simpler learned version** (one Gaussian, even points) on development rows. The final method was added afterwards, in the extra test below. The "new material" test splits the two materials of the same map. The learned version was trained on the less sticky one and tested on the sticky one.

### Extra test, after the final result: the final method on the new material

Added after the final run, on **development rows only** (rows 75-99 not read, `final/check.py` not run), same test as the row above (15 points, 2-means split of the curve shapes, trained on the less sticky material, tested on the sticky one, 5 tests of 14 rows). Plan written first: [new_material/PLAN_FINAL_METHOD.md](new_material/PLAN_FINAL_METHOD.md). Script [new_material/final_method_test.py](new_material/final_method_test.py) (24 s), saved [new_material/final_method_test.txt](new_material/final_method_test.txt) and [results/new_material_final.json](results/new_material_final.json). Median curve error in %:

| Full curves of the new material added | Straight lines | Simpler version (earlier) | **Final method** | Final method, adhesion (lines 1.86) |
|---:|---:|---:|---:|---:|
| 0 | **4.02** | 10.79 | 9.93 (**loses**) | 1.93 |
| 50 | 4.02 | 3.17 | **1.50** (draws 1.51, 1.51, 1.47) | 0.47 to 0.66 |
| 200 | 4.02 | 2.55 | **1.21** (draws 1.20, 1.17, 1.24) | 0.40 to 0.46 |

- Without new full curves the final method loses to straight lines as the simpler version did (9.93 against 4.02 %, peak error 0.85 against 0.29 %). With 50 full curves it beats them and also the simpler version.
- The "new material" is the second cluster of **the same map**, found by splitting the curve shapes. The added 50 or 200 curves are taken from training rows next to the test rows. This is not a test on another sample, probe or instrument, and the three draws are random draws of those curves, not independent materials.
- The second and third dataset tests still use the simpler version (the final method there is exploratory, third dataset table).

- It saves data, not scan time. The file gives no sign that fewer stored points make the scan faster. The reduced sampling is done in software, no instrument measured fewer points.
- It needs full calibration curves first, and they count: see the data size table. A new material needs new full curves too (50 are enough in the same-map test). With the calibration curves of the headline model counted, the total is larger than ordinary lossless compression of all curves.
- If all samples are already measured, ordinary compression of full curves is smaller than the headline model with its calibration curves ([datasize.txt](datasize/datasize.txt), [measurements/cost.txt](measurements/cost.txt)).
- A constant force offset breaks both the simpler and the final version. At 15 points this can be repaired, see the next section.
- A time shift also hurts. One sample nearly doubles the error of the final version (1.06 to about 2 %, development rows). The offset repair does not help here ([offset/shift_15.txt](offset/shift_15.txt)).

## Constant force offset (development rows only)

We added a constant force to the test curves and not to the learning curves. W2 is our final method with two changes: the points are chosen again assuming that any constant offset is possible, and the model ignores the offset. **W2 was never scored on the final rows.** The headline belongs to the final method without this change.

Median curve error in %, rows 0-69, 7-fold test:

| Points | Offset | Straight lines | Final method | W2 |
|---:|---|---:|---:|---:|
| 15 | none | 5.70 | **1.06** | 1.08 |
| 15 | +25 % of the range | 5.70 | 11.94 | **1.08** |
| 15 | -25 % | 5.70 | 12.38 | **1.08** |
| 8 | none | 13.94 | **1.51** | 1.63 |
| 8 | +25 % | 13.94 | 17.10 | **1.63** |
| 38 | none | 2.62 | 0.62 | 0.62 |
| 38 | +25 % | 2.61 | 1.58 | **0.62** |

- That W2 gives the same error at every offset is built in. What we measured is the price: about 0.01 points at 15 points.
- With 8 points W2 **fails its own rule**, which was written down first ([offset/PLAN.md](offset/PLAN.md)). Curve error goes from 1.51 to 1.63 % and adhesion error from 0.71 to 0.90 %.
- Our example file is safe: its saved force already has the offset removed ([offset/audit_sbs.txt](offset/audit_sbs.txt)). The 12 Bruker maps still contain it ([offset/audit_bruker.txt](offset/audit_bruker.txt)).
- Six versions were compared on the same rows, so the W2 numbers are slightly optimistic. They are in [results/offset.json](results/offset.json).

```sh
uv run --python 3.12 --with-requirements requirements.txt offset/run_offset.py 15    # about 90 seconds
uv run --python 3.12 --with-requirements requirements.txt offset/ana_offset.py 15
```

## Second dataset

Twelve Bruker PeakForce maps of another polymer film, with other probes. Data: Haartsen et al., [4TU.ResearchData](https://data.4tu.nl/datasets/9d5817d4-b63f-42e9-a97b-678285d6f56d), CC BY-NC-SA 4.0. The data is not included here.

```sh
uv run second_dataset/reproduce.py --download
```

This fetches 880 MB from 4TU and tests one development map. Straight lines against the simpler learned version with even points, 26 of 255 points, curve error averaged over maps:

| Training | 9 development maps | 3 final maps | Maps won |
|---|---:|---:|---:|
| 50 full curves from the new map | 0.14 of the straight-line error (7.0 times smaller) | 0.18 (5.5 times smaller) | 12 of 12 |
| Only older maps, no new curves | 0.91 | 0.93 | 9 of 12 |

Without new curves, adhesion is worse than straight lines on 6 of 12 maps. A warning signal caught 94 % of the failures but also raised a false alarm in 60 % of the good cases (93 % and 70 % on the final maps).

## Third dataset

Force volume maps of polymer blends. Data: Wagner et al., [Zenodo 15326266](https://zenodo.org/records/15326266), CC BY-NC-ND 4.0. We publish numbers only. The data and pictures of it are not included.

The plan ([third_dataset/PLAN2.md](third_dataset/PLAN2.md)) was fixed before any error was computed, and the files were scored once. Seven files were scored. They show 4 independent areas plus one area that we had already used for development (FigS5). The method learned from 50 full curves of each map first. The planned main method is the **simpler version** (one Gaussian, even points).

**The result is mixed:**

| Points | Planned rule: better than straight lines on curve and adhesion error, on all 4 areas |
|---|---|
| 13 and 26 points (a separate, second test in the plan) | **passed** |
| 5, 10 and 25 % of the points (the main claim of the plan) | **failed**, mostly on adhesion |

At 13 and 26 points the curve error was 0.14 to 0.52 of the straight-line error. On PS-LDPE (Fig4) with 25 % of the points, straight lines were better: 2.4 times lower curve error.

Median curve error in %:

| Area | Points | Straight lines | Simpler version | Final method (exploratory) | W2 (exploratory) |
|---|---:|---:|---:|---:|---:|
| Fig4, PS-LDPE, two files | 13 of 1024 | 15.7 / 15.6 | 2.24 / 2.23 | 1.79 / 1.90 | 1.85 / 1.93 |
| | 26 | 9.5 / 9.5 | 1.82 / 1.80 | 1.51 / 1.59 | 1.56 / 1.55 |
| | 256 (25 %) | **0.36 / 0.37** | 0.89 / 0.90 | not run | not run |
| Fig2, PS-b-PMMA, two files | 13 of 128 | 8.2 / 8.7 | 2.15 / 2.01 | 0.22 / 0.18 | 0.22 / 0.17 |
| | 26 | 5.1 / 5.0 | 1.02 / 1.04 | 0.14 / 0.11 | 0.14 / 0.10 |
| Fig1, dPS-b-PMMA | 13 of 1024 | 4.9 | 2.27 | 0.35 | 0.32 |
| | 26 | 4.0 | 1.76 | 0.17 | 0.17 |
| Fig5, dPS-b-PMMA | 13 of 512 | 6.5 | 2.81 | 0.52 | 0.49 |
| | 26 | 4.6 | 2.11 | 0.18 | 0.16 |
| FigS5, PS-LDPE, **not independent** | 13 of 512 | 15.4 | 2.60 | 1.46 | 1.43 |
| | 26 | 5.4 | 2.52 | 0.86 | 0.81 |

- The last two columns are **exploratory**: no pass rule was set for them, and they use one draw of the 50 curves instead of five. On Fig4 with 51 points both have a worse adhesion error than straight lines.
- The 4 areas come from one research group and 3 probes. Points were removed in software.
- All numbers: [results/third_dataset.json](results/third_dataset.json) and [third_dataset/final3.txt](third_dataset/final3.txt) (GW is the simpler version, A1 the final method, T2 a fitted mean curve).

To try it, download the `.spm` files from Zenodo into `third_dataset/data/` (or set `AFM114_THIRD`), then score the development file:

```sh
uv run --python 3.12 --with-requirements requirements.txt third_dataset/score3.py 00031
```

## Files

| Path | What it is |
|---|---|
| `reproduce.py` | the one command |
| `a/` | the final method, unchanged since the final run |
| `b/` | the other model with even points, also unchanged |
| `common/` | data reader and scorer |
| `final/` | the one-time final check and its saved output. `check.py` refuses to run twice |
| `new_material/` | stress tests of the simpler version: new material, shifts, offsets, noise; `final_method_test.py` and `PLAN_FINAL_METHOD.md`: the extra test of the final method after the final result |
| `measurements/` | peak, adhesion, stiffness and data size |
| `second_dataset/` | reader and tests for the Bruker maps. Only the folder paths were changed after the final run |
| `offset/` | constant offset and time shift tests, with plan and saved output |
| `third_dataset/` | reader, scorer, plan and saved output for the Zenodo maps. `frozen3.txt` has the checksums from before scoring. Only folder paths were changed after that |
| `ladder/` | baseline ladder on the development rows (`ladder.py`), `collect_ladder.py` builds `results/ladder.json` |
| `datasize/` | data size with calibration curves and model (`datasize.py`, `model_bytes.py`, saved json and text) |
| `test_ladder_datasize.py` | rebuilds the ladder, the data-size totals and the numbers in this README from the saved rows and files |
| `results/` | every number used in the paper and video. `collect.py` and `examples.py` show how they were made, `ladder_rows.csv.gz` has the 7,000 development curves for every step of the ladder |
