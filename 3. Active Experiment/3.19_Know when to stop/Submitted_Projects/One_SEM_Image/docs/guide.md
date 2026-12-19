# Replaying the measurements

For a single field, follow the [short example](../README.md#try-a-decision). For the numerical comparison, run the scorecard below. Both use the 48 challenge images and recorded model outputs. Neither needs a GPU, a download of the original archive or a network connection after installation.

## Set up

Start in the root of this repository with Python 3.11 or newer. We used Python 3.12. To keep installations separate, create a virtual environment with `python -m venv .venv`. Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell. Choose the installation for what you want to run.

| Task | Installation |
|---|---|
| One decision or the full scorecard | `python -m pip install -r requirements.txt` |
| Notebooks and the scorecard | `python -m pip install -r requirements-notebook.txt` |
| CPU tests, including small neural network tests | `python -m pip install -r requirements-dev.txt` |

The repository includes data for offline use. Download the whole project before running a notebook. Copying an individual notebook omits the images, predictions and scoring code.

## Rebuild the scorecard

```bash
python src/scale_reproduce.py --out work/benchmark
```

Choose a new directory each time. This command refits the two starter segmentation baselines, computes the training mean, repeats the organiser's acquisitions and random comparisons, and rebuilds the network measurements from saved predictions. It also refits the stopping thresholds from the training specimens, enumerates equally priced requests and scores the native-resolution and repeat experiments.

A successful run ends with `Matched 200 scorecard rows.` The reference [scorecard](../study/follow-up/official.csv) contains an overall row and three specimen rows for each of 50 methods and controls. These rows describe repeated comparisons of the same fields.

| Output in the chosen directory | What to inspect |
|---|---|
| `official.csv` | Coverage, two wrong-stop rates, area error, mask overlap and cost |
| `follow-up/starter-trace.csv` | One row per field, including the first decision, any second exposure and the final interval |
| `trace/report.json` | Ordered observations for all four stopping rules on each field |
| `starter-fitted/`, `starter-otsu/` | Per-field results for the starter controls |
| `starter-budgets/` | Comparisons as the budget and random seed change |
| `follow-up/readout/` | The same purchases applied to the separately trained 512 and 1,024 models |

For the official controls, compare the [published results](https://github.com/DL4EM/michack3-reliable-sem/blob/main/docs/baseline-results.md) with the archived [threshold](../study/starter-fitted/roi_results.csv) and [Otsu](../study/starter-otsu/roi_results.csv) records. We keep the original random seed of 17 and the two long BSE upgrades per specimen in the default comparison. The [exact allocation table](../study/starter-exact/exact.csv) and [additional seeds](../study/starter-budgets/random_seeds.csv) answer a separate question about sensitivity to random placement.

## Read the decision trace

```bash
python src/scale_sentinel_live.py --case starter --rule trained --out work/trained
python src/scale_sentinel_live.py --case starter --rule trained-selective --out work/selective
python src/scale_sentinel_live.py --case starter --rule trained-early --out work/early
python src/scale_sentinel_live.py --case starter --rule sentinel --out work/alert
```

- **trained** begins at 512, checks the range seen in training and disagreement with 256, and may switch to SE or combine BSE and SE. This is the main worked example.
- **trained-selective** also withholds if the training-derived error radius exceeds five points.
- **trained-early** checks before buying whether a second measurement could pass that radius cutoff. This can save a scan when the result would be withheld either way.
- **sentinel** is the separate exploratory alert. A 512 estimate at or below 5% or at or above 95% triggers a warning immediately. Otherwise the rule checks whether the 256 and 512 estimates differ by more than ten percentage points. A warning on BSE requests SE. Another warning on SE leads to withholding.

Each requested scan incurs its recorded dwell. With `--budget-us`, the total includes the initial short BSE exposure. In the **earlier 256 controller** in [Challenge_3_19](../notebooks/Challenge_3_19.ipynb), the cap applies only to extra exposures. Both charge the initial scan in the published cost. With `--blind` the command skips reference masks and scoring. Unaffordable second scans lead to withholding.

The [worked trace](../study/follow-up/starter-trace.csv) gives percentages. For example, on `AsCast_Detail_Nital`, the 512 and 256 readings of the same image are 58.86% and 63.72%. The first reading exceeds the training window. The rule pays for SE and reports 59.12% with an empirical interval of 56.07% to 62.16%. We calculate differences before rounding. The reference mask covers 62.05%.

## Interpret the scores

We use the [starter evaluation](../vendor/starter/docs/evaluation.md) on the compact benchmark. For each of three folds we exclude all views of one specimen from both training and calibration. The [additional training images](../study/data/extra_images.csv) belong only to the extended comparisons. They are further acquisitions of the training fields.

- **Measurement.** Foreground pixels divided by all 1,048,576 pixels in the registered crop give the predicted carbide fraction. We report the Mean Absolute Error (MAE) in percentage points on issued measurements. Intersection over Union (IoU) measures spatial overlap. The training-mean baseline has no mask.
- **Wrong stops.** An absolute error strictly greater than 5 pp is a miss. Only an issued miss counts as a wrong stop. `wrong_all` uses all attempts. `macro_wrong_issued` averages the defined specimen rates among reports, as in the official comparison. `wrong_issued` divides the pooled number of wrong reports by the pooled number issued. They can differ after withholding.
- **Coverage.** A withheld result incurs cost and reduces coverage. A specimen with no reports has undefined conditional error. We omit it from that conditional mean and keep it in the counts.
- **Cost.** The microscope proxy adds dwell over all acquired pixels, including discarded scans. `mean_us` gives mean dwell per pixel per attempt. Multiply by 1,048,576 to recover mean cost in microseconds per field. `total_cost_proxy` sums across the attempts. This proxy does not measure overhead, simultaneous detector collection or computation.
- **Repeated conditions.** The extra 121 observations share twelve reference masks. Where indicated, we average repeated settings within each field before comparing fields. The notebooks distinguish these means from direct counts of reports and misses.

The same three specimens informed earlier model development. Excluding every test view from a fit does not make the overall research design independent of this archive. We treat post hoc changes, including the exploratory alert, as hypotheses for new specimens.

## Run the notebooks

```bash
python -m jupyter lab notebooks/Start_here.ipynb
```

The first code cell contains imports and the controls for each notebook. In [Start here](../notebooks/Start_here.ipynb), switch to `METHOD = "alert"` and compare `EXAMPLE = "rescue"` with `EXAMPLE = "harm"`. These examples were selected after scoring. Change the budget to see what the rule does when it cannot buy another image. The benchmark tables retain their specified settings.

For a fresh kernel per notebook, run the commands below. Each writes a new executed copy. The `--full` option in the second command refits the original starter baselines.

```bash
python notebooks/check_tutorial.py --notebook Start_here --out work/start.ipynb
python notebooks/check_tutorial.py --notebook Challenge_3_19 --full --out work/acquisition.ipynb
python notebooks/check_tutorial.py --notebook Scale_decision --out work/scale.ipynb
```

The [scale notebook](../notebooks/Scale_decision.ipynb) contains the detailed experiments. Sections 1–4 cover input grids, 9–12 examine limits on recovery, 24–30 cover acquisition and calibration, and 32–35 compare original resolution, repeated training and fixed purchases.

## Explore a field

Open these HTML files locally in a browser. Each contains the data it displays. The pages illustrate distinct experiments, so the rules differ.

| Interactive page | Purpose |
|---|---|
| [One field](../explore/one-field.html) | Compare four measurements of one field. |
| [Field exercise](../explore/field-lab.html) | Make a purchase decision before seeing the answer. |
| [Operator replay](../explore/operator.html) | Try the earlier two-grid midpoint rule and its warnings. |
| [Image resolution](../explore/resolution.html) | Compare prediction grids, tiles and training resolutions. |
| [Nineteen scans](../explore/nineteen.html) | Compare fusion with SE alone after identical requests. |
| [A rescue](../explore/rescue.html) | Inspect when the second detector corrects a large error. |
| [Choosing a detector](../explore/detectors.html) | Assess detector weights at different voltages. |

## What is included

- [Study](../study/) contains the 48 compact crops, the shared masks, inventories, calibration errors, measured outcomes and controls. [Runs](../runs/) contains the predictions needed to repeat the comparisons. Some binary masks are bit-packed and some arrays are losslessly compressed. [The data reader](../src/prediction_data.py) handles both forms.
- [Source code](../src/) covers the experiments, replay and scoring. [Configuration files](../configs/) record the full training settings. [Tests](../tests/) include decision boundaries, hidden labels, paid image access, exact random controls and scientific calculations. Run `python -m pytest -q` after installing the development requirements.
- The [resolution archive](../study/scale-archive/) contains the [per-image confusion counts](../study/scale-archive/counts.csv.gz) behind the DINOv2 comparison and the seven tiling controls in Supplementary Material 2. The notebook uses the 9,288 DINOv2 measurements with matching training and prediction grids. The [interactive comparison](../explore/resolution.html) also shows other networks, grid changes and tiles. The [checksums](../study/scale-archive/pins.json) cover the included tables and the image inventory.
- The [two-page brief](../reports/brief.pdf) describes the decision rule and its limits. [Supplementary Material 1](../reports/supplementary-material-1-full-report.pdf) gives the full comparison and worked examples. [Supplementary Material 2](../reports/supplementary-material-2-resolution-and-detectors.pdf) covers resolution, tiling and detector choice.

For the saved direct-inference check, run `python src/scale_instrument_check.py --out work/direct`. It compares the outcomes and probability maps from two earlier weight-based runs of the exploratory alert. One had access to both short images and the other had only the images the first run paid for. The command checks those archived outputs without loading weights.

## Training data and models

The CPU replay starts with saved predictions. It refits the stopping rule from the training specimens’ predictions and reference masks. To train new networks, install the [GPU dependencies](../requirements-train.txt) in a separate environment and put the pretrained weights in `weights/` under the filenames in the [training configuration](../configs/train.json).

**Compact training.** The 48 registered crops and 12 binary masks are included. Run `python src/compact_data.py --out work/compact` to build the image stack, masks, inventory and specimen splits for [training](../src/fit.py). Use `--data work/compact --pools compact` with that trainer.

**Expanded training.** Extract the [HCCI dataset by Bachmann et al.](https://doi.org/10.5281/zenodo.21931379) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) into `data/HCCI_Dataset_FIN/` with its `Images`, `Masks` and `Metadata` directories. Run `python src/prepare.py --root data/HCCI_Dataset_FIN --dest work/expanded` to rebuild the 774-image stack. Use `--data work/expanded --pools expanded` with the trainer. The [extra image list](../study/data/extra_images.csv) identifies the additional acquisitions in each fold. Both preparations use the central 1,024 × 1,024 pixels and retain only the eutectic carbide class in each mask.

**Resolution and calibration.** All three commands below use the [ALOE model](../src/network.py) and require only `weights/aloe.safetensors` for initialisation. The [resolution trainer](../src/scale_fit.py) builds its own compact stack. It trains the held-out-specimen models at 128, 256 and 512 pixels per side and the single-specimen calibration models at 256. The [512 calibration trainer](../src/scale_inner.py) pairs each of nine fits with its 256 counterpart. For the [native-resolution comparison](../src/scale_native_fit.py), we retrained at 512 and 1,024 using the same images in the same order.

For these three trainers, set `CUDA_VISIBLE_DEVICES=0` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` before starting Python. The commands below use fresh directories. The two time limits apply separately and allow resuming with `--resume`.

```bash
python src/scale_fit.py --out work/scale --max-seconds 3600
python src/scale_inner.py --outer work/scale --out work/inner --max-seconds 3600
python src/scale_native_fit.py --base work/scale --out work/native
```

**How to read the run records.** The original records preserve image IDs, training schedules and checksums from each run. Some checksums refer to earlier script versions, experiment notes, fitted weights and intermediate files outside this distribution. The [resolution configuration](../configs/scale-v1.json) retains every experimental setting. Its checksum differs because the original file also linked to the study notes. Start new fits in `work/`. The CPU replay always reads the published predictions, including the [detector comparisons](../runs/scale-weights-v1/), even if you have trained new models.

The [starter](../vendor/starter/LICENSE) and [model code](../vendor/models/LICENSE) retain their respective MIT licence notices.
