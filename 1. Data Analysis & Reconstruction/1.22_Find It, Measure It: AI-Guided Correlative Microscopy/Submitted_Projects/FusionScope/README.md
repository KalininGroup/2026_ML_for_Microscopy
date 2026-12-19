# Find It, Measure It

**AI-guided correlative microscopy with Quantum Design FusionScope**  
Surya Prakash Reddy Mandalreddy · 2026 ML for Microscopy · [Challenge 1.22](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/main/1.%20Data%20Analysis%20%26%20Reconstruction/1.22_Find%20It%2C%20Measure%20It%3A%20AI-Guided%20Correlative%20Microscopy/1.22_README.md)

Where should a microscopist spend the next 20 minutes? This workflow locates features in electron microscope surveys, estimates surface height from four backscatter detectors, and uses elemental and AFM measurements to test what caused the contrast. It ranks follow-up scans under a time budget.

**[Read the full report](REPORT.md) · [View the executed notebook](notebooks/FusionScope_pit_and_mechanics.ipynb) · [Inspect the proposed measurements](results/recommendations/recommendations.csv)**

The figures and tables are available directly on GitHub. No installation or dataset download is needed to review them.

![Brass feature tracked from the electron survey through height and elemental measurements](results/brass/00_roi_walkthrough.png)

## Review the four challenge tasks

| Task | Result | Evidence |
|---|---|---|
| Explain contrast | The brass pit shows relief and an oxygen-associated signal. The Cu contrast depends on where the phase boundary falls. | [Composition controls](results/brass_pit/B04_composition_maps_and_controls.png) · [Registration test](results/brass_pit/B09_registration_perturbations.png) |
| Predict geometry | On held-out brass pixels, the calibrated reconstruction had 14.0 nm height RMSE versus 15.9 nm for the saved instrument reconstruction under the same levelling procedure. | [Height comparison](results/brass/03_task2_bsd_vs_afm.png) · [Hold-out masks](results/brass/03b_task2_holdout_masks.png) |
| Rank measurements | In the original brass replay, the GP planner found 6.2 reference targets per simulated hour, SE ranking 5.3 and grid scanning 3.3. The GP advantage over SE ranking was inconclusive over the full budget. | [Planning curves](results/brass/05_task3_planning.png) · [Ranked windows and costs](results/brass/summary.json) |
| Transfer across samples | All 51 fine-field polymer domains had lower FIRE stiffness signals than their surroundings. Wire filament masks reached 0.916 pixel Dice against the Nb map and bundle matching reached 0.724 object F1. | [Polymer maps](results/polymer_mech/P01_relative_maps.png) · [Wire detail](results/wire/wire_60um.png) · [Wire overview](results/wire/wire_700um.png) |

## Interpretation notes

- The scripts use preset scientific questions. A rule-based parser records the query and each sample script defines its own target criteria. Planning results come from retrospective simulations with previously acquired maps. Reference labels and simulated confirmations are for evaluation only.
- The original planner uses a pit-anchored EDS alignment. The dedicated chemistry study excludes the pit during alignment. An alternative replay under that alignment yielded 5.70 GP, 4.97 SE and 3.00 grid targets per simulated hour. [Compare both replays](validation/README.md).
- The pit composition is compatible with α brass. Equivalence, selective Zn loss and oxide identity remain unresolved. The polymer analysis supports relative mechanical contrast. Calibration uncertainty prevents an absolute Young’s modulus claim.
- The R01 simulation scales noise with pixel spacing. Its original curve should be interpreted as a fixed-time scenario. [A fixed-dwell sensitivity check](validation/README.md) shows a different trend.

## Repository layout

| Path | Contents |
|---|---|
| [fsw/](fsw/) | Shared loaders, registration, BSD reconstruction, EDS fits, AFM mechanics, feature detection, statistics and planning |
| [run_all.py](run_all.py) | Entry point for the three sample pipelines and follow-up analyses |
| [scripts/](scripts/) | Archive extraction, landmark validation and notebook generation |
| [notebooks/](notebooks/) | Executed brass chemistry and polymer mechanics study |
| [results/](results/) | Derived figures, numerical summaries, measurement plans and validation tables by sample |
| [validation/](validation/) | Additional registration and noise sensitivity results |

## Reproduce the analysis

Use Python 3.10 from the repository root. The tested environment used Python 3.10.9 on Windows. Activate a virtual environment before installing the pinned dependencies.

```sh
python -m venv .venv
# PowerShell
.venv\Scripts\Activate.ps1
# On macOS or Linux use source .venv/bin/activate instead
python -m pip install -r requirements.txt
```

### Prepare the organizer data

Get the [official challenge packages](https://www.dropbox.com/scl/fo/6orwbrak4x9rzu7ra9oow/AO_6vu6x-vV7Pq35u73GOyw?rlkey=rp8pf744c1x9i0fmv44z8eymk&st=3j72kxb2&dl=0). Raw data, native experiments and generated array caches are excluded from Git.

For the combined archive containing the three sample ZIPs, pass its path to the extraction script.

```sh
python scripts/extract_data.py "path/to/Hackathon 3 - Quantum Design Challenge.zip"
```

For individually downloaded packages, unpack their contents into the following layout, dropping the long outer folder from each package. The default root is `data/` beside `run_all.py`. For an existing extraction, set `FS122_DATA` to its absolute root before running the scripts or starting Jupyter. A short root avoids Windows path-length problems.

```text
data/
├── brass/data/Brass/
├── polymer/data/Polymer/
├── wire/data/Superconducting_Wire/
└── native/Hackathon 7.0.fsexp     (optional, copy separately from the polymer package)
```

### Run the workflow

```sh
python run_all.py
```

Allow roughly 25 minutes on a laptop CPU. The scripts write into `results/`. Brass runs first because the polymer transfer test reads the fitted brass slope model. The optional external `sem2surface` baseline is skipped if unavailable.

The open exports support the three sample workflows and the brass pit study. With the native polymer file present, the runner also regenerates the mechanics study and follow-up recommendations. Otherwise it keeps those published outputs unchanged.

After a full run, use the following commands to rescore the supplied human landmarks and execute the notebook checks. The notebook requires the native polymer file and locally generated caches even with `--no-rerun`.

```sh
python scripts/blind_landmarks.py score
python scripts/build_notebook.py --no-rerun
```

The original dataset and challenge were provided by Quantum Design USA through the Kalinin Group hackathon. See the [report](REPORT.md) for methods, literature references, assumptions and limitations.

