# Run the Geometry project

Start each route in a fresh POSIX shell at the [repository root](README.md). Only the last route uses the simulator. The numerical environments were [tested on Apple silicon](study/VERIFICATION.md). Already inside `study/`? Use the [study guide](study/START-HERE.md).

## Check the saved comparison

Use CPython 3.12 with assertions enabled. These checks use only the standard library and the files in this repository.

~~~sh
python3.12 -IBS verify_results.py
~~~

Expect **134.050 µm** less mean absolute axial error (23.03%), position coverage of **55/63 → 54/63** and a mean score of **0.963000 → 0.964122**. The output also lists the original and updated classifications of the 315 entries the nominal reference called unresolved.

The [first check](verify_results.py) uses the [archived checker](study/science/check63.py) to verify the nine aggregate files and their arithmetic. It then reads the [property table](study/evidence/recovery/assessment/properties.csv) to reproduce the comparison.

- Filter `arm` to `full` or `distance`. Each group has 52 rows. For `gun_deflector.z_mm`, multiply `mae_native` by 1,000 to convert millimeters to micrometers. The difference of the two means equals the paired mean reduction because both fits used the same 63 instruments. The `covered` column counts positions within ±2 reported standard deviations.
- Average 0.6 × `accuracy` + 0.4 × `interval` across all 52 rows for each fit. The [Level 3 scoring code](study/offline/score.py) defines the two components. The checker starts from the stored component averages.
- For the five properties with a [reference SD at least half the prior SD](study/evidence/identifiability/released/margins.csv), add each fit’s class counts. This gives 315 entries. Compare with the [reference table](study/evidence/identifiability/released/ref_matrix.csv).

**The 79–196 µm interval comes from the archive.** The [resampling protocol](study/evidence/recovery/METHODS.md#scoring-and-uncertainty) used 100,000 draws of 63 whole instruments with replacement, keeping the methods paired, and took the 2.5th and 97.5th percentiles. The seed was 196262316241. The package lacks individual paired errors, so the checker displays the [recorded endpoints](study/evidence/recovery/assessment/contrasts.csv) and cannot regenerate them.

For separate detailed checks of the 416 property rows, 56 contrasts, two summaries of instrument triples and the [class audit](study/evidence/identifiability/README.md), run the following from the repository root.

~~~sh
python3.12 -IBS study/science/check63.py
python3.12 -IBS study/evidence/identifiability/check.py
~~~

## Run the optical example

The [saved notebook](study/geometry.ipynb) shows [section 1 on the matched comparison](study/geometry.ipynb#1-%C2%B7-Does-the-correction-improve-the-result-on-63-screened-practice-columns%3F) and [section 4 on a confidently wrong estimate](study/geometry.ipynb#4-%C2%B7-What-does-a-confidently-wrong-estimate-look-like%3F). If your viewer opens at the top, use those section numbers. To verify the stored outputs and both figures without installing a notebook environment, run this standard-library check with CPython 3.12.

~~~sh
python3.12 -IBS study/tests/test_saved.py
~~~

For the numerical example, use CPython 3.12.12 and the [four pinned dependencies](study/requirements.txt).

~~~sh
cd study
work="$(mktemp -d)"
python3.12 -m venv "${work:?}/env"
. "$work/env/bin/activate"
python -m pip install -r requirements.txt
python -m pip check
python -IB demo.py --output "$work/example-fit.json"
~~~

The [manufactured case](study/tests/detached.txt) uses 102 analytical summaries and makes zero camera calls. The baseline matches the constructed 337.700 mm position. The update returns 339.530 mm and its interval misses the target. The score falls from 0.979419 to 0.962669. This example shares equations with the inverse model and illustrates a failure. For your own simulated summaries, follow the [input contract](study/INPUTS.md). The separate [learning example](study/learning/README.md) uses invented data.

To run all nine notebook cells, stay in the same environment and install the [notebook requirements](study/requirements-notebook.txt). The runner leaves the stored outputs unchanged.

~~~sh
python -m pip install -r requirements-notebook.txt
python -m pip check
python -IB run_notebook.py
~~~

## Run the Level 3 solver

The [official Challenge 2.4 brief](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/1f534a229ef7a149782220b2094428c85e434ff6/2.%20Physics%20Discovery/2.4_Reverse%20Engineering%20of%20a%20300%20keV%20Microscope%20Column/2.4_README.md) and [Level 3 interface and scoring requirements](https://github.com/christophys/MLM3_Challenges/blob/a0e4aeb06f9b2c3afc5e7696eb58410f3ee73bab/titan_column_L3/README.md#submission-and-scoring) describe the organizer-run evaluation. The [launcher](study/solve.py) returns one JSON record per instrument with 52 estimates, their positive standard deviations, identifiability labels and acquisition accounting. The published limits are 5,400 seconds and 3,000 full acquisition units per instrument. The organizer averages three hidden instrument scores. The 63-instrument practice comparison gives no hidden result.

Use CPython **3.12.12** and [requirements-solver.txt](study/requirements-solver.txt). Export `MLM3` and `EDMORE` as absolute paths to separate, complete checkout roots at [MLM3 a0e4aeb](https://github.com/christophys/MLM3_Challenges/tree/a0e4aeb06f9b2c3afc5e7696eb58410f3ee73bab) and [EDMORE 324595b](https://github.com/ben-mengz/EDMORE/tree/324595b30937f25ed0a83df09bc4f7fa627252bd). Keep this repository outside both trees. The [preflight](study/upstream_check.py) checks selected files and dependencies without contacting a simulator.

~~~sh
cd study
work="$(mktemp -d)"
python3.12 -m venv "${work:?}/env"
. "$work/env/bin/activate"
python -m pip install -r requirements-solver.txt
python -m pip check
python -IB upstream_check.py
python -IBS solve.py --help
~~~

**Why does the help say “Not metered”?** That December 16, 2026 source comment predates a [later engineering check](study/SOFTWARE.md#which-software-was-checked) of this exact launcher on one repeated public Level 3 fixture. The four runs exercised normal operation, fallback and accounting errors. The [63-instrument study](study/evidence/recovery/README.md) evaluated calibration separately. Neither tested hidden cases.

**Only this step uses the meter.** After a successful preflight, set `SIMULATOR_ORIGIN` to the HTTP origin of a fresh authorized local simulator, `SEED` to its public practice identifier (0–999) and `TEAM` to your team name. Use an unused absolute JSON path on a filesystem supporting hard links and atomic replacement. Follow the [Level 3 instructions](study/README.md#level-3-simulator).

~~~sh
NEW_OUTPUT="${work:?}/level3.json"
if python -IB solve.py --level L3 --seed "${SEED:?}" --url "${SIMULATOR_ORIGIN:?}" \
    --out "$NEW_OUTPUT" --team "${TEAM:?}"; then
    solver_exit=0
else
    solver_exit=$?
fi
printf 'Solver exit %s\n' "$solver_exit"
~~~

A nonzero exit invalidates any surviving file. Check standard error for fallback messages even on success. Set `FINAL_INFO` to the independently saved final server information JSON from that run. Without this record the charge remains unconfirmed.

~~~sh
python -IBS receipt.py "$NEW_OUTPUT" "${FINAL_INFO:?}" \
    --exit-status "${solver_exit:?}" --team "$TEAM" --seed "$SEED"
~~~

The [receipt check](study/receipt.py) verifies structure and accounting for 52 properties, 102 images and 51 units. It cannot establish calibration accuracy.
