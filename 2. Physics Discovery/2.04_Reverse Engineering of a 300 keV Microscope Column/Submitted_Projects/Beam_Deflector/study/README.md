# Microscope geometry reconstruction · Challenge 2.4

**The Level 3 entry point is [study/solve.py](solve.py).** Run the commands on this page from `study/`. If you are at the repository root, start with `cd study` or use the [repository run guide](../START-HERE.md). The `legacy/` directory contains dependencies of this launcher.

From 102 camera images, the solver estimates 52 properties of a simulated electron microscope. On 63 public practice instruments, adding spot width and recalibrating the fit lowered the gun deflector’s mean absolute axial error by **23%**, from **582 to 448 µm** compared with displacement regression.

## What changed on 63 public practice columns?

All eight methods shared the same measurements, billed at 51 full acquisition units per instrument. The [recovery record](evidence/recovery/METHODS.md) documents the screened practice set and a supervisory interruption. All 63 completed predictions survived and were sealed together before grading.

| Calibration | Mean absolute axial error | Mean score |
|---|---:|---:|
| Original fit | 1.503 mm | 0.955803 |
| Displacement regression | 0.582 mm | 0.963000 |
| Displacement and spot size, no extra gun-current likelihood | 0.452 mm | 0.963982 |
| **Full correction** | **0.448 mm** | **0.964122** |

The full method reduced mean error by **0.134 mm** versus displacement regression, with a descriptive 95% paired range of 0.079 to 0.196 mm. Its score gained +0.001121 [0.000658, 0.001669] over that control. The closest alternative was nearly tied. The score difference for the extra gun-current likelihood was +0.000140 [−0.000027, +0.000297]. Currents still enter the upstream fit for all methods.

**Precision needs a separate check.** Intervals spanning ±2 standard deviations covered 54/63 axial positions (85.7%). No position interval reached a half-width of 200 µm or less. All 52 intervals covered their targets together on 26/63 instruments. Across all properties, the correction removed four false precision claims and introduced one relative to displacement regression. A false claim here means the interval half-width fits within one tenth of the prior standard deviation but the actual error exceeds that tolerance. The full method passed the incremental test and failed the [stricter comparison](science/CONFIRMATION.md).

The [class audit](evidence/identifiability/README.md) found that 2,193 of 3,276 labels agreed with the reference, versus 2,194 for displacement alone. Of 315 entries marked unresolved in the reference, the full fit labeled 251 well identified, 63 coarse and one unresolved. The original solver labeled 251 well identified, one coarse and 63 unresolved. The [nominal reference used 87 settings](CHALLENGE.md). The 102-image fit also used normalized current, so the change in labels cannot establish better identifiability.

[Research notebook](geometry.ipynb) · [Synthetic learning example](learning/README.md) · [Matched comparisons](evidence/recovery/assessment/contrasts.csv) · [Science and controls](science/README.md) · [Input contract](INPUTS.md) · [Software record](SOFTWARE.md)

[Results overview](RESULTS.html) · [Official task](CHALLENGE.md) · [Prior work](PRIOR-WORK.md) · [Independent verification](VERIFICATION.md) · [Attribution](ATTRIBUTION.md) · [Reproducibility and provenance](RELEASE.md)

## Choose the path for your question

| Question | Start here | What you get |
|---|---|---|
| What did the comparisons show? | Open [geometry.ipynb](geometry.ipynb) with its saved outputs. | Check the practice tables, the cost of expressing confidence, and a case where the correction fails. |
| Does the software work here? | Run `python -IBS verify.py --quick` in this directory. | A standard-library integrity and geometry check, including a mock final accounting test. No device, server, hidden labels or external package required. |
| Can I compare two fits on one record? | Run [demo.py](demo.py) with the numerical environment below. | A manufactured example or two fits on compatible simulation summaries. No acquisition or server charge. |
| Is the official solver ready to launch? | Use the [Level 3 instructions](#level-3-simulator) and the independent receipt check. | Live simulator work requires a fresh, authorized local service and the pinned upstream dependencies. The offline examples incur no meter charge. |

## Offline examples

For a direct installation from a trusted Python package index, use [the quick start](START-HERE.md). The following alternative is for an offline wheel directory. For the simulator, the equivalent index install is `python -m pip install -r requirements-solver.txt`.

Use CPython 3.12.12 with assertions enabled. Point `WHEELHOUSE` at a directory of local wheels for your Python version, operating system and processor. A reviewer may prepare those wheels separately from the relevant pinned requirements on a trusted connected machine. Use an existing matching environment if already available. The wheels and external simulator checkouts are not distributed here.

```sh
python3.12 -m venv ../geometry-env
. ../geometry-env/bin/activate
python -m pip install --no-index --find-links "${WHEELHOUSE:?}" -r requirements-notebook.txt
python -m pip check
python -IB verify.py
python -IBS evidence/recovery/verify.py
python -IBS tests/test_saved.py
python -IB run_notebook.py
```

The separate learning example uses invented data to demonstrate how the view-specific regressions are fitted. It cannot recreate the trained coefficients, the inverse solver or the width calibration. The [notebook lock](requirements-notebook.txt) includes the [four numerical packages](requirements.txt) needed for the demo. For numerical work without Jupyter, install only the latter. The locks document the tested Apple silicon environment. Other platforms require compatible packages. The headless notebook command uses a private local IPC kernel and a temporary directory. It does not update the saved outputs. To work interactively, select the same Python environment as the notebook kernel and start in this directory. Do not enable Python optimization. The first numerical run compiles optical kernels and may take tens of seconds.

```sh
python -IB demo.py --output ../example-fit.json
python -IB demo.py --input examples/measurement-template.json --output ../record-fit.json
python -IB verify.py --roundtrip
```

The first command manufactures a case and computes both fits from analytical summaries. The correction **makes this example worse**. The second reads exactly that kind of record through the external interface and suppresses the reference and scoring output. The third compares the two routes numerically, checks malformed-input refusal, and independently recalculates all classes and scores. Use fresh destination names outside this folder. To analyze a new compatible simulation record, replace the entire frame series in a copy of the [template](examples/measurement-template.json). Follow the [units, eligibility and completeness rules](INPUTS.md). This interface does not accept raw detector images, experimental columns or reference labels.

Two further calculations require only the Python standard library.

```sh
python -IBS observability.py examples/four.json
python -IBS observability.py examples/registered_fine.json
python -IBS positions.py examples/positions.csv --planned 3 --limit-um 10 --confirmed-grid
```

For these two idealized files, “height” means the axial position of the gun deflector measured from the source. Compare them with the [optical-path illustration](science/figures/optical_path.png) to see how an extra independent measurement can break ambiguity in a simplified model. That measurement is unavailable to the competition solver. The third checks saved detector positions on one calibrated grid and includes a missed return. Never use fitted geometry alone to certify return accuracy. A valid “withhold” decision is a substantive result.

## Level 3 simulator

The “Not metered” note in the launcher and its help predates the [engineering check on one repeated public fixture](SOFTWARE.md). That check covered four software paths. The [63-instrument calibration comparison](science/CONFIRMATION.md) was a separate study. Neither used hidden instruments.

For an authorized challenge run, use [the pinned solver dependencies](requirements-solver.txt) in a separate Python 3.12.12 environment. Supply the two complete trusted upstream trees, [MLM3](https://github.com/christophys/MLM3_Challenges/tree/a0e4aeb06f9b2c3afc5e7696eb58410f3ee73bab) and [EDMORE](https://github.com/ben-mengz/EDMORE/tree/324595b30937f25ed0a83df09bc4f7fa627252bd). Keep the kit outside those trees to avoid import shadowing. Export `MLM3` and `EDMORE` as absolute paths to the two checkout roots. Do not point them at a subpackage. The static check reads only selected files and installed package versions. The commands below use a local wheel directory in `WHEELHOUSE`. To install from a package index, use the [repository setup](../START-HERE.md#run-the-level-3-solver).

```sh
python3.12 -m venv ../geometry-solver-env
. ../geometry-solver-env/bin/activate
python -m pip install --no-index --find-links "${WHEELHOUSE:?}" -r requirements-solver.txt
python -m pip check
python -IB upstream_check.py
python -IBS solve.py --help
```

Only the following invocation uses the simulator. It is the [organizer’s command form](https://github.com/christophys/MLM3_Challenges/blob/a0e4aeb06f9b2c3afc5e7696eb58410f3ee73bab/titan_column_L3/README.md#submission-and-scoring). Use the actual team string, supplied identifier, authorized fresh local HTTP origin and an unused absolute JSON path in an existing directory supporting hard links and atomic replacement. Capture the actual exit status immediately. Public practice identifiers are restricted to 0–999. Organizers control the separate evaluation runs.

```sh
if python -IB solve.py --level L3 --seed "${SEED:?}" --url "${SIMULATOR_ORIGIN:?}" --out "${NEW_OUTPUT:?}" --team "${TEAM:?}"; then
    solver_exit=0
else
    solver_exit=$?
fi
```

The result has one value and positive marginal standard deviation per parameter. The class uses that SD divided by the published prior SD. A ratio below .10 is well constrained, from .10 to below .50 is coarse, and at least .50 is unresolved. Each property contributes 60% normalized accuracy and 40% interval quality. The official task averages over 52 properties on each of three hidden columns. The organizer separately reviews the identifiability map. Full acquisition units break score ties.

### Before trusting the file

1. A nonzero exit invalidates the result. A saved fit can survive an accounting error. Preserve that file for diagnosis only. A recoverable optional correction error can leave the earlier fitted result with exit zero. Read stderr to distinguish these outcomes.
2. Verify the independent final server record. The solver can remember that it saw a previous charge, so its status text alone cannot establish that the final server reply contained one. A complete schedule has 102 bin-four images at 130 µs, each billed at half a full unit. In the **server** record, `acquisitions` counts images and `budget_used` counts units. In the **solver** file, `images` counts images and `acquisitions` counts units.
3. If an independent final server information response was saved, check it locally. Otherwise leave final accounting unconfirmed. Use the exit value from the same run, never a hard-coded replacement.

```sh
python -IBS receipt.py "${NEW_OUTPUT:?}" "${FINAL_INFO:?}" --exit-status "${solver_exit:?}" --team "${TEAM:?}" --seed "${SEED:?}"
```

[receipt.py](receipt.py) checks structure, labels, charge and basic timing consistency. It cannot authenticate the supplied files or validate calibration accuracy. The launcher’s historical team default and source attribution remain intact. Always pass `--team`. See the [third-party notices and contributions](ATTRIBUTION.md).
