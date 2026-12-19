# Replay a cooling decision

**When can a second AFM scan start?** Study 16C compares the scan after a heating history with a cold-start scan at the same 16,384 pixel times. The limit is **1 nm in XYZ displacement** at every pixel, for the selected whole-second wait and all longer waits. The first pixel comes 96.0041015625 s into the next 256 s cycle. This is a simulated comparison for one subsequent scan.

From the repository root in the numerical environment (CPython 3.12, NumPy 2.3.5 and SciPy 1.17.0), run

```sh
python -IB cooling/demo.py
```

The default is the first assessment record. The [saved decisions](study/test-waits.csv) and [evaluation](study/test-audit.csv) for index **2560** give the following timeline, measured from the end of its heater program.

| Wait | Interpretation |
|---:|---|
| 319 s | The actual simulated apparatus passes from here onward. Only the evaluator knows that apparatus. |
| 329 s | Another permitted set of mechanical coefficients produces more than **1.003613 nm** at one pixel. The same temperatures cannot rule this case out. |
| 330 s | The observer passes. The evaluator independently bounds all allowed mechanics by **0.996083 nm** from this wait onward. |
| 339 s | HF, the earlier heater-and-four-probe rule, passes. The observer saves **9 s** in this example. |

The bound in the 330 s row comes from the evaluator. The command-line output also gives the observer's own bound at release. The two values need not be identical.

## Choose a record or check the complete archive

```sh
python -IB cooling/demo.py --index 2560 --index 6656
python -IB cooling/demo.py --row 0 --json
python -IB cooling/demo.py --all
```

Use `--index` for the archived IDs 2560–6655 (4,096 main histories) and 6656–7167 (512 shifted heaters). Alternatively, `--row` counts from zero across both panels. Repeat a selector to compare several records. The full check reconstructs each history, prints progress to standard error and reports the two panels separately. Add `--json` for machine-readable output. Batch JSON contains summaries only.

| Saved panel | Observer mean wait | HF mean wait | Observer at mechanical floor |
|---|---:|---:|---:|
| [Main assessment](study/test-outcomes.csv) | 290.925 s | 303.774 s | 4,096 / 4,096 |
| [Shift diagnostic](study/shift-outcomes.csv) | 350.186 s | 361.961 s | 512 / 512 |

The shifted records also have a *separate* deterministic perturbation bounded by 1 mK. Giving both rules the same error allowance brings both mean waits to 365.045 s. The noiseless saving does not extend to this check.

## Which information does each calculation use?

1. The archive stores fixed simulated parameters and heater commands. [The replay](demo.py) reconstructs the exact sensor history from that record. It makes no random draws, fits no model and reads no instrument.
2. The decision receives only the nominal apparatus and uncertainty box, completed heater command, four cold baselines and lagged 1 Hz thermometer readings. HF combines the command bound with four carried sensor bounds. The [observer](guard16.py) also bounds slow thermal modes and a common decay rate. The replay checks both candidate decisions a second time with readings truncated at each rule's own stopping time.
3. The evaluator uses hidden thermal information to compute the [mechanical floor](floor16.py), the earliest wait safe for every allowed load matrix. At one second earlier the printed six groups of XYZ signs specify one violating matrix, `A + 0.05 × abs(A) × signs`, with elementwise multiplication. Pixel row and column start at zero. The actual simulated mechanics give a separate, potentially earlier passing time.
4. The replay checks uncapped integer waits, the preceding witness, the all-later bound and archived peak errors. It verifies the [completion digest](study/complete.sha256) and its nested records. A nonzero exit means the replay did not verify. Keep the original directory layout and file bytes, use a fresh Python process and leave assertions enabled. Do not run the historical study launchers.

The [study assumptions](cool16.md) include a shared thermal clock within 5% of nominal, fixed source and mechanical coefficients within their 5% bounds, cold equilibrium, correct sensor lag and an unchanged coordinate frame. The numerical certificate concerns the supplied model. Equality with the evaluator's floor on these records offers no universal or hardware guarantee.
