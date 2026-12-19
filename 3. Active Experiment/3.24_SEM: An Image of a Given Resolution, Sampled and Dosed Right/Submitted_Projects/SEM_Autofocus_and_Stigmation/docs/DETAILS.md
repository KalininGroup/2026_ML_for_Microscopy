# Details: profile entries, extension points, benchmark options

Moved here from the README. Back to the [README](../README.md).

## Profile entries

A **profile** is one YAML file that holds every tool-specific number the controller needs. Origin: **real tool** = the GeminiSEM 500 calibration file shipped with the twin ([geminisem_500_calibration.yaml](../EDMORE/vendor/sem-twin/instruments/geminisem_500_calibration.yaml)); **calibrate** = measured from images with `sem_s1.calibrate`; **twin** = simulator value or readback; **set** = our choice (safety limit or tuned on seeds 0-69).

| Entry | Unit | Meaning | A: twin | B: real-tool |
|:--|:--|:--|:--|:--|
| `aperture_index` | - | `DP_APERTURE` index of the imaging aperture (0 = 20 µm) | set (from the real tool's aperture list) | inherited |
| `probe_current_A` | A | current range the final exposure may request (`AP_IPROBE`) | set: ≤ 30 nA | real tool: ≤ 8.67 nA (15 kV), 5.06 nA (5 kV) |
| `check_probe_size`, `max_probe_fraction` | -, - | read `AP_PROBE_SIZE` and back off the current if d50 > fraction × target | twin readback; set: 0.5 | off |
| `optics_source` | - | where α and the focus shift come from: `readback` or `table` | twin (`readback`) | calibrate (`table`) |
| `alpha_rad` | rad per kV | convergence angle α at the default current | twin | calibrate |
| `focus_shift_m` | m per (kV, A) | best-focus WD shift after a probe-current change | twin readback (Cs) | calibrate |
| `stig_matrix_um_per_pct` | µm per % | line-focus separation per % of `AP_STIG_X/Y` | twin | calibrate |
| `stig_verify_above_um` | µm | above this A1, one verification pair after the stigmator step | - | set: 0.4 |
| `reference_width_m` | m | field width = reference width / `AP_MAG` | real tool | inherited |
| `scan_dwell_s`, `scan_line_overhead_s` | s per scan rate | pixel dwell and line overhead for scan rates 0-15 | real tool | inherited |
| `focus_store`, `focus_width_px`, `focus_scan_rate` | px, px, - | image store and scan rate of the through-focus pairs | set | inherited |
| `max_wd_move_m`, `max_stig_step_pct` | m, % | safety limits on moves the controller makes on its own | set: 40 µm, 5 % | inherited |

Task settings (kV, d_target, CNR target, specimen contrast K, margins) are in [tasks_s1.yaml](../sem_s1/config/tasks_s1.yaml).

The controller talks to the microscope only through [scope.py](../sem_s1/scope.py): `Get`, `Set`, `Execute`, `Grab`. With `optics_source: table` it uses no twin-only readbacks.

## Extend it

Each concern lives in one module, so it can be replaced on its own:

| To change | Where | How |
|:--|:--|:--|
| microscope | `sem_s1/config/<tool>.yaml` | copy a profile (`extends:` inherits defaults), run `sem_s1.calibrate` |
| vendor API | [sem_s1/scope.py](../sem_s1/scope.py) | re-implement `get`, `set`, `scan_rate`, `grab` (Get, Set, Execute, Grab); the safety clamps stay |
| specimen or detector | [tasks_s1.yaml](../sem_s1/config/tasks_s1.yaml) | measure K (`cnr_per_sqrt_e`) once |
| task targets | [tasks_s1.yaml](../sem_s1/config/tasks_s1.yaml) | kV, d_target, store size, CNR target, margins |
| focus model | [sem_s1/analytical/model.py](../sem_s1/analytical/model.py) | e.g. add Cs/Cc or source-size terms |
| controller | `sem_s1/solvers/<name>.py` | `solve(twin, task_name, instrument=None, tasks=None)`; `sem_s1.bench <name>` finds it |

## Benchmark runner options

`python -m sem_s1.bench SOLVER TASKS SEEDS OUT.json [options]`. An existing `OUT.json` is resumed; it refuses to mix settings.

| Option | Example | Effect |
|:--|:--|:--|
| `--instrument` | `--instrument gemini500_real.yaml` | run with another instrument profile |
| `--set` | `--set pitch_factor=2.1 --set guard.max_focus_jump_um=0` | change one task setting (ablations) |
| `--jobs` | `--jobs 12` | parallel worker processes |

`time_s` in the output is simulated instrument time; `wall_s` is computer time.

Other commands:

```sh
python -m sem_s1.report export my_runs/heldout.json my_runs/twin.csv     # JSON -> CSV as in results/
python -m sem_s1.report summary results/rose_adaptive_twin.csv            # tuning and held-out rows
python -m sem_s1.report figures results docs/figures                      # margin histograms, time vs score
python docs/results_table.py                                              # the README results table
python docs/figures/make_measurement_map.py                               # docs/figures/measurement_map.png
```

## Earlier controllers

| Controller | Seeds | Passed | Mean score | Mean time | Images | Worst d50/target | Worst CNR |
|:--|:--|--:|--:|--:|--:|--:|--:|
| `analytical_rose` (first controller, baseline) | 0-49 (tuning) | 143/150 | 0.92790 | 1.641 s | 7.09 | 1.690 | 5.87 |
| `rose_speed` (fixed exposure table) | 70-199 | 390/390 | 0.98143 | 1.136 s | 5.58 | 0.925 | 5.49 |
| `rose_adaptive`, profile A | 70-199 | 390/390 | 0.98142 | 1.137 s | 5.59 | 0.922 | 5.58 |
| `rose_adaptive`, profile B | 70-199 | 390/390 | 0.96733 | 2.029 s | 6.63 | 0.466 | 5.59 |

`rose_adaptive` matches the speed of the hand-tuned `rose_speed` table, but derives the exposure from the dose rule and the profile instead of looking it up, so the same code runs under profile B's current limits. Source: `python -m sem_s1.report summary results/*.csv`.

![Mean score against mean simulated time for every controller (all seeds each was run on); the grey line is the score if every run passes.](figures/time_vs_score.png)

![Profile B, held-out seeds 70-199: margin of every run to the resolution limit (left) and the CNR limit (right).](figures/margins_rose_adaptive_real.png)
