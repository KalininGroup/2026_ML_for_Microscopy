# Track T morning report, 2026-12-16 08:35 (PC 3)

Status: Final; `t3_doubletip` added 2026-12-16 09:45 (it ended 09:20 after all 120,000 steps). Written by the track T session for the
users and the supervisor. Details and commands: [track T](track-t-transformer.md).

## In one paragraph
Two night runs finished. The dense tip model (`t2_dense1`) now estimates the tip shape well where the change is
visible: blunting, fracture and debris errors fall to about a third of the "do nothing" (nominal tip) error.
Double tips are still not learned (slightly worse than the nominal tip). The radius number the official metric uses
beats a constant 18 nm tip on `tune` but not on `tune_sparse`. A third run focused on double tips (`t3_doubletip`,
06:12 to 09:20) did not move the double-tip error; it improves the other classes and the radius slightly
(see the 09:45 addendum below).

## Night runs
| run | model | data | end | steps | best eval (step) |
|---|---|---|---|---|---|
| `t1_run1` | lobe parameters | sparse v1 | 02:37, 9 h budget | 147,093 | kernel error 2.62 nm, nominal 4.88 (125,000) |
| `t2_dense1` | dense kernel map | sparse v1 + v2 | 06:00, all steps | 200,000 | bounded error 2.21 nm, nominal 5.06 (195,000) |
| `t3_doubletip` | dense, from `t2_dense1` | v1 + v2, double tips 25 % -> 33 % | 09:20, all steps | 120,000 | bounded 2.11 nm, nominal 5.06 (100,000) |

## Fair evaluation (tune + tune_sparse v2, 14,400 windows; mean tip height error, nm; lower is better)
Windows where the change is visible in the newest stripe (> 0.3 nm). `results/track_t/t2_fair_eval_<run>.json`.

| windows (n) | nominal tip | `t1_run1` | `t2_dense1` | `t3_doubletip` |
|---|---|---|---|---|
| change visible (6,811) | 10.21 | 5.06 | 4.01 | **3.83** |
| change not visible (2,322) | 1.32 | 1.12 | 1.05 | **1.04** |
| tip unchanged (5,267) | 0 | 0.18 | 0.21 | 0.24 |

Change visible, per class (1 nm/px / 5 nm/px):

| class | nominal tip | `t1_run1` | `t2_dense1` | `t3_doubletip` |
|---|---|---|---|---|
| gradual blunting | 9.34 / 12.05 | 4.18 / 4.57 | 2.23 / 2.87 | **2.15 / 2.74** |
| abrupt fracture | 11.21 / 11.64 | 4.99 / 5.99 | 3.62 / 4.32 | **3.45 / 3.98** |
| double tip | **5.89 / 6.40** | 6.02 / 6.83 | 6.28 / 7.11 | 6.31 / 7.09 |
| debris pickup | 11.15 / 12.18 | 4.75 / 3.50 | 3.50 / 3.05 | **3.26 / 2.69** |

Evening comparison for scale: the lobe model at step 40,000 scored 6.87 nm on visible changes.

## Radius (the official 3.10 tip number) against track A's bar
Track A's bar: radius RMSE for blunting and fracture after the change, constant 18 nm tip: 9.93 (`tune`) / 11.54
(`tune_sparse`), per scan. Ours: per window (`results/track_t/t2_radius_rmse.py`), so indicative; the constant
18 nm tip on the same windows gives 9.88 / 9.47.

| model | tune | tune_sparse |
|---|---|---|
| constant 18 nm (same windows) | 9.88 | 9.47 |
| `t1_run1` | 12.37 | 17.29 |
| `t2_dense1` | **8.47** | 13.56 |
| `t3_doubletip` at 80,000 | 8.24 | 13.55 |
| `t3_doubletip` final (`best.pt`, 100,000) | **8.06** | 13.19 |

So: beaten on `tune`, not on `tune_sparse`. The dense map is good, but the radius comes from the separate apex head;
reading the radius from the dense map itself is the obvious next step (built 09:56: 6.52 / 8.38 with a fallback, see
[track T](track-t-transformer.md)).

## Open, in order (proposals)
1. ~~Fair evaluation and radius RMSE of the final `t3_doubletip`~~ Done 09:45: the double-tip row does not move.
2. Radius from the dense kernel (curvature at the apex) instead of the apex head; recheck against the 18 nm bar.
3. Official val score (detector) with the best dense model; call interval tuned on tune (every line is allowed).
4. Double tips: if `t3` does not help, the cause is probably identifiability or the data (only 70 % visible by
   the proxy), not the weight; options: a ghost-specific input (trace autocorrelation), more lines of context.
5. T3 package: compare with track A's per-segment Villarrubia (`copilot/detect/segment_tip.py`) on the same windows.

## Addendum 09:45: `t3_doubletip` final
- Ended 09:20 after all 120,000 steps (learning rate down to 0); `best.pt` = step 100,000, bounded error 2.11 nm
  (`t2_dense1`: 2.21). Fair evaluation: `results/track_t/t2_fair_eval_t3_doubletip.json`; figures redrawn
  (`t2_results_overview.png`, `t2_training_curves.png`).
- Double tips: 6.31 / 7.09 nm against 6.28 / 7.11 for `t2_dense1` and 5.89 / 6.40 for the nominal tip. One third
  more double tips in the mix changed nothing, so the weight was not the cause. Probable causes (not verified): the
  second apex cannot be told apart from the sample in one window, or the visibility proxy is too loose.
- Everything else gains a little: change visible 4.01 -> 3.83 nm; radius 8.47 -> 8.06 (`tune`), 13.56 -> 13.19
  (`tune_sparse`). Still not beating the constant 18 nm tip on `tune_sparse` (9.47).
- `t3_doubletip/best.pt` is now the best dense model. Its class head saw more double tips than the real mix, so its
  double-tip probability is biased upward (matters only if the class output is used).

## Machine
PC 3: env updated 06:05 (scikit-learn 1.10.0, mcp 1.30.0 by pip; `torch_check.py` passes). No training
running since 09:20 (`t3_doubletip` ended); 20 GB RAM free. Last night's memory limit: two dense trainings with four loader workers
each do not fit (workers hold about 5 GB each).
