# A1 figure captions

## 1 · Near hits by difficulty and weighted score

[View the tuning figure](tuning.svg). Each level has 20 maps out of a shared set of 60. The weighted percentage uses weights 1, 2 and 3 for easy, medium and hard near rates. Near requires the same tunneling ratio, absolute angle error at most 0.02° and screening error at most 1. The final row is a1/extension. The gains over official concentrate in the hard level. Values are descriptive tuning aggregates. No paired interval is available. Teal indicates selection under the locked rule.

| Canonical spec | Run ID |
|---|---|
| baseline/official | 20261217T074635Z-d2ccdca6da1d428f8a8d5a83d82e8677 |
| a1/nominal | 20261217T074651Z-13b0fe35d1814638ba3de4a450796359 |
| a1/affine | 20261217T074704Z-9bde92a2b3d948db91785415e869ca2c |
| a1/shrink | 20261217T074723Z-a9c1a8ac9355461d8de3b8b461e1e151 |
| a1/offset | 20261217T074740Z-802feba5060448fd9d8e517fa8f87ac9 |
| a1/scale | 20261217T074756Z-ee6c741c2b0d429695df62ad5a46892b |
| a1/extension | 20261217T074812Z-385819868b9248abb2ff365b4dd412d4 |

## 2 · Recovery under known instrument distortions

[View the injection figure](injections.svg). Controlled job 9df86a27977b45a38850a6df5d552a2b compared five arms on 12 clean, 24 affine and 12 combined views. These are repeated noise-free views of the same 12 public theory templates selected with seed 3101. Direct and A1 known arms receive the exact calibration for every candidate. Blue and teal estimate it from each conductance map. Exact and near bars show fractions, with counts printed. Offset error is in volts and gate-scale error in volts per filling. Both are mean absolute errors averaged within each source first. The MAE bars show residual magnitudes. No sampling interval is implied. Recovering all affine labels left nonzero calibration errors.

## 3 · Directed competition

[View the competitor figure](competition.svg). Controlled job 9df86a27977b45a38850a6df5d552a2b, 12 clean sources against 86 physical triples each. Each left-hand point averages over sources after choosing that source’s strongest competitor in the specified group. The closest wrong triple can still be a near hit. The right panel takes the strongest wrong-triple pair after affine search, optimizes over 33 offsets at each of 33 fixed gate scales and shows the generating template, that rival and the envelope over all 86. The dotted line marks 9.5 V per filling. Curves join discrete evaluations. Pearson scores are unitless. They describe similarity, with no probability or confidence interpretation. The top label can switch across fixed scales even though unrestricted affine search preserved the 12 clean winners.

## Provenance and regeneration

All figures are original vector plots of the [reviewed synthetic aggregates](../../../results/curated/a1/README.md) from the [pinned challenge](https://github.com/omniscale-ai/cascade-hunters/tree/8939a6f1ddae4e637b2b1c8d1a9452294f72674d). The local license review found no separate IPT notice alongside the grid. No third-party graphic, device data, raw grid or measured spectrum is reproduced. These exports are for local review. Publication and any additional rights clearance stay with the lead. Source script revision 8b7836040c4c9f4479696a7f4809a770a50aca88, rendering job 30cb63cc2421463d877aa93c6fb84fa4. From the worktree root use a fresh destination.

```bash
source env.sh
taskset -pc 0,12 $$
export TMPDIR="$PWD/scratch"
.venv/bin/python notes/a1/figures.py results/curated/a1 scratch/a1-redraw
```
