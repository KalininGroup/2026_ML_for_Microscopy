# 2.4 · Microscope geometry reconstruction

How much of a simulated 300 keV electron microscope can be inferred from camera images? The [challenge brief](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/1f534a229ef7a149782220b2094428c85e434ff6/2.%20Physics%20Discovery/2.4_Reverse%20Engineering%20of%20a%20300%20keV%20Microscope%20Column/2.4_README.md) asks for a learned component. Here four regressions trained on 32 practice instruments estimate a radial discrepancy, and the [physical inverse](science/METHODS.md) fits the deflector geometry.

## Level 3 interface

- The [Level 3 instructions](https://github.com/christophys/MLM3_Challenges/blob/22869598d4662abd09d95ef509d1f6e68bbcf054/titan_column_L3/README.md#submission-and-scoring) specify an organizer-run program against the HTTP simulator. The [launcher](solve.py) at `study/solve.py` follows the [template](https://github.com/christophys/MLM3_Challenges/blob/22869598d4662abd09d95ef509d1f6e68bbcf054/titan_column_L3/solve.py) interface with `--level`, `--seed`, `--url`, `--out` and `--team`. Only documented free-lens calls are permitted. Never read private state. Use only public practice instruments for local testing.
- Each entered level is graded separately on three secret instruments. Per instrument, finish within 5,400 seconds of the first call and 3,000 full acquisition units. Each image costs `max(1, floor(exposure_s / 5)) / sqrt(binning)`. Control changes take time. The 102 images at binning four and 130 µs cost 51 units. Fewer billed units break ties.
- Write one JSON per instrument with team, level, seed, charged units in `acquisitions`, all 52 value and positive one-sigma pairs, and a label per parameter. For estimated sigma divided by prior sigma, use `well` below 0.10, `coarse` from 0.10 up to 0.50 exclusive, and `not` from 0.50. The jury separately reviews the identification map. The [nominal reference](evidence/identifiability/README.md) marks 37 properties well identified, ten coarse and five unresolved. Its 87 settings differ from the 102-image schedule and normalized current readout used here.

## Scoring and comparisons

The [implemented scorer](https://github.com/ben-mengz/EDMORE/blob/aaf8d5f9cf0cb6f18fd68546ea89dbd1fcdcf0ae/vendor/talos-twin/tem_twin3/column_oracle/score.py) combines mean accuracy (60%) and interval quality (40%). With absolute error `e`, prior sigma `p` and submitted sigma `s`, those terms are `max(0,1-e/p)` and `1/(1+(4s+40·max(0,e-2s))/(4p))`. A missing property earns zero on both. Average across instruments.

On [63 simulated practice instruments](evidence/recovery/README.md), adding spot radius and recalibrating the displacement fit reduced mean absolute deflector position error from 582 to 448 µm. The 52-property score increased by 0.001121. The closest comparison omitted only the extra deflector-current term. Its score difference of +0.000140 in favor of the full fit was inconclusive. All versions used current in the shared source estimate.

The reported intervals covered the true position on 54 of 63 instruments. All 52 properties fell inside their intervals on 26 of 63. The [separate 40-column study](science/HISTORY.md) compared the correction against an older solver. Neither study measures hidden-case scores or beam-return performance.

## Verify the run

The external links above document the challenge interface and scoring. For reproduction use the tested revisions in the [run guide](README.md#level-3-simulator), the [pinned dependencies](requirements-solver.txt) and the [launcher digest](SOFTWARE.md). The guide includes the Level 3 command and independent final receipt check.

A failed run can leave a saved checkpoint. Check the exit code, any fallback messages and the final server charge before interpreting the file.

[Template license](legacy/MLM3-LICENSE.txt) · [Simulator notices](legacy/EDMORE-NOTICE.txt) · [Project credits and AI assistance](ATTRIBUTION.md) · [Research contributions](../CONTRIBUTIONS.md)
