# Agent f, Part 1: offset weakness of A1 (written before any result of this round, 17 Dec 2026)
All results here are DEVELOPMENT-DATA results (rows 0-69). They never replace the final locked number (15 points, 1.07 % vs 7.21 %). Rows 75-99 are not requested. `../a/a.py` is imported unchanged.
What I already know: agent d's exploratory numbers (one Gaussian: offset +25 % gives 14.04 -> 1.64 %, normal 1.43 -> 1.64 %), A1 on normal data (1.06 / 1.51 / 0.62 % at 15 / 8 / 38 points), and the header of the SBS file (it lists a baseline controller). I have not run A1 with any offset.

## Data and folds
Forward, 7 blocks of 10 rows, 5-row gap, as in a/cv.py. Errors from common/score114.py. Main count 15; 8 and 38 secondary. Offsets are in % of the median curve range of the dev rows, added to the test curves (kept points and truth), never to training.

## Versions (no settings are tuned on the offset results)
- linear: even positions. A1: unchanged.
- **W1**: A1 + "any constant offset is possible": offset variance 100 x (median training range)^2 added to all 8 classes, also when the class is decided. A1's positions, so the measurement is the same.
- **W2**: W1, with positions chosen again under the same assumption.
- **G1** (gate): 16 classes = 8 classes x {no extra offset, offset with SD of one median range}, equal prior weight. The curve's kept points decide. A1's positions. Idea: pay for the offset only when there is one.
- **S1**: subtract the mean of the kept baseline points (samples 142-149 and 0-30, the instrument's own baseline window), do the same to the training curves, run A1, add it back. A1's positions. If a fold keeps no such point, the version is not possible and I say so.
- **S2**: S1 at W2's positions.
- **S3**: as S1 with the mean of all kept points.

## Offset tests
Constant -50, -25, -10, -5, +5, +10, +25, +50 %; and a different random offset for every curve, uniform within +-25 %.

## Pass criteria at 15 points (difference of medians; 95 % interval from 5-row blocks, 14 of them, 2,000 draws; folds won of 7)
A version passes if ALL hold:
1. Offset: at -25 % and +25 % its RMSE is at most 0.05 points above its own normal RMSE, upper end of the interval at most 0.10; peak and adhesion errors also at most 0.05 above its own normal (upper end).
2. Normal RMSE: at most 0.05 points above A1, upper end at most 0.10.
3. Normal peak and adhesion: upper end of (version - A1) at most +0.05.
4. At +-25 % it beats straight lines on RMSE in 7/7 folds.
Recommended version = lowest normal RMSE among those that pass. If none passes: say when to use which. 95th percentiles and adhesion area are reported too. Six versions are compared, so the winner is slightly optimistic.

## Do real files have such offsets? (descriptive, no criterion)
SBS file, rows 0-69: does the stored force curve already have its baseline removed (compare stored deflection, free wave, stored baseline channel, stored interaction)? Size of the baseline level and its drift over rows, in % of range. Bruker, 12 maps: far-from-surface level of each curve: between maps, within maps, over rows. If a raw channel with a real offset exists, test A1 and the fixes on it (training in the stored force, test in the raw one).

## Secondary: time shift and force scale
Test curves shifted by +-1, 2, 3, 5 samples (circular, since a curve is one full period; agent d repeated the edge value instead) and scaled by 0.5, 0.8, 1.25, 2. Versions: linear, A1, G1 and W1, plus
- **AL**: before reconstruction, one shift (-6..6) and one scale (0.4-2.5) for the whole test block are chosen by the highest likelihood of the kept points of all its curves under G1's model; training data only otherwise.
Success for AL: normal RMSE within 0.05 of G1; at shifts up to +-5 and scales 0.5-2 RMSE below linear in 7/7 folds and at most 0.30 above its own normal. No claim about new materials: none of this addresses them.

## Order
Plan -> audit of the files -> 15 points -> 8 and 38 -> shift/scale -> REPORT.md. Failures stay in the report.
Thu Dec 17 00:53:40 CET 2026

## Addendum, after the 15-point offset results and before any shift/scale result
W2 and S2 pass, so the shift/scale test also includes W2 and AL on top of W2 ("AL-W2"), same success rule against W2.
