# Can orbital-field improvements survive a reversal of the sweep?

Post hoc follow-up. Claude's original SHAPE results are known. In particular
the largest negative contribution at 46.4 K is from 2.8, a filling at
which the LMF forward and reverse continuations at 11.6 K disagree.
Those two facts motivated this test. It is not a new blind test.

At the reference material (1.05 degrees, 6, 0.8), run matched U and D
continuations in all three schemes LMF, HF and HF2 at both 11.6 and 46.4 K.
Reuse the LMF 11.6 K pilot. Use the common DIRECTION.md mixing stream
on all first attempts. Do not warm-start one temperature or approximation
with another. Independently validate final states with the upstream CPU
implementation. Exclude from the spectra any filling with error at least
0.0002. Retain all failure records.

1. For each scheme and temperature, measure smoothed TV between the two
   numerical directions on the common rows from 0 to 3.5. Tabulate 2.0
   and 2.8 separately. A difference at the lower temperature does not
   imply one at the higher temperature.
2. Repeat the matched-rows SHAPE contrast using the original code and
   the intersection across all 12 continuations for all fits. Compare
   11.6 K calibration against 46.4 K reference. Use each of the four
   pairings of train and test directions. Repeat at ±75 meV. Changes
   in scheme must be made at fixed direction. As sensitivity, allow the
   matching support to depend on each pairing, as in the original work.
   Report if the nominal HF2 verdict holds under all four directions at
   ±40 meV. Call fewer than 18 common rows inconclusive. Keep the
   comparison with main-study complete cases separate.
3. For each scheme and each surviving row, partition the anchored ±75
   meV TV loss into |E| ≤ 40 and 40 < |E| ≤ 75 contributions without
   renormalizing the regions separately. Check positivity and additivity.
   Report gains by band, alongside the ±40 result after normalization.
   This distinguishes extra error in the tails from a change in the
   mass normalization. Results describe numerical solutions only.
