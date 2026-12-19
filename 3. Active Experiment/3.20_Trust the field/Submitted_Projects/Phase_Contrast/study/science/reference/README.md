# A repeatable sign change can come from the Fourier origin

**Check how the object and empty reference were centered before interpreting a sign change.** One magnetite session gave two internally repeatable measurements with opposite signs. In this exploratory stress test, only the processing convention changed. Both analyses used the same 30 object and 30 vacuum frames. Reprocessing cost zero new exposures.

Run `python3 -IBS check_reference.py` from this folder. Python 3.12 and its standard library suffice. The [checker](check_reference.py) reads two fingerprinted summary tables and recomputes their consistency. It cannot rerun the original reconstruction, verify alignment or identify the physical sign.

| Fourier origin, row then column | Full-stack contrast | Difference between chronological halves |
|---|---:|---:|
| Shared (199,141) | −1.358022 rad | 2.294 mrad |
| Individual peaks (199,140) and (199,141) | +1.789328 rad | 3.263 mrad |
| Individual peaks with differential ramp removed | −1.358909 rad | 3.123 mrad |
| Shared (199,140) | −1.358911 rad | 3.074 mrad |

## What changed

With a fixed set of frequencies, shifting the object’s demodulation origin one horizontal bin multiplies its complex wave by exp(2πix/463). The centers of the right and left rectangles are 232 columns apart. The expected contrast shift is 2π × 232/463 = 3.148378 rad on a consistent phase branch. The same phase ramp on both arms cancels in their quotient.

Actually recentering each arm can also change the filter edges. At 64-bin aperture, restoring the shared origin reduced the absolute disagreement from 3.147350 rad to **0.887 mrad**. At 8-bin aperture a 12.844 mrad residual remained. These differences compare processing choices. Never subtract a nominal ramp from the final scalar and assume the physical contrast is fixed.

## What an analyst can do

1. Verify signed sideband, arm order, aperture, valid spatial support and registration. Reconstruct both arms using one explicit signed origin. Retain the full analysis settings.
2. Split each stack into two disjoint 15-frame windows. At fixed origin compare both pairings. In the relative phase convention here, earlier times conjugate later gives object a = +2.993 and vacuum b = +7.576 mrad. The difference a−b was −4.583 mrad. Swapping reference halves gave a+b = +10.569 mrad, exposing partial cancellation. Do this on relative complex waves before integrating phase. Separately unwrapping then subtracting can give a different number.
3. Hold back physical conclusions if the result depends on a convention, the phase branch is inconsistent, or reference stability lacks external support. Even a quiet split cannot resolve a stable differential tilt shared by all repeats. Establish sign and path stability independently, and verify magnetic and electrostatic separation before interpreting fields.

## Data and credit

Alexander Clausen and Malika Khelfallah, [Off-axis electron holography stacks and reconstruction results](https://doi.org/10.5281/zenodo.21108532), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include Fourier filtering, amplitude registration, stack combination, alternate centering and phase integration. [Origins](origins.csv) preserves the 25 pooled and same-half rows for amplitude registration from the local gauge comparison. [Halves](halves.csv) preserves the four full-weight chronological terms at radius 64. Scalar values are in radians. In the first table, branch_gap is change minus relative. In the second, gap is individual_diff minus delta. The apparent sign difference was investigated after observing a peak mismatch. It is one processing example without independent physical truth.
