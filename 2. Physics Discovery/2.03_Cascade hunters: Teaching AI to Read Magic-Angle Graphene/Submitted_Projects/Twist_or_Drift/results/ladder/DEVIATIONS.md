# What changed after the distortion tests were registered?

The [protocol](PREREG_LADDER.md) was saved at 14:45:39 UTC on 17 December 2026.
The [original stamp](prereg_stamp.json) records the initial implementation.
The code released for reuse incorporates two corrections. These SHA-256 digests
are for the literal contents of each file.

| Script | Registered | Distributed |
| --- | --- | --- |
| scripts/ladder_analyze.py | `f27279452ae4961f6b11ef3d6b5c172de020fab8531c5c0a766e76b30c8139f2` | `09fed62f485ff3bd171b4b51afa0cb290e189e71bddcfc1143edf4c137c30fe4` |
| scripts/mismatch_ladder.py | `99f683048fd167cc8b89ef9372b25f1eb7b4fe14df4d75e74724c1ea8c4adf4a` | `c0c21eb5fa055c8e6577464159fedeb61027255426829fda306fd3e427976db5` |

## Intervals

A timed-out bootstrap and a code review exposed an error in the original
interval calculation. Set intersection drops multiple occurrences of a
resampled family. Both the replacement calculation and the independent
[interval program](../../scripts/ladder_intervals.py) preserve multiplicity.
The intervals reported in the study use the latter program and 5,000 draws.
Two independent draw orders need not give identical interval endpoints.
The [audit](../../scripts/audit_ladder.py) also checks against explicit
repetition of the sampled members.

## Control spectra

An expanding scratch directory introduced an alias for one control and
additional spectra while the first run was being split into batches. The
auxiliary rows in those batches therefore did not cover a common set.
The released program separates reference-only and library runs and names
the expected inputs. We reran the auxiliary study on five named IPT
spectra plus a total-weight version of one. The corrected tables include 96 and 48
reference cases in the two geometries. Earlier auxiliary rates are superseded.

The primary grid had exactly 2,924 and 1,462 cases throughout, one for each
combination of template, distortion and repeat. Neither correction changed
a primary point estimate, the inclusion rules or the sealed predictions.
Additional comparisons with a trained classifier and transfer to experimental
scans remain exploratory. They were conducted after the primary results.
