# Sparse thermometer reports for a cold restart

**Question.** How much longer does a conservative restart rule wait when it receives a few reports from two probes instead of every reading from four? A smaller reporting budget does not imply fewer physical samples. Each thermometer continues filtering at 1 Hz throughout the known heater programme and subsequent wait. This changes how much data reaches the controller.

## API

Provide `simple19.py` and `kernel18.py` on the import path. For one fixed public apparatus, compute `g = simple19.prepare(m)` once. For each programme, the public command bounds can be shared across all arms.

~~~python
plan = "eight"
channels = (1, 3)                # SE and NE
idx = snapshot20.epochs(knots, plan)
upper = snapshot20.predict(
    g, knots, idx, reports, baseline,
    error_K=.001, plan=plan, last=1800,
    channels=channels, bounds=public_bounds,
)
~~~

- `indices` are strictly increasing positive integer seconds from the start of heating. They must be a subset of the selected schedule. The cold baseline is separate.
- Channel labels 0, 1, 2, 3 mean SW, SE, NW, NE. `reports` contains just the selected columns in that order, with shape `(len(indices), len(channels))`. `baseline` has length `len(channels)`. One channel uses a two-dimensional report matrix with one column. Omitting `channels` selects all four.
- `error_K` is a scalar or one entry per selected channel, bounding the baseline-subtracted error at every released reading. If both raw and baseline readout may err separately, include both contributions.
- `bounds` is optional. Supply only the data-free result of `simple19._bounds(g.core, np.asarray(knots, float), n)` for this same programme and apparatus, where `n >= last+1`. Without it the same bounds are computed internally.
- Waits are relative to the last heater knot \(H\). The output has one upper bound in nm for each integer wait from 0 through `last`. Entry \(w\) uses only reports at times \(\le H+w\). The first wait with bound at most 1 nm meets the model criterion. Preserve nonrelease if no crossing occurs.

## Fixed schedules

`anchor` takes every positive checkpoint in the [simple19 method](../simple19/METHOD.md), including programme knots, segment midpoints, early ramp times and fixed cooling checkpoints. All tests use the sparse inputs. It omits the former dense screen.

`eight` is a subset of `anchor`. Select the beginning and end of the final highest plateau, its first following return to ambient, the last positive pulse's return to ambient, and \(H\). Deduplicate coincident times. Include the middle of a final uninterrupted ambient dwell when its duration is at least 30 s. Fill the remaining slots with the following cooling times in seconds after \(H\).

| Remaining slots | Cooling reports |
|---:|---|
| 2 | 20, 95 |
| 3 | 10, 50, 120 |
| 4 | 10, 35, 70, 150 |
| 5 | 4, 20, 50, 95, 180 |
| 6 | 4, 10, 20, 50, 95, 180 |
| 7 | 4, 10, 20, 35, 50, 95, 180 |

If the highest plateau occurs more than once, use its last occurrence. All schedule choices are determined solely by the programme. There are at most eight post-baseline reports per channel. At release wait \(w\), the number of individual thermometer values delivered, including one cold value per probe, is \(c[1+\#\{i:t_i\le H+w\}]\) for \(c\) channels. The two-probe maximum is 18 values. A later scheduled report incurs no information credit for an earlier release.

## Why the bound remains valid

The same [forward-kernel assumptions and interpolation bounds](../kernel18/METHOD.md) apply. A common fixed thermal rate in [0.95, 1.05], time-independent source perturbations of ±5%, and ±5% mechanical uncertainty are retained. The cold start, programme, lag constants, absence of further heating and first-exposure time are unchanged.

For each selected probe and reported time, compute the public lagged response from the programme alone. Compare the observation interval with the absolute temperature envelope. When the hottest-plateau pivot is actually supplied, also take the signed contrast of the two source response vectors for that probe. Bound the unknown fixed source after forming the contrast, using its 5% coefficient box. Each individual report also yields the original limit on the common slowest-mode amplitude. The command envelope, interpolation between rate nodes, independent mechanical bounds and infinite time tail are inherited unchanged. The numerical widening includes the cold-zero rounding guard from simple19. This is a real-arithmetic enclosure evaluated with floating-point padding, without a formal machine interval proof.

Only the reported time-channel pairs enter these tests. When the pivot is absent, its contrast is skipped. With no reports the controller retains the full public clock and amplitude box. A nonfinite received value or no compatible rate bin gives positive infinity from its arrival onward. The maximum over the remaining bins and the minimum of already valid upper limits preserve the true model under the stated assumptions. Removing reports or channels can only postpone a compatible release in exact arithmetic.

## Owner-side verification

`check_snapshot20.check(m, g)` is a deterministic fixture for the owner. It checks nested bounds at 1 and 3 mK, selected-channel order, missing reports, a missing pivot, rejection of undeclared epochs, time-prefix consistency, nonfinite or contradictory reports, cached bounds and sampled worst mechanical limits. The implementation was prepared without running a numerical worker, a pilot or a held bank. The two-second target requires an independent measurement.
