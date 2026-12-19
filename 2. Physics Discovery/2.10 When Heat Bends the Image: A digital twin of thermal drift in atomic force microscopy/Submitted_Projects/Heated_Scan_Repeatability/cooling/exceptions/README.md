# Can this scan use the restart bound?

**First check the heat sources, then the data streams.** A reset thermometer can be excluded while a trustworthy stage record remains useful. An unbounded heat source on the mount can defeat both. A low temperature reading alone cannot resolve either problem.

The target is **at most 1 nm of repeat-minus-cold XYZ displacement at every raster exposure**, in the same coordinate frame under identical subsequent forcing. The first exposure is at least 96.0041015625 s after restart. These are model conditions for the [40-state twin](../physics.py). There is no claim of instrument validation, image quality, safety or experimental yield.

| Failure mechanism | Information available at the decision | Consequence |
|---|---|---|
| Unreported heat deposited on the mount at the decision tick | Same heater history and all four thermometer histories through the tick | A 4.4434 J deposit adds 2.1 nm of first-pixel displacement. It defeats any previous prediction of ≤1 nm, even if the vectors oppose. |
| Unobserved loss of thermometer filter memory | Identical heater knots, cold baseline and four nonzero final readings supplied at the initial decision | One case stays below 0.9881 nm. The other exceeds 1.0919 nm at the first pixel. The NE and combined estimates are both at most 0.4083 nm. |

The [two constructions](COUNTEREXAMPLES.md) use a fixed mechanical map. They are analytic stress examples outside the filter or heat-source assumptions. The paired reset command peaks at 2.3404 K, below the 3–15 K sampling range. A separate rescaling of the hotter case to 3 K gives the same erroneous release with about 1.400 nm of first-pixel motion. Neither construction estimates an error frequency.

## Operator check before applying the formula

1. **Confirm a common model.** Require independent evidence for the same thermal graph and capacity metric, thermal rate multiplier in [0.95,1.05], the 36 stage inputs within 5% of the prescribed forcing, the six groups of mechanical coefficients within 5%, a common mounting and XYZ frame, and the specified exposure delay. The comparison starts from a known equilibrated reference. A different sensor placement, changing links, earlier first sample, re-zeroed tip or unbounded initial heat requires a separate bound.
2. **Account for every source.** Prior drive must be nonnegative and stage-only unless the extra mount term below is justified. Confirm no unaccounted future disturbance through the raster. Do not infer that the mount was untouched from the corner readings. If a possible additional source has no defensible bound, report **unsupported**. Waiting an arbitrary fixed duration does not close that gap.
3. **Qualify each information source separately.** The command bound H requires the correct command trace through the present tick from a supported initial state. The NE or other probe bound requires a valid baseline, known 1 Hz timing and lag, a deterministic simultaneous error allowance and continuity of the filter state or the recovery test below. A valid probe can work without knowing every earlier heater amplitude if the heat-source class is independently established. Discard stale or unsupported channels before taking any minimum.
4. **Decide.** Use the smallest independently justified bound, plus a mount allowance when applicable. If the result is ≤1 nm, the next raster is **eligible under the model**. If the result exceeds 1 nm, report **wait and reassess**. That is an inconclusive bound. If no valid bound remains, report **unsupported**. Record which channel and tick justified the decision. The original controller in [rescan15.py](../rescan15.py) assumes these prerequisites. This note proposes an eligibility check around that controller.

Identical inputs cannot tell the operator which world exceeds 1 nm. A consistency check can still reject both records. Evidence for continuity can come from independent firmware boot counters, acquisition timestamps, reset flags and a documented filter implementation. Source eligibility needs an independent record of energy inputs or a justified upper limit. The analytical controller supplies none of these attestations.

**An observable rejection check.** When a trustworthy command and calibration are available, compute a lower limit on what an intact thermometer would have read. Reject the channel if its measured rise plus the simultaneous error allowance is lower. With the example's independently fixed rate of 1.05, the last two NE updates alone imply **more than 11.75 mK**. The apparent 7.44 mK reading is inconsistent even with an extra 3 mK allowance. The [calculation and uncertain-rate extension](COUNTEREXAMPLES.md#testing-the-reading-against-the-command) explain why this is a conditional threshold. Passing this necessary check does not establish continuity or exclude a mount pulse.

## How to recover from a known filter reset

Use only valid quantities. Let y be the baseline-corrected lagged temperature rise in K and let e bound the absolute error at each tick used, simultaneously over the decision sequence. For an intact NE sensor the 5% box gives

    B_NE = 54.865 (y + e) nm.

The upper rise must be nonnegative. The threshold is exactly 1/54.865 K, approximately 18.2266 mK. A constant bias cancels against a known cold reading. A new offset after a reboot needs a fresh error allowance. Never subtract the nominal bias again after cold-baseline subtraction.

When the lag state alone was disturbed, use a trustworthy snapshot of its actual state y₀ at the new origin, then count k verified 1 Hz updates under the known lag. The origin is after all resets. The NE lag factor is α = exp(−1/3.3). For other probes use their own lag and gain. Form

    Dₖ = measured yₖ − αᵏ measured y₀ + eₖ + αᵏ e₀.

An inconsistent negative upper Dₖ invalidates the channel. With a verified nonnegative initial filter state but no origin reading, the looser measured yₖ + eₖ can replace Dₖ. A repeated hidden reset, a missing update or a changed time constant invalidates the interval.

| Verified updates since origin | Sufficient stage-only contribution in nm |
|---|---|
| Fewer than 60, with proven prior peak Umax in K | 54.865 [Dₖ + αᵏ (1.05 Umax)] |
| Fewer than 60, unknown prior peak | Exclude this channel unless an independent memory bound is available |
| At least 60 | 54.865 Dₖ |

**Why the recovery works.** The exact difference yₖ−αᵏy₀ equals (1−α) times the sum of the k latest instantaneous corner temperatures weighted by 1, α, …, αᵏ⁻¹. This remains true for an arbitrary signed starting memory. Under the passive heat equation, a nonnegative input bounded by Umax keeps every stage-only node and an intact filtered reading below 1.05 Umax. The constant vector with that value is a supersolution because the internal graph annihilates constants and external leakage is nonnegative. The short-interval allowance restores an upper bound for the missing part of the intact filter.

The [robust gain proof](../../cycles/ROBUST.md) and [its recurrence](../robust_bound.py) actually retain at most 60 samples. For any prior stage impulse of age n+f with n = 0,…,58 and f in [0,1), only the n+1 updates since that impulse contribute. For every older impulse the proof uses exactly the latest 60 updates, with n = 59 and arbitrary f ≥ 0. All other contributions are nonnegative. Therefore the same gain applies to the 60-update difference itself after any verified 60-update stretch. This is a sufficient duration, with no claim of minimality. The cancellation only addresses filter memory. A hidden source still needs its own physical bound.

For Umax = 15 K the extra memory term at 30 s costs less than **0.10 nm**. At that time D₃₀ ≤ 16.44 mK suffices for 1 nm if no other allowance is needed. Count elapsed seconds from the origin snapshot. No extra wait is required if another eligible channel qualifies first. A previously validated bound can still decay at the certified slowest rate over a verified ambient interval. Discard any carried minimum whose provenance may include a corrupt reading. Any reheating invalidates propagation across that interval.

## Bounded extra heat or one faulty thermometer

- For nonnegative additional energy deposited **only at mount node 39** before a decision, with an independent total budget Q in joules since equilibrium, add **2.167 Q nm** to the stage-only bound. For Q = 0.05 J, a 0.88 nm stage estimate becomes 0.98835 nm. The same budget moves 0.90 nm above the target. The derivation is in [the mount example](COUNTEREXAMPLES.md). This extension does not cover other nodes, signed cooling, changed hardware or future unrecorded heat.
- If four channel bounds are computed under the same valid physics and at most one channel history can be wrong, the **second-smallest** of the four is sufficient. Among the two smallest at least one is valid. More generally use the (f+1)st smallest for at most f invalid channels. The operation requires a justified fault budget. A shared firmware reset can invalidate all four at once. It cannot be counted as one faulty channel. If H is independently supported, take the smaller of H and the valid aggregate.
- Qualification is per history. Apply the fault budget to all channel values entering a given comparison, and account for repeated scans and earlier decisions when specifying measurement errors. A standard deviation is not a simultaneous hard error limit.

## Audit files

[check.py](check.py) evaluates a fixed coefficient identity using the supplied model source. [arithmetic.txt](arithmetic.txt) records the one deterministic calculation, including the 0.3313 CPU seconds used. All estimates in this folder come from the model equations. No random case, trial outcome, fitted threshold, new sensor reading or held-out trajectory entered the calculation.
