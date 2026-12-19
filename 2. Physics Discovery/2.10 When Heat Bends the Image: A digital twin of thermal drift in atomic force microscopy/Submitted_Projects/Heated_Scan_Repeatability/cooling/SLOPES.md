# Two recent NE readings for a restart decision

Each score estimates a displacement in nm at the **first new raster
exposure**, 96.0041015625 s after restart. A lower score favors restarting.
These are empirical proxies. They do not certify a 1 nm maximum across
the raster. Use the same independent calibration and all-pixel grading as
the original single-rise policy.

## Interface and costs

Copy [decay16.py](decay16.py) alongside the new driver. It requires NumPy.
The four arguments follow [rescan15.predict](rescan15.py).

```python
scores.update(decay16.predict(m, knots, readings, baseline))
empirical_names = (*empirical_names, *decay16.SCORES)
```

Use `m` from the public setup. Supply the completed nonnegative
piecewise-linear command in seconds and K above ambient, and the readings
from ambient-wait tick zero through the available tick, sampled at 1 Hz.
Both a tick-by-four array in the original corner order and a single
northeast vector are accepted. The baseline is the cold reading in the
same format. One 1,801-tick input gives three arrays of length 1,801.

At tick t each policy uses only the current NE reading, one earlier NE
reading, and the fixed cold baseline. Earlier means max(0, t − L). The
single observation at t = 0 uses the nominal decay scale. A whole-second
decision stream still samples the NE sensor every second. The methods
do not claim that a full adaptive run uses only two readings. No other
measured channel, unknown gain, true trajectory or outcome enters.

| Score | Lookback L | Nominal model used |
| --- | ---: | --- |
| `decay30` | 30 s | One slow mode and the NE sensor lag |
| `decay60` | 60 s | Same one-mode formula over a longer interval |
| `decay_history` | 60 s | Complete known heating schedule, all nominal modes and sensor memory |

Use the parent study's fitted thresholds unchanged in definition. In
particular, the existing setup procedure uses the smallest score on any
unsafe setup prefix and takes the next representable value below it.
Do not borrow a threshold across the three scores. Retain the original
`empirical_NE` as the direct one-reading comparison.

## Why the second reading helps

Let y(t) be the NE reading after subtracting the device's cold baseline.
The constant bias cancels. For a dominant exponential with rate β, the
logarithmic decrease per second between two positive readings recovers β.
Clamp this apparent rate to [0.95 λ₁, 1.05 λ₁] using the slowest public
thermal pole λ₁. If a quotient cannot be formed, use λ₁. A nonfinite or
materially negative current reading defers that tick.

Let u₁ be the first capacity-normalized eigenvector, P the nominal
mechanical map, α = exp(−1/3.3) the NE lag coefficient and T the
first-exposure delay. In a settled one-mode tail, the lag filter multiplies
the instantaneous temperature by (1 − α)/(1 − α exp(β)). Consequently

    score(t) = y(t) × ‖Pᵀu₁‖ / |u₁,NE| × exp(−βT)
               × [1 − α exp(β)] / [1 − α].

With β fixed, the multiplier is constant. A separately calibrated
single-reading threshold would give the same policy as the original NE
rise, up to rounding. Using the measured decay rate is what changes the
decision. A short interval reduces contamination from earlier fast
transients. A longer one can reduce sensitivity to thermometer resolution.

## Correcting for recent heat

The log decrease need not equal the slowest rate while several modes
remain visible. Compute public-model NE trajectories Yₛ(t) and first-pixel
displacement norms Dₛ(t) for three common rate scales s in {0.95, 1, 1.05}.
For each modal rate β = s λⱼ, the one-second ramp update uses

    h = (1 − exp(−β)) / β
    right = (1 − h) / β,     left = h − right.

Each old/new pair of commanded levels contributes the corresponding
weighted forcing times s bⱼ. At integer age n, multiply it by exp(−β n)
for the thermal response or by

    L(n) = (1 − α) Σᵢ₌₀ⁿ αⁿ⁻ⁱ exp(−β i)

for the sampled sensor. The equal-pole case is evaluated continuously.
Carry that filter state into the ambient interval, including any cooling
already in the command. The kernel cache contains public response
functions only. No observed trajectories are cached.

Interpolate the measured 60-second log decrease between the modeled
decreases. Interpolate Dₛ(t)/Yₛ(t) on the same segment and multiply by
the observed y(t). Clip to the outer modeled values, with the nominal
gain used for a flat or nonmonotone inverse and at the initial tick.
This removes the overall temperature amplitude from the rate estimate
and restores it from the current measurement. It is exact at supported
grid points under the nominal all-mode model, positive readings and an
invertible local quotient. Contact-specific forcing changes, mechanical
changes and between-grid interpolation can spoil that relation.

## Unavoidable ambiguity

Changing every mechanical coefficient by the same factor leaves every
thermometer trace unchanged and scales the motion by that factor. The
allowed 0.95 and 1.05 extremes thus give indistinguishable temperature
histories. In a pure exponential tail with both crossings after shutdown,
the continuous crossing times differ by log(1.05/0.95)/β, about 13.9 s
at the public nominal slow rate. This illustrates a possible ambiguity,
not its frequency in a randomized population. Time-varying sensor bias,
unknown heat input and new thermal couplings require separate evidence.

## Preflight handoff

The [algebra fixture](check_decay16.py) checks an independent sequential
recurrence, including the equal-pole limit, two-reading causality, cold
bias cancellation and the 1,801-tick shape. It loads no episode data.
Run it from the repository root.

```sh
python3 -IB cooling/check_decay16.py
```

Handoff SHA-256 digests

```
be9097ad00b19e8450f4483978506522887c7df474405471449b17b8d01fda8d  decay16.py
fc35b48189a6c931cec0fa773da1db63aebb8f2f692f24b75396fcf1ee8a1761  check_decay16.py
```
