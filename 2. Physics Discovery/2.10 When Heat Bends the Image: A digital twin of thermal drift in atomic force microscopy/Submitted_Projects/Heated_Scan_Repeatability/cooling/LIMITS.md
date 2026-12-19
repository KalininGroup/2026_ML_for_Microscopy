# How much waiting can thermometry recover?

**A thermometer can reveal the thermal state without identifying the expansion coefficients.** The new benchmark gives an oracle the exact terminal modal temperatures and thermal clock. It still has to protect all 18 independently uncertain expansion coefficients. It returns the earliest extra whole second that guarantees the maximum Euclidean XYZ difference stays within the chosen tolerance at every exposure of this and every later possible restart. The next programme and displacement origin must match the cold comparison.

For a fixed heater history, write F for the existing guaranteed four-probe wait, E for the setup-calibrated empirical wait, and B for this oracle. Let W be the best wait attainable from the allowed thermometer information with uniform mechanical protection. Then

    B ≤ W ≤ F
    0 ≤ recoverable time F − W ≤ F − B
    F − E = (F − B) + (B − E).

With exact 1 Hz measurements, known lag, a fixed cold baseline, known thermal modes and the visibility conditions in [the proof](THEORY.md), 80 zero-input updates suffice to identify the state and the unknown common clock in principle. This strengthens the result to

    max(0, F − max(80, B)) ≤ recoverable time ≤ F − B.

**Whenever B ≥ 80 s, both ideal bounds coincide.** With known clock the corresponding count is 40. The identifiability result is exact-arithmetic theory. It is ill-conditioned and supplies no validated release policy for rounded or noisy measurements.

If a practical independently justified same-input rule G is available, replacing F by min(F,G) is always feasible. It establishes at least max(0,F−G) seconds saved. Do not give a controller that also needs detailed heater commands credit as a thermometer-only method. Compare information sets explicitly.

The earlier approximately 10.6 s mean gap is motivation. It is not possible to deduce the recoverable fraction by subtracting a mechanical time constant from that mean. E can release too early. Uniform protection and empirical risk control answer different questions. Evaluate the paired quantities on the same fresh cases, with all policies and input access fixed before evaluation.

## Evaluator interface

Place [floor16.py](floor16.py) in the new evaluation stage. No trial import, archive or random draw is needed. Use the setup dictionary from `rescan15.setup()` and the actual decay rates and terminal modal vector from the environment. The forecasting policy must never receive these privileged values.

```python
import floor16

# Execute only in the evaluator, after the candidate decisions are sealed.
# In the thermal readout, rates = m["r"] * clock_multiplier and
# coeff = y[-1], before multiplication by any mechanical coefficient.
record = floor16.mechanical_floor(m, rates, coeff, details=False)
B = record["first_safe_s"]
visibility = floor16.corner_condition(m)
comparison = floor16.recovery_bounds(
    four_s, empirical_s, B,
    identification_ticks=visibility["identification_ticks"],  # ideal data only
    known_mechanics_s=clairvoyant_s,
)
```

The same modal state can be reconstructed from a terminal temperature vector in K by `floor16.modal_state(m, x_end)`. Prefer the stored modal vector to avoid another rounding step. If only the thermal inputs are retained, and the source multiplier has length 36, the existing exact forcing integral gives the same mathematical expression:

```python
effective = m["n"].S * np.r_[source_multiplier, np.ones(4)]
rates = clock_multiplier * m["r"]
coeff = clock_multiplier * (m["U"].T @ effective) * rescan15.terminal(
    np.asarray(profile), rates
)
```

Use `m["A"]` as the **nominal six-by-three matrix**. The realized mechanical multipliers, trajectory labels and realized XYZ modal amplitudes must not enter the oracle. The scalar rate multiplier must already be present in `rates`. The oracle does not apply it a second time. Known heat capacities are encoded in the normalized modal basis. Lag constants matter for which states can be inferred from sensors. They do not change the trajectory once the thermal state is given.

### Reading the answer

- `floor_wait(m, rates, coeff)` returns an integer, with cap + 1 as the unavailable sentinel. `mechanical_floor` gives the full record, including uncapped `first_safe_s`, `wait_s` with that sentinel, and `overflow`. The defaults are 1 nm, cap 1,800 s, independent relative half-width 0.05 and all 16,384 scheduled exposure centers. Pass `times=` for another clock.
- `certified_upper_nm` bounds all protected exposures from that wait onward. `tail_start_s` is where an analytical all-future certificate begins. If the certificate is conservative, the solver also checks the intervening discrete rasters.
- When B > 0, `witness_wait_s` is B−1 and `witness_time_s` is the exposure time relative to that restart. The single fixed matrix `m["A"] + 0.05 * abs(m["A"]) * np.asarray(record["witness_signs"])` violates the target there. `witness_lower_nm` is an outward lower bound. At zero wait no counterexample is needed.
- With `details=True` (default), `peak_nm` and `peak_time_s` give the numerical finite-raster maximum at B and its exposure, and `witness_nm` evaluates the violating corner. Set `details=False` to skip these display calculations while retaining the signed proof and witness. The display values do not decide the wait.
- The oracle protects **all later restart ticks**. A first isolated passing raster can occur earlier if the residual is nonmonotone. A controller judged only on one isolated restart needs a different comparator. The benchmark concerns one prior history and one next scan. It does not cover an infinite sequence of heated repeats.

### Paired reporting

Call `recovery_bounds` once per uncapped history. Omit `identification_ticks` unless exact measurements and all observability conditions are justified. Omit `certified_sensor_s` unless the rule is guaranteed under the same information and loss. An inconsistency such as F < B or clairvoyant wait > B raises an error. Keep overflow cases visible. Never put an unavailable sentinel into an average as a release time.

For a positive mean gap, report the mean of the lower savings bounds and the mean of F−B, divided separately by the paired mean F−E. These fractions can exceed one if guaranteed methods beat the empirical comparator. To report only the gap closed, cap the **aggregate** fractions at one. Report the signed mean B−E, the fraction of histories with B>E, and the mean positive shortfall max(0,B−E) separately. The latter measures how much of the empirical schedule cannot be matched case by case. Recompute every mean and ratio together for each paired uncertainty calculation. Do not pool separate studies.

## Verification scope

Run `python3 -IB check_floor16.py` with NumPy available. The deterministic fixture uses only hand-built matrices. It covers equality, zero state, overflow, unequal mechanical signs, a later violating pixel missed by a first-pixel check, two-mode visibility and the 40-dimensional interface. It passed in approximately 0.034 CPU seconds after imports. No apparatus simulation or result arrays were used. The proof encloses evaluation of the supplied binary64 modal inputs, not uncertainty in upstream eigendecomposition, state propagation, apparatus selection or hardware calibration.
