# How much residual motion can the four corners hide?

## Decision rule and assumptions

For the [fixed 40-node twin](../background/twin/replay/software/physics.py), the bias-removed lagged NE reading y in kelvins, taken on the restart tick, gives the bound

    maximum later matched-raster XYZ difference ≤ 49.393 × y nm.

The first exposure must occur at least 96.0041015625 s after restarting. The sensor must have updated at 1 Hz, including the restart tick, with its carried filter state. The system starts at ambient, previous heat came only from nonnegative stage rise, and the next forcing is identical in the cold and restarted comparisons. The signs of the mechanical coefficients need not be positive. The thermal network and sensor lag must match the stated model. No active cooling below ambient, independent heat sources or changing couplings are covered.

For known bias minus 0.02 K on NE, subtract that bias once. For bounded readout and bias error e replace y by y+e. This must be a simultaneous bound over all sensors and decision times used. The supplied simulation has no random electronics noise. A single reading whose uncertainty is already larger than 20.246 mK cannot on its own certify the 1 nm target if the displayed rise is nonnegative. Do not substitute a Gaussian standard deviation as a hard bound.

| Probe | Lag, s | Bias, K | Sufficient coefficient, nm/K | Necessary lower limit from an old pulse, nm/K |
|---|---:|---:|---:|---:|
| SW | 1.2 | +.04 | 264.411 | 114.754 |
| SE | 1.9 | −.05 | 56.204 | 56.2039 |
| NW | 2.6 | +.03 | 263.920 | 117.685 |
| NE | 3.3 | −.02 | 49.393 | 49.39265 |

Use any supported probe or the smallest of the separate products. Each bound covers the same displacement simultaneously under these assumptions. A weighted model using the full measured history is a different question.

## Why a weak reading is possible

The three slowest mode time constants are 139.015, 73.819 and 52.035 s. For mode column Uⱼ, divide ‖PᵀUⱼ‖ by the largest absolute corner component of Uⱼ. The ratios are 100.59, 150.46 and 265.77 nm/K. A unit-nm pure modal displacement therefore gives only 9.94, 6.65 or 3.76 mK at its strongest instantaneous corner. These are visibility ratios of isolated modes, before lag or superposition. They are not the ratios for the complete heating histories. Only the slowest mode needs to be attainable as a long-time limit.

The unforced residual heat kernel is nonnegative because −C⁻¹H has nonnegative off-diagonal entries. Indeed, adding a sufficiently large multiple of the identity gives a nonnegative matrix whose exponential has nonnegative entries, and removing the scalar exponential preserves their signs. A prescribed nonnegative stage rise therefore contributes nonnegatively to every corner and every carried filter. A corner cannot cancel earlier positive heat. This argument fails for unrestricted signed initial states.

## A finite calculation covering every nonnegative heating history

Let b = UᵀS. A unit stage impulse of age s contributes U diag(exp(−λs)) b to the current thermal state. The actual state is the integral of these responses weighted by the nonnegative input. At a sensor c with lag τ let α = exp(−1/τ). For any integer n ≥ 0 and an impulse of age n+f seconds, f ≥ 0, retain only the most recent n+1 probe updates. Their contribution to the debiased reading is

    Σⱼ dⱼ(n) exp(−λⱼ f),
    dⱼ(n) = (1−α) U_cj bⱼ Σₖ₌₀ⁿ αᵏ exp[−λⱼ(n−k)].

Discarding older updates gives a lower bound by positivity. The displacement contributed at the first pixel plus h ≥ 0 seconds is

    Σⱼ vⱼ(n) exp[−λⱼ(f+h)],
    vⱼ(n) = PᵀUⱼ bⱼ exp[−λⱼ(n+t₀)].

For each n define Dₖ = Σⱼ≤ₖ dⱼ(n) and Mₖ = max over l ≤ k of ‖Σⱼ≤ₗ vⱼ(n)‖. These are computed directly from the modes. They require no heating-history draws.

**All impulses of age at least 59 s.** Put n = 59, f arbitrary nonnegative. With λ sorted, write wₖ(f) = exp(−λₖ f) − exp(−λₖ₊₁ f), with the second term zero for the last k. The retained sensor contribution is Σₖ wₖ Dₖ. By the [prefix identity](THEORY.md) applied first to h and then to f, the displacement magnitude is at most

    exp(−λ₁ h) Σₖ wₖ Mₖ.

All Dₖ are positive in this calculation. The single maximum of Mₖ/Dₖ thus covers every older impulse, with the additional factor exp(−λ₁ h) available for later times.

**All younger impulses.** For n = 0,…,58 take 0 ≤ f < 1. Since all Dₖ are nonnegative, the retained sensor contribution is at least

    maxₖ { exp(−λₖ) minⱼ≥ₖ Dⱼ }.

Indeed the Abel weights starting at k sum to exp(−λₖ f) ≥ exp(−λₖ). Use the last Mₖ for the numerator. This gives 59 interval bounds, covering continuously varying impulse ages within each second. For NE the largest young-impulse coefficient is 36.601561 nm/K and the all-older bound is 49.39265690 nm/K. Taking the larger, applying the triangle inequality and integrating against the nonnegative prior stage rise proves the stated result. The [implementation](reset_bound.py) returns infinity when denominator signs required for this argument fail.

**Tightness for a single multiplier.** After any nonzero finite heating pulse has cooled for a long time the slowest mode dominates. For α < exp(−λ₁), its lagged sensor response is scaled by (1−α)/(1−α exp(λ₁)). The limiting ratio at the first exposure is

    ‖PᵀU₁‖ exp(−λ₁t₀) (1−α exp(λ₁)) / [|U_c1|(1−α)].

This is 49.39265593 nm/K for NE. Hence the computed upper bound before rounding lies less than 0.000001 nm/K above the necessary limit for a single NE multiplier over this input class. This statement relies on the declared model and ordinary floating-point arithmetic. It does not bound parameter drift, manufacturing uncertainty or laboratory accuracy.

## If the initial heat distribution is unknown

For a more general nonnegative internal state x at the start of a known L-second ambient interval, let E(t) = U diag(exp(−λt)) UᵀC. Dropping any older nonnegative sensor state gives a lower bound R x on the current readings. Row c is

    R_c = (1−α_c) Σₖ₌₁ᴸ α_c^(L−k) E(k)_{c,:}.

For each node j use the prefix bound for a unit rise at node j propagated to L+t₀. Call it Bⱼ. For any nonnegative probe weights w with strictly positive denominators,

    maximum later difference ≤ (wᵀy) maxⱼ Bⱼ/(wᵀR)ⱼ.

This follows by the triangle inequality on the nonnegative components of x. The function `sensor_factors` checks the individual probes and their mean. A zero or unresolved denominator gives no usable bound. With arbitrary hidden heat and no preceding cooling interval, the four current corners alone need not bound the scanner head.

## Applying a monitor

~~~python
idx = list(physics.CORNERS.values())
gain = stage_sensor_factors(net, rates, U, idx, physics.LAG, first_time_s)
rise = observed_corner_rise_K - physics.BIAS
bound_nm = update_stage_bound(gain["upper_nm_per_K"], rise, error_K)
~~~

The inputs must be temperature rises from ambient in SW, SE, NW, NE order. If waiting continues with exactly zero stage rise, a previous certified bound shrinks by exp(−λ₁ Δt). The function can take the smaller of that propagated bound and the current reading-based bound using `previous_nm`, `slow_rate`, and `elapsed_s`. This produces a monotone upper bound even when filtered temperatures rise briefly. Discard the previous bound after any new heating. Never silently restart a sensor's filter at a cycle boundary.
