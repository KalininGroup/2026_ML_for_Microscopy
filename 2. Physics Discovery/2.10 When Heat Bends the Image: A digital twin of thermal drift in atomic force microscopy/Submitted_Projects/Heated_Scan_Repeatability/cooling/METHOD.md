# Can the thermometers tell us when the slow modes have cooled?

**Decision.** At each whole second of extra ambient waiting, compare the certified XYZ discrepancy with the requested tolerance. A pass covers every exposure of a restarted raster compared with a cold run of the same next programme. An inconclusive reading calls for more information or more cooling. No correction is applied.

The [existing gain rule](../cycles/ROBUST.md) covers all nonnegative stage histories with one multiplier per thermometer. It cannot tell two histories apart when their readings coincide at one tick. The new calculation uses the known elapsed cooling time, removes the four lag filters, encloses the four remaining slow thermal coordinates and estimates a **range** of common decay rates from earlier readings. It adds signed mechanical contributions before taking their worst allowed magnitude. No training records or empirical thresholds enter the rule.

## Portable call

~~~python
import guard16
g = guard16.prepare(m)             # Once, using only the nominal setup dictionary
curve = guard16.predict(g, knots, readings, baseline)
admit = curve <= 1.0              # The 1 nm tolerance is an example
~~~

* Pass the [public setup](rescan15.py) dictionary with nominal network, modes, six contrasts, loads and corner order. Do not pass the hidden rate, source strengths, mechanical calibration or initial temperature state.
* Knots are ordered (seconds, stage rise in K), piecewise linear, nonnegative, starting and ending at zero. The last all-ambient portion is credited once. The new programme must not start during the supplied wait.
* The four columns are SW, SE, NW and NE. Row zero is the released reading at the final programme tick. Each subsequent row is one more second at ambient. A prefix with just row zero is legal. The baseline is the four-channel measurement at known initial equilibrium. It cancels the unknown **constant** additive offsets including the fixed ±3 mK offsets in the [protocol](../cycles/histories/heaters15.md).
* The default delay to the restarted scan is 96.0041015625 s. Pass another known positive delay in `prepare(first_time_s=...)` together with the nominal dictionary. The older gain fallback is disabled for an earlier raster. The default wait horizon includes seconds 0 through 1,800.
* `error_K` is a simultaneous absolute error bound on the baseline-subtracted channels, scalar or length four. The default zero assumes the declared exact readout after baseline subtraction. Unknown noise SDs are not hard limits. Nonfinite readings or an empty modal or rate interval invalidate that and all later prefixes. A finite output alone cannot detect every model mismatch.

The output has one value in nm per supplied prefix. Use only the first allowed tick that passes. `details=True` returns a dictionary with `guard` (the final decision curve), `modal` (instantaneous mode calculation), `fixed_rate` (same calculation using the original slow rate endpoint), `probe` (the older gain check), `state_lo`, `state_hi`, `rate_lo`, `rate_hi`, and `conflict`. A conflict invalidates the auxiliary diagnostics for release. To isolate the benefit of rate recovery, compare modal and fixed-rate scores under the same carry and probe conventions. An uncorrected per-tick rate estimate should never be substituted for the lower endpoint.

## 1. Calibration class

Use the original capacity metric C, positive ordered rates λⱼ and eigenvectors U with UᵀCU = I. From the [frozen calibration box](../cycles/ROBUST.md), the modal coordinate zⱼ solves

    zⱼ′ = −r λⱼ zⱼ + r bⱼ u(t),       b = Uᵀf.

The single unknown constant r lies in [0.95,1.05]. The source vector has componentwise bounds 0.95S ≤ f ≤ 1.05S. Mechanical displacement is xᵀD(A+ΔA), x = Uz, and |ΔA| ≤ E = 0.05 |A| entrywise. The prior heating starts at equilibrium. The two runs being compared have the same new forcing and the same device. Their difference therefore propagates homogeneously.

The eigenvectors, relative mode rates, corner labels and filter coefficients must remain calibrated. Arbitrary changes to individual heat conductances, unmodeled actuator loads, negative forcing, unknown initial conditions and thermometer recalibration between ticks are outside this guarantee.

## 2. Use the actual cooling time to bound invisible modes

Let H be the maximum stage rise, F the largest magnitude of a downward slope, and a the time at ambient already included after the final return to zero. At s seconds before that return the programme is at most min(H,Fs), including earlier pulses. Let w be the additional wait. Put

    Bⱼ = |(UᵀS)ⱼ| + 0.05 (|U|ᵀS)ⱼ,     l = 0.95.

For every mode:

    |zⱼ(w)| ≤ Mⱼ(w)
             = (Bⱼ/λⱼ) [F/(lλⱼ)] [1−exp(−lλⱼH/F)] exp[−lλⱼ(a+w)].

This follows by integrating r Bⱼ min(H,Fs) exp(−rλⱼ s) from zero to infinity and propagating across the final unheated interval. The factor (1−exp(−x))/x decreases with positive x, so substituting l is conservative. Zero heating gives zero state. The sign of zⱼ is known when the source interval for bⱼ excludes zero. This bound works with any number of nonnegative pulses and accounts for both amplitude and shutdown slope.

## 3. Recover the slow coordinates without assuming fast modes vanished

Let y(w) be the bias-removed lagged readings. For each corner with α = exp(−1/lag), at w ≥ 1 the raw rise is

    c(w) = [y(w) − α y(w−1)]/(1−α).

Its measurement allowance is at most (1+α)/(1−α) times the input allowance. Write V for the four rows of U at the thermometer sites. Then c = Vz. For k = 2, 3 and 4 use Kₖ = pseudoinverse(V[:, :k]) and Jₖ the first k rows of the 40-dimensional identity. Every component satisfies

    |Kₖ c_measured − Jₖ z| ≤ |Kₖ V − Jₖ| M + |Kₖ| error_raw.

This is an interval identity, valid even if the inverse is imperfect. Retain the residual from **all 40 columns**. Intersect the three sets of intervals with the sign and magnitude bounds. As the holder cools the omitted-mode term contracts. Inverting four modes too early gives a wide interval rather than a justified point estimate. At w = 0 use the command envelope because the preceding lag sample is unavailable.

The maximum absolute row sums of the three inverse matrices are approximately 93, 1,898 and 14,837. With the known lag constants, an absolute error of 1 µK at each tick contributes as much as 0.06842 to the first modal interval half-width through the four-mode inverse alone. The two-mode inverse contributes only 0.0003703 from the same error, but leaves more omitted modes. This is why the bounds are intersected. Error units here are those of the capacity-weighted modal coordinates. They are not nanometers. The ±3 mK constant offset cancels against the cold baseline. A ±3 mK varying readout error would be a fundamentally different problem.

## 4. Recover a rate interval from past ticks

From each signed interval obtain lower and upper absolute magnitudes Lⱼ(w), Uⱼ(w). For any h > 0 in the ambient period a nonzero mode obeys |zⱼ(w−h)|/|zⱼ(w)| = exp(rλⱼh). Therefore

    log[Lⱼ(w−h)/Uⱼ(w)]/(λⱼh) ≤ r ≤ log[Uⱼ(w−h)/Lⱼ(w)]/(λⱼh).

An unusable zero endpoint removes its corresponding restriction. Use only available lags 1, 8, 32, 64 and 128 s. Intersect across modes, past ticks and the original calibration interval. The process never requires a sign label or a measured mechanical response. This is why a constant common r is essential. The implementation uses interval endpoints with small outward numerical margins.

## 5. Keep mechanical cancellation and cover every future exposure

For the four slow coordinates multiply their intervals by exp(−r_low λⱼ t₀), where t₀ is the actual delay to the first exposure and r_low the lowest remaining rate multiplier. Call the resulting midpoints mⱼ and half-widths dⱼ. Write W = UᵀD. On each prefix k ≤ 4 define

    cₖ = Σⱼ≤ₖ mⱼ Wⱼ
    qₖ = |cₖ A| + |cₖ| E + Σⱼ≤ₖ dⱼ [|Wⱼ A| + |Wⱼ| E].

All absolute values are componentwise. At fixed cₖ, each of the 18 signed load errors can be chosen independently, so the first two terms are the exact worst-component magnitudes for that midpoint. The last term covers the state interval and its interaction with the load uncertainty. The vector cₖ is summed **with signs intact**, avoiding the cost of treating every thermal mode as independently aligned.

For any later exposure t₀+s the remaining multipliers are exp{−λⱼ[(r−r_low)t₀ + rs]}. They are nonnegative, decrease in j and are at most exp(−lλ₁s). By [summation by parts](../cycles/THEORY.md), the four-mode norm is bounded by maxₖ ‖qₖ‖₂ at the first exposure and decays at least by the extra factor exp(−lλ₁s) afterward. Add the fast-mode allowance

    Σⱼ>4 Mⱼ(w) exp(−lλⱼt₀) ‖ |Wⱼ A| + |Wⱼ| E ‖₂.

This is the modal certificate. When the original fixed-box gains are available, retain the smaller of the modal and prior probe certificates, and propagate the best previous value at the minimum physical decay rate while waiting continues. A conflict overrides both. This carry is safe because every governing envelope has the same additional decay guarantee. It never propagates a learned residual or a statistical confidence score.

## Deterministic checks and limits

Run `python3 -IB check16.py` in this directory with the original model dependencies. The script uses [fixed manufactured geometric sequences](check16.py), not heater draws or assessment outcomes. It verifies the exact 1 Hz recurrence, interval containment at both rate endpoints and the middle, prefix invariance, rejection of bad future readings, a simultaneous alternating ±0.1 µK error allowance and the XYZ bound for fixed coefficient perturbations. The five geometric amplitudes are assigned algebraically. They are not a simulated experimental population.

On these fixtures, scoring all 1,801 prefixes with diagnostic outputs off took about 1.2–1.5 ms per record in a single-threaded local Python process, excluding one-time setup. This is a batch arithmetic timing, not a guarantee on a live acquisition system. The proof is in real arithmetic. The implementation adds 5 × 10⁻¹¹ K to the supplied input allowance before deconvolution, pads the inverse residual matrix entrywise, adds 10⁻¹⁰ in modal-coordinate units to the observer radius and widens the inferred rate interval by 2 × 10⁻¹⁰ on each side. The modal norm bound is multiplied by 1 + 10⁻¹¹ and increased by 2 × 10⁻⁸ nm. These margins handle ordinary floating-point sensitivity in the checked fixtures. They are not directed-rounding interval verification. No numerical padding substitutes for an actual sensor uncertainty bound.

The assumed static mechanical coefficients do not appear in the thermometer law. More thermal precision alone cannot establish which admissible mechanical map was realized. Any claim about actual waiting-time savings or experimental reliability requires an independent assessment.
