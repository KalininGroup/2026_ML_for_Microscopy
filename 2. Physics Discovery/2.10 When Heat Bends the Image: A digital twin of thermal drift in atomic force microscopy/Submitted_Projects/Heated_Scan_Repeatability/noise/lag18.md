# A reset certificate from lagged thermometer histories

## Decision and inputs

At each integer tick after the heating history ends, [lag18.py](lag18.py) bounds the largest XYZ displacement difference between a restarted raster and the same raster run from equilibrium. Release at the first tick whose bound is within the requested tolerance. The guarantee is conditional on the [5% calibration class](../reset15/ROBUST.md). An infinite bound means no supported release. This rule uses no fitted threshold or empirical correction.

~~~python
import lag18
g = lag18.prepare(m)  # Once, from the nominal setup dictionary
curve_nm = lag18.predict(g, knots, readings, baseline, error_K=.001)
~~~

The nominal dictionary supplies the 40-node network, ascending rates, mode matrix, six thermal contrasts, mechanical loads, and SW, SE, NW, NE channel indices. If the earlier theoretical sensor gains are present in the dictionary, their independently valid check is retained. The new modal result also works without those gains.

* The supplied stage-rise knots are known, nonnegative and piecewise linear, beginning and ending at ambient. The interval may contain multiple pulses and ambient periods. Positive earlier heat must not precede the declared equilibrium start.
* Readings are in K, starting at the final programme tick and continuing at 1 Hz while ambient. The four cold baseline values remove the constant offsets. A matrix with N rows returns N scores, each using only the available prefix. The maximum length is 1,801. The default first resumed exposure is at 96.0041015625 s after restart. Use the real exposure delay when it differs.
* The scalar or four-vector error_K is a **simultaneous absolute error bound after baseline subtraction**, including any residual bias or baseline error. Use 0.001 for 1 mK, or 0.003 for 3 mK. If each raw reading and its separately measured baseline both have a possible error of e, allow 2e unless their shared error cancels. Standard deviations alone do not justify this guarantee.
* The static clock multiplier r belongs to [0.95,1.05]. The same 36 heater-contact gains gᵢ belong to [0.95,1.05] throughout the heating history. The eigenvectors, relative rates and filter lags are known. A separate independent 5% error on each of the 18 mechanical loads remains invisible to thermal measurements. Unknown links, heat sinks, changing gains, active cooling below ambient and unrecorded heat sources are outside the model.

## Keep the lagged signals

For nominal thermal rates λⱼ and C-normalized modes U, let S be the vector of source strengths. The terminal modal state is C(r)g, where the matrix C here denotes the heater response, not heat capacity. For terminal time T,

    Cⱼᵢ(r) = Uᵢⱼ Sᵢ r ∫₀ᵀ u(t) exp[−r λⱼ (T−t)] dt.

The integration is analytic over each linear segment. It credits the true length of all prior cooling, including the final stretch at ambient. Unknown inputs gᵢ enter linearly. For corner c with α = exp(−1/lag), keep the contrast y_c(w)−αʷ y_c(0), using the two measured, baseline-subtracted values. This cancels the complete carried filter state. Its error is at most (1+αʷ)e_c. The contrast is the row R_cw(r) applied to g, with

    R_cw(r) = Σⱼ U_cj (1−α) [Σₛ₌₁ʷ α^(w−s) exp(−r λⱼ s)] Cⱼ(r).

Unlike one-step inversion there is no division by 1−α, and no inverse of the nearly singular four-corner slow-mode matrix. The geometric sum is evaluated in a form valid at coincident lag and thermal poles. The decision uses readings 5, 15, 35, 65, 110, 180 and 280 seconds after the supplied history ends, cumulatively as each becomes available. The carried probe check uses every available tick. These times are fixed independently of measured temperatures.

The measured initial lag state cancels from the new contrasts even if it is arbitrary. The earlier [probe gain](../reset15/SENSORS.md) has a separate requirement that the complete preceding history be stage-only, from equilibrium with continuously carried filters. Omit the optional `box` key at preparation to disable that fallback when its extra assumption is not justified. The deterministic fixture does this deliberately.

## Enclose the continuous clock parameter

The 16 equal bins across the full rate box are intervals. Endpoints alone would be insufficient. In each bin linearly interpolate each row between endpoints, then add a simultaneous bound for interpolation error.

For a residual age a during the ambient period, the second derivative of r exp(−r λ t) is exp(−r λ t)[r(λt)²−2λt]. With H the maximum heater rise and l = 0.95, its integrated absolute contribution to mode j at age a is at most

    H [1.05 Σᵢ |Uᵢⱼ Sᵢ|] / (l² λⱼ) × J(l λⱼ a),
    J(x) = ∫ₓ^∞ |s²−2s| exp(−s) ds.

J is 8 exp(−2)−x² exp(−x) up to x=2 and x² exp(−x) thereafter. Multiply by the squared bin width divided by eight. For terminal coefficients take a = 0. For a lagged row combine these margins at each contributing positive integer age using the actual positive filter weights and absolute corner-mode loadings. This does not assume that the fastest terms or the old filter have vanished.

## Cancel the same source errors across time

Let y collect the available lagged contrasts. Let ε include the measurement and clock interpolation allowances for each. At either endpoint s of a bin, for a **single fixed vector of signed coefficients** h, form the residual row

    dₛ = Cⱼ(rₛ) − hᵀ R(rₛ).

The terminal mode lies inside the endpoint interval

    hᵀ y + Σᵢ dₛᵢ ± [0.05 Σᵢ |dₛᵢ| + |h|ᵀ ε + terminal interpolation allowance].

At an interior rate take the corresponding affine combination of the two interval endpoints. This is safe because the same g applies at both interpolation endpoints and on every row. Taking a norm on the **difference** of these source rows preserves cancellation. Bounding each reading separately would replace Σ|C−hᵀR| by a potentially much larger sum of separate absolute contributions.

The code chooses h cheaply. At the midpoint of the endpoint matrices, minimize the squared source mismatch plus a diagonal penalty for thermometer error. For the rate contrast solve the same linear system with the change in predicted readings across the bin as the right-hand side. A numerical ridge stabilizes these solves. This chooses weights only. The certificate always evaluates the exact absolute-sum support for the chosen weights, so it does not require Gaussian noise, independent errors or an accurate regression fit.

For rate exclusion, set the target row to zero. The resulting lower and upper affine functions must straddle zero. Intersect these linear inequalities with the interval [0,1] for the fractional position in the bin. Also require consistency of the individual thermometer rows. The surviving bins constrain both r and each of the first four terminal modes. Intersect with all prior enclosures. Neither the most likely rate nor the midpoint of the feasible rate set is treated as known.

## From modal intervals to displacement

At wait w, for each surviving bin multiply the modal interval for j by exp[−r_low λⱼ (w+t₀)], where r_low is the surviving left endpoint and t₀ is the first exposure delay. Let mⱼ and dⱼ be those scaled midpoints and half-widths. Write W = UᵀD for the six thermal contrasts and A for the 6 × 3 mechanical coefficient matrix. Put E = 0.05|A|. At every prefix k of the four slow modes use

    cₖ = Σⱼ≤ₖ mⱼ Wⱼ,
    qₖ = |cₖ A| + |cₖ| E + Σⱼ≤ₖ dⱼ (|Wⱼ A| + |Wⱼ| E).

The worst slow-motion norm is bounded by maxₖ ‖qₖ‖₂. The reason is that faster rates and later exposure times multiply each mode by a nonnegative sequence decreasing with mode index. [Summation by parts](../reset15/THEORY.md) bounds that combination by the largest prefix. For the remaining 36 modes add the triangle bound using their terminal positive integrals evaluated at the slowest rate, their largest possible input multiplier and source gains, and the minimum subsequent decay. This preserves an explicit fast-mode allowance even when the remaining signal is very small.

Take the **largest** result across surviving bins. While ambient, each older valid certificate also shrinks by at least exp(−0.95 λ₁ Δt). The returned guard uses the best of these propagated certificates, the fresh one and the earlier independently justified probe check. If the premises conflict, the current and subsequent entries are infinite. A score covering future exposure times does not authorize a new heating cycle within the supplied waiting history.

## Inspection and limitations

With `details=True`, the dictionary keys are `guard`, `modal`, `probe`, `rate_lo`, `rate_hi`, `bins` and `conflict`. Only guard includes the complete release rule. **Discard all diagnostic fields at and after a conflict.** Raw diagnostics can remain finite on invalid input or refer to placeholders. Any diagnostic ablation or combination must impose the same conflict mask and charge refusals. The two reported rate endpoints span the surviving intervals and can include excluded gaps. The [coordinator's deterministic fixture](check18.py) uses an assigned triangular integral, geometric filter sequences and fixed signed perturbations to check the algebra. It imports no experimental or simulation bank. Run it with `python3 -IB check18.py` beside the source fixture, or supply the two model-source directories as arguments.

The mathematical support proof is in real arithmetic with ordinary floating-point margins in the implementation. It is not a directed-rounding verification. A failure to narrow the intervals is a valid outcome. This method establishes no empirical waiting-time improvement, false-release frequency or hardware accuracy without independent testing.
