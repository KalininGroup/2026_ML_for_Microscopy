# Using heating and cooling together to certify a restart

## Operator decision

At the end of a heater programme, estimate how much earlier heat could still displace the next raster compared with the same raster started from equilibrium. A passing tick must cover every exposure, every still-compatible heater clock and source, and every allowed mechanical calibration. The calculation uses the four temperature probes already operating during heating. It asks for no extra measurements.

The earlier [lagged thermometer rule](../lag18/METHOD.md) only used samples after the end of the heater history. This method exploits the much larger thermal signals during heating and the different response times of the four corners. A single unknown source vector drives every observation. A weighted difference between readings can therefore be much more tightly bounded than the sum of independent error allowances for each source contribution.

## Call

~~~python
import lag19
g = lag19.prepare(m)
curve = lag19.predict(g, knots, readings, baseline, error_K=.001)
admit = curve <= 1.0
~~~

* The nominal setup dictionary supplies the original 40-node network, mode ordering, thermal contacts, six contrasts and signed mechanical coefficients. Pass no hidden rate, source, mechanical realization or state.
* The complete continuous, nonnegative piecewise-linear heater history begins at zero and ends at zero at integer second H. Intermediate knots may be fractional. The supported horizon is H ≤ 2,048 s. Include any original ambient tail in that history.
* Input row zero is **cold tick zero**. The four columns are SW, SE, NW, NE. Supply all 1 Hz rows through H+W, including every heating tick. The output has W+1 entries, indexed by extra waiting seconds 0 through W, with W ≤ 1,800. The subsequent waiting period remains at ambient.
* Baseline is the four-channel reading at known equilibrium, with the same fixed channel biases. error_K is a simultaneous absolute bound on the readings **after subtraction**. If the two measurement errors are independent unknown offsets bounded by e each, allow their sum unless cancellation is independently established. A Gaussian standard deviation by itself is insufficient.
* The example tolerance is 1 nm in the Euclidean norm of XYZ, from 96.0041015625 s after restarting onward. An incompatible prefix yields infinity for that and every subsequent decision. A nonfinite value during heating invalidates every restart tick. Empty intersections and an infeasible outer linear program are conflicts. Passing the checks cannot exclude every unmodeled physical failure.

The method assumes the [declared calibration class](../reset15/ROBUST.md). The common thermal clock multiplier r is fixed in [0.95,1.05]. The 36 positive heater site gains equal 1+ρxᵢ, with ρ = 0.05 and |xᵢ| ≤ 1. The gain vector stays fixed throughout the whole programme. The nominal modes and 1 Hz lag constants remain calibrated. The eighteen coefficients of the signed mechanical map A may vary independently by ±5%, unchanged across the paired trajectories. Unknown heat sources, altered conductance geometry, missing thermometer updates or varying calibration outside these bounds invalidate the proof.

## Exact linear response

For mode j with rate λⱼ, the scalar response to a common commanded rise u at time t is

    qⱼ(t,r) = r ∫₀ᵗ u(s) exp[−r λⱼ (t−s)] ds.

Multiplying qⱼ by the row (Uᵀ diag(S))ⱼ restricted to the 36 driven sites gives a row acting linearly on the source gains. At shutdown denote the matrix of the first four such rows by C(r). At all released times, evaluate the corresponding corner rows and apply each probe's fixed first-order lag recurrence. Stack those rows as R(r). Then z = C(r)(1+ρx) are the shutdown coordinates of the slow modes, and y = R(r)(1+ρx) plus bounded measurement error. Both use the same x. Calculations begin from equilibrium, so there is no unknown lag initial condition. No inverse filter or thermal-state inversion amplifies the measurement errors.

The implementation evaluates the piecewise-linear integral with the exponential history of all slope changes. A slope change Δ at knot τ contributes Δ[(t−τ)+(exp(−rλⱼ(t−τ))−1)/(rλⱼ)]/λⱼ for t ≥ τ. This includes the final change of slope to zero and all cooling after it. The [deterministic fixture](check19.py) uses the individual slope integrals directly.

## Continuous-rate support

At any stage of the computation let [l,h] be the entire remaining interval for the common clock. Evaluate C and R at both ends. For any source in the calibration box, the interpolation remainder for a row is bounded by (h−l)²/8 times a bound on its second derivative. Differentiating the kernel twice gives

    ∂²[r exp(−rλt)]/∂r² = exp(−rλt)[r(λt)²−2λt].

The absolute areas of its positive and negative lobes are each 4 exp(−2)/(r² λ), by substituting s = rλt. Since the heating input lies between zero and its maximum Hₘ, either signed integral has magnitude at most one lobe area times Hₘ. This is where nonnegative heating matters. Multiply by 1.05 times the sum of the absolute site loadings of each mode. For a corner combine these bounds with absolute corner-mode loadings. The lag is a positive filter with total weight at most one, so it does not increase this uniform bound. The code uses 0.95 in the denominator throughout.

Denote the resulting allowances by e_C and by e_R, including actual thermometer errors in e_R. The procedure intersects feasible rate intervals three times at shutdown. A second update at wait 64 uses two more intersections, with the linear programs at the last one. No sensor from that second prefix enters any earlier decision. Previous certified modal intervals are retained.

## How a signed contrast is certified

Choose any signed weight vector v on released readings. For endpoint s, write dₛ = Cⱼ(s) − vᵀR(s). At that endpoint an interval enclosing shutdown mode j has midpoint vᵀy + Σᵢ dₛᵢ and half-width

    ρ Σᵢ |dₛᵢ| + e_C,j + Σᵢ |vᵢ| e_R,i.

At an interior rate, use the convex combination of the two interval endpoints. The common site gains make the signed subtraction valid before applying the absolute-sum support. At each endpoint the support on the fixed source box is exact. The interpolation margins cover every interior rate. Intersect bounds from multiple contrasts and the unconditional command interval.

For a rate constraint, instead use vᵀR(s) alone and require vᵀy to lie within its two-sided envelope. Both endpoint inequalities are affine in the fractional position of r between l and h. Clip the fractional interval to their intersection. The same test is applied to every released individual sensor row, even if omitted by the optimizer. Inconsistent data fail closed.

The support argument holds simultaneously for all signed weights because the errors and calibration form deterministic boxes. Choosing weights or constraint subsets from the observed history is permitted. No independence or stochastic coverage is inferred from a fitted contrast.

## Choosing stronger contrasts with small linear programs

Let Rₘ be the average of the two endpoint matrices and V their half-difference. For a fractional clock ξ in [−1,1], the interpolated observations satisfy

    y − Rₘ1 = [ρRₘ, V1] (x,ξ) + error,
    |error| ≤ e_R + ρ |V|1.

The extra term covers the product ρξVx. This is a relaxation. A weighted linear projection supplies initial signed directions for the clock and the four modal coordinates. Its residuals nominate the most positive and most negative disagreement on each corner in each of 16 chronological segments. Include high-leverage rows as well. This leaves at most 158 rows from the full heating and early cooling record.

At the final update, maximize and minimize the clock and first three modal linear forms on the relaxed box. Up to eight single-threaded dual-simplex solutions propose signed weights. In the normalized form |Bθ−d| ≤ e and |θ| ≤ 1, every candidate v gives

    cᵀθ ≤ vᵀd + Σᵢ |vᵢ| eᵢ + Σⱼ |cⱼ−(Bᵀv)ⱼ|.

This is a weighted absolute-sum objective. The dual multipliers propose v, but **no optimizer objective value is used to release**. The program rechecks the proposed directions on the original R and C endpoint rows, where the common-ratio product is retained by interpolation. A poor proposal merely fails to tighten the interval. Solver-reported infeasibility causes refusal. Other unavailable proposals are discarded. Floating-point margins are included. This is an analytical real-arithmetic guarantee with ordinary numerical safeguards, not formally verified interval arithmetic.

## Covering the restarted raster

For wait w, multiply the four resulting shutdown-mode intervals by exp[−l λⱼ(w+t₀)] with t₀ the first exposure delay. Denote the midpoints and half-widths by mⱼ and dⱼ. For each prefix k of the first four modes, use the six thermal contrasts W = UᵀD and mechanical error E = 0.05|A| to form

    bₖ = Σⱼ≤ₖ mⱼ Wⱼ,
    qₖ = |bₖ A| + |bₖ| E + Σⱼ≤ₖ dⱼ (|Wⱼ A| + |Wⱼ| E).

The largest Euclidean norm of qₖ covers the slow coordinates. Faster feasible clocks and later exposures multiply the terms by nonnegative weights decreasing with mode index, so the [prefix identity](../reset15/THEORY.md) applies. The other 36 modes receive an explicit triangle bound using Hₘ times their maximum absolute source loading divided by λⱼ, followed by their minimum allowed decay. No omitted mode is assumed exactly zero.

The rule retains the smaller of the resulting bound and the independently valid four-probe bound. Each earlier certificate decays at least at 0.95 λ₁ while the heater remains off. A conflict overrides the entire calculation. With `details=True` inspect guard, modal, probe, rate_lo, rate_hi and conflict. Use guard for decisions. The clock and modal intersections update at shutdown and 64 s. Fresh four-probe readings can tighten the answer every second. No temperature-only method can identify which allowed mechanical calibration was realized.
