# Residual heat, all later times and repeated cycles

## Same forcing cancels

Write C for the diagonal heat capacity matrix and H for the conductance matrix including both external contacts. The [twin](../background/twin/replay/software/physics.py) obeys Cx′ = −Hx + S u and p = Pᵀx. The rates λ and mode columns U satisfy HU = CUΛ and UᵀCU = I. Sort the positive rates from slowest to fastest.

Let xE be the first programme's terminal rise. After W seconds at zero stage rise, start a repeat and compare its displacement to a cold run at the same local time t under exactly the same forcing. The difference obeys the homogeneous initial-value problem. With s = W+t,

    aⱼ = (Uᵀ C xE)ⱼ (Pᵀ Uⱼ),     d(s) = Σⱼ aⱼ exp(−λⱼs).

The vectors aⱼ are in nm. No second forced trajectory is needed. The expression would also apply to a different next programme if both compared trajectories used that same next programme. Translation must be compared in a common coordinate frame. Re-zeroing the tip at restart changes the quantity to d(W+t)−d(W).

## A cheap monotone envelope

At any elapsed s put zⱼ = aⱼ exp(−λⱼs), Aₖ = Σⱼ≤ₖ zⱼ and M(s) = maxₖ ‖Aₖ‖. For any h ≥ 0, set bⱼ = exp(−λⱼh) and bₙ₊₁ = 0. Summation by parts gives

    d(s+h) = Σₖ Aₖ (bₖ−bₖ₊₁).

The weights are nonnegative and sum to exp(−λ₁h). Apply the same identity to every shorter prefix. Consequently

    ‖d(s+h)‖ ≤ M(s+h) ≤ exp(−λ₁h) M(s) ≤ exp(−λ₁h) Σⱼ ‖zⱼ‖.

The calculation costs one pass over the modes. It works with any norm, including individual absolute components and weighted maximum tolerances. Evaluate once at W plus the first exposure to cover all subsequent pixels, including line gaps. For a generic history, failure of this sufficient test is inconclusive. For A and B at zero extra wait it gives 10.044207 and 19.188491 nm, versus 11.171422 and 21.419862 nm using separate absolute modal magnitudes.

## When the first pixel is the true maximum

Take zⱼ at the first exposure t₀ with no extra wait. Compare

    L = λ₁ ‖z₁‖²,
    R = Σᵢ<ⱼ (λᵢ+λⱼ) max(0, −zᵢᵀzⱼ).

For all u,v ≥ 0, expand d(t₀+u)ᵀ[−d′(t₀+v)]. Keep the first positive diagonal term, drop other nonnegative terms and bound each negative term by its magnitude times exp(−λ₁(u+v)). The result is at least (L−R) exp(−λ₁(u+v)). Thus L > R implies strictly decreasing squared norm for all times since t₀. The checked pairs (L,R) in nm²/s are (0.2359924,0.00001683) for A and (0.6786536,0.00217597) for B. This explains why the first-pixel shortcut is valid here. More general trajectories use M.

For one component, let ν be the slowest rate with a nonzero coefficient. Multiply the derivative by exp(νh). The resulting function of h is

    g(h) = Σⱼ −λⱼ zⱼ exp[−(λⱼ−ν)h].

Its derivative has coefficients λⱼ(λⱼ−ν)zⱼ. If the first nonzero coefficient outweighs the sum of the magnitudes of all opposite-sign coefficients, g′ has a fixed sign because every competing term decays at least as fast. Then g has at most one zero. Bracket that zero by its value at h = 0 and its asymptotic limit. For each axis compare the two neighboring exposure centers and the raster endpoints. On failure of this check the [implementation](reset_bound.py) uses the general prefix bound for continuous time and enumerates the supplied times for a discrete maximum.

The same argument applies to velocity by replacing aⱼ with −λⱼaⱼ. At a given time the repeat vector lies inside the ball centered on the cold vector with radius equal to the XYZ bound. If that radius is smaller than the cold vector's norm, the greatest angular departure is at a tangent to the ball. The sine of that angle is the radius divided by the norm. Componentwise signs are protected only when each component's magnitude exceeds its own error bound.

## When the thermal states must also match

Let A = −C⁻¹H and E(h) = exp(Ah). The matrix E(h) is entrywise nonnegative since A has nonnegative off-diagonals. Also A1 = −C⁻¹(S+V) ≤ 0 for the vector of ones, so E(h)1 = 1 + ∫ E(u)A1 du ≤ 1 with integration from 0 to h. Thus each later node discrepancy is bounded in magnitude by the maximum current discrepancy. At every integer tick the bias-removed filter recurrence is a convex average of the previous filter and a current corner. The joint maximum over 40 states and four lagged readings therefore cannot increase. It is exact for the entire future if the instant of restart is included. This gives the separate Kelvin test and a whole-second bisection. Nonzero residual heat cannot disappear exactly at finite time because the exponential is invertible.

For the complete cycle in XYZ, use the prefix bound at the restart itself. The calculated 355 s and 425 s pass it. One second earlier the actual initial vector exceeds 1 nm. For these histories the norm decreases after the first 96.0041 s of unforced residual evolution. Every still earlier 256 s comparison interval includes some elapsed time between 96.0041 s and that failing time, so the quoted integer waits are minimal.

## A single restart versus continuous repetition

With unchanged duration T and the same wait W after every cycle, a run with n previous copies has residual

    dₙ(t,W) = Σₖ₌₀ⁿ⁻¹ d(t + W + k(T+W)).

For any stable network M(t₀+W)/[1−exp(−λ₁(T+W))] is sufficient for every n and every pixel. Under L > R there is a sharper equality. Integrate the positive cross-derivative inequality above over v to infinity to obtain d(s)ᵀd(u) > 0 for all s,u ≥ t₀. Adding a prior cycle therefore increases the norm. Differentiating the squared norm of the sum with respect to t or W gives a negative sum of the same cross terms, with positive multipliers 1 or k+1. The exact supremum over all repeats and pixels is

    ‖ Σⱼ aⱼ exp[−λⱼ(t₀+W)] / [1−exp(−λⱼ(T+W))] ‖.

This function decreases with W. Bisection over integer seconds gives the [wait table](README.md). At the one-repeat 1 nm waits, the limiting norms would be 1.020373 and 1.013324 nm. The all-repeat thresholds are reached only after allowing the additional 3 s and 2 s respectively. Different programmes, varying cooldowns, hardware hysteresis and evolving mechanical coupling require separate analysis.

## Interfaces

~~~python
rates, U, _ = physics.modes(net)
a = modal_amplitudes(net, U, terminal_rise_K)
upper_nm, axis_upper_nm = modal_tail(rates, a, wait_s + pixel_times_s.min())
sampled = timed_peaks(rates, a, wait_s, pixel_times_s)
once_s = minimum_wait(rates, a, pixel_times_s.min(), tolerance_nm)
series_s = repeated_wait(rates, a, pixel_times_s.min(), cycle_s, tolerance_nm)
state_s = thermal_wait(net, rates, U, terminal_rise_K, corner_ids, lags_s,
                       terminal_bias_removed_K, tolerance_K)
~~~

The target here is residual XYZ displacement. To bound height changes one also needs surface regularity and support for every displaced sample. With an independently valid lateral Lipschitz bound G on the interpolated terrain, absolute height difference is at most G‖dXY‖ + |dZ| at each time. A small displacement alone does not bound an unresolved step crossing.
