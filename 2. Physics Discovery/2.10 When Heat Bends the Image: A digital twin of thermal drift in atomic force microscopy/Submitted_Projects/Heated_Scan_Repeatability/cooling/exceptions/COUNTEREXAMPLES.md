# Two observational collisions at a thermal restart decision

**Question.** Can a controller distinguish a supported restart from a violation using its available inputs? At a chosen decision tick let O contain the heater knots, cold baseline and the permitted thermometer prefix. If O is identical for two worlds with different 1 nm labels, any deterministic decision δ(O) is identical. A randomized controller with the same observable inputs has the same conditional release probability p in both. Releasing risks a false pass in the hot world. Deferral gives up an available restart in the other. With equal prior odds and a forced binary answer, the average error on that pair is 1/2. This is a pointwise statement at that tick, with no assertion about population frequencies or later observability.

Here the thermal network is [physics.py](../physics.py). Write C for the diagonal heat capacities, H for the conductance matrix including both external losses, S for the programmed stage contacts and P for the signed XYZ loads. The nominal unforced transition is E(t) = U diag(exp(−λt)) Uᵀ C, where HU = CU diag(λ) and UᵀCU = I. The first pixel is at t₀ = 96.0041015625 s. The displacement due to residual heat x at restart is Pᵀ E(rt)x for a common rate multiplier r. The next forced trajectory cancels when compared to the same cold-start programme.

## 1. An uninstrumented mount pulse

Consider two histories that agree until the release tick. In the second add an idealized instantaneous temperature jump Δ e₃₉ at mount node 39, just before reading the corners. This is an initial-condition perturbation, equivalent to depositing Q = 2.075 Δ joules in the mount's lumped capacity. Set the mechanical map and rate to their nominal values. No electronics failure is needed.

The four observed nodes are 0, 8, 27 and 35. The corner selection matrix R satisfies R e₃₉ = 0 exactly. Their new temperatures and their carried 1 Hz lag-filter updates are unchanged. Every earlier sample is unchanged as well. The extra source has no entry in the programmed-stage trace. The observation prefixes agree even if the controller sees the entire earlier heating log.

The displacement changes at the first pixel by Δ times

    v = Pᵀ E(t₀) e₃₉
      = (−0.395551183, −0.887303661, +0.133945490) nm/K
    ‖v‖₂ = 0.980668099 nm/K.

For an equilibrated system with an all-zero command and baseline readings, both the NE and the combined policy release immediately. Choosing Δ = 1.1/‖v‖₂, about 1.121684 K or 2.327495 J, changes a zero residual to 1.1 nm without changing a single input.

The construction also works at a controller's first legitimate release on a nontrivial history. If that history has first-pixel displacement d with norm at most 1 nm, choose Δ = 2.1/‖v‖₂. This corresponds to 4.443399 J. The reverse triangle inequality gives ‖d + Δv‖₂ ≥ 2.1 − 1 = 1.1 nm. No alignment with d is needed. The controller sees the same entire prefix at the original decision and can issue the same release. Future corner observations can change. The two histories are not claimed to be identical after the decision tick.

An instantaneous jump is a mathematical idealization. A finite-duration source strictly before the tick can propagate to corners in this connected network. With a nonzero finite uncertainty budget the onset can approach the decision tick, driving the corner discrepancy to zero by continuity while maintaining a strict displacement violation. Exact equality in the construction above requires the initial-condition jump or a measurement gap.

### A conservative extra-energy allowance

Let gⱼ = C₃₉ U₃₉,ⱼ and W = UᵀD, where P = DA is the [six-contrast factorization](../../cycles/ROBUST.md). Each signed entry of A may vary by 5% and the common decay multiplier is at least 0.95. For one kelvin deposited at the mount, all later raster exposures, including deposits of any earlier age, satisfy the triangle bound

    Kₘ = Σⱼ |gⱼ| exp(−0.95 λⱼ t₀) ‖ |(WA)ⱼ| + 0.05 (|W| |A|)ⱼ ‖₂
       = 4.49458012945 nm/K.

Absolute values inside the norm are coordinatewise. Every older deposit has an additional decay factor ≤1 in each mode. Summing contributions and dividing by 2.075 J/K yields 2.166062713 nm/J, rounded upward to **2.167 nm/J**. The actual nominal first-pixel response above is much smaller. The conservative bound includes load uncertainty and drops cancellation. It is a sufficient margin for an independently known total mount-energy budget. The conversion from joules assumes the stated mount capacity. A rate change arising from uncertain heat capacity needs an independently justified conversion.

Linearity separates stage and mount contributions. The nonnegative thermal semigroup and a functioning positive filter imply that a nonnegative mount contribution cannot lower the corner reading compared with its stage-only value. Thus a valid stage-only sensor bound can still upper-bound that component, and the mount allowance is added separately. When probe continuity is unverified, use the independent command bound if supported. A rank statistic over the probes cannot recover an unbounded missing source.

## 2. Lost filter memory at the last heater tick

This example uses the [frozen reader's initial decision](../rescan15.py). At extra wait w = 0 it receives the heater schedule, its cold baseline and the current four readings. The hot-period probe samples preceding the terminal tick are not passed to the policy. With the entire hot-period thermometer history, the following pair could be distinguished. This restriction is different from the first construction.

Take a nonnegative unit-height linear trapezoid with knots (0,0), (20,1), (35,1), (65,0), (155,0). Fix r = 1.05 and nominal mechanics. Write hⱼ = r λⱼ, b = Uᵀ S. For t ≥ 65 s, the terminal modal amplitudes for a unit command and nominal source strengths have the closed form

    zⱼ(t) = (r bⱼ / hⱼ²) Σᵢ Jᵢ exp[−hⱼ(t−sᵢ)]
    s = (0, 20, 35, 65),    J = (1/20, −1/20, −1/30, 1/30).

Here J contains the jumps of the command slope. Integrating each ramp against the exponential gives polynomial terms which cancel since ΣJᵢ = ΣsᵢJᵢ = 0. Define the first-exposure vectors pⱼ = Pᵀ Uⱼ zⱼ(155) exp(−hⱼt₀). In increasing rate order, the [partial-sum identity](../../cycles/THEORY.md) gives

    G = ‖Σⱼ pⱼ‖₂ = 0.444365499331 nm/K
    M = maxₖ ‖Σⱼ≤ₖ pⱼ‖₂ = 0.444365834452 nm/K.

Indeed, the later factors exp(−hⱼt) decrease with j, so later vectors are nonnegative combinations of the prefix sums with total weight at most one. Thus M bounds all later displacement magnitudes from the unit-height history.

Use the same peak A₀ = 1.04/M = 2.34041395483 K in both worlds. Choose the 36 source multipliers all 0.95 in one and all 1.05 in the other. These are deterministic endpoints of the source box. The low case has every subsequent displacement at most 0.95 A₀ M = **0.988 nm**. The high case reaches 1.05 A₀ G = **1.091999 nm** at the first exposure. Identical subsequent forcing within each repeat-versus-cold comparison suffices.

### Equal nonzero measurements

Let x be the four physical corner rises at the terminal tick for nominal source and peak A₀. For each channel, α = exp(−1/τ) with lags 1.2, 1.9, 2.6 and 3.3 s. A normal tick uses y = α m + (1−α) x_current with pre-update memory m.

Suppose the high case loses all its filter memory just before the last update. The low case loses part of its memory, leaving the following nonnegative remainder. Use componentwise operations.

    m_high = 0
    m_low  = 0.10 (1−α) x / α
    y_low  = α m_low + (1−α) 0.95 x = (1−α) 1.05 x = y_high.

These are actual losses in both cases. The retained amount in the low case is less than the last intact 1 Hz contribution alone. That contribution is a lower bound on intact memory because all earlier terms are nonnegative.

| Probe | x at terminal tick, mK | Retained low memory, mK | Lower bound on intact low memory, mK | Common reading above baseline, mK |
|---|---:|---:|---:|---:|
| SW | 5.3791 | 0.6998 | 2.9138 | 3.1934 |
| SE | 23.5405 | 1.6306 | 9.2585 | 10.1149 |
| NW | 5.2638 | 0.2469 | 1.6104 | 1.7647 |
| NE | 27.1064 | 0.9594 | 6.8109 | 7.4406 |

The same cold baseline and fixed output biases preserve equality in raw units. The NE upper factor would report at most 54.865 × 0.007440556 = **0.40823 nm**. Adding the separate 3 mK allowance with zero actual extra offset still yields only 0.57283 nm. The combined controller takes the smaller of the heater bound and the carried four-probe minimum. Its computed value cannot exceed the NE term. Both policies would release. The independently valid heater envelope must be at least 1.091999 nm since that physical case is included. A sensor reset invalidates the minimum without invalidating that envelope.

An independent consistency check might reject both records as implausible. It cannot assign different true labels to identical inputs. No probability is assigned to these constructed memory losses. With a shared post-update zeroing instead, all four outputs can simply read their baselines, another exact but easier-to-flag collision.

### Testing the reading against the command

For fixed thermal rate r, let x_c(t) be the predicted physical corner rise with nominal source strengths under the logged command. Because the thermal transition is nonnegative, a 5% source box guarantees at least 0.95 x_c(t) under any allowed set of strengths. An intact 1 Hz lag state starting at equilibrium thus obeys

    y_c(t) ≥ 0.95 (1−α_c) [x_c(t) + α_c x_c(t−1)].

All omitted terms are nonnegative. For the particular r = 1.05 fixture, the NE contribution from the final update alone is (0.95/1.05) × 7.440556 mK. The preceding update adds at least exp(−1/3.3) × 6.810916 mK from the table. Their sum exceeds 11.75 mK. A measured upper value of 7.440556 + 3 mK is inconsistent. This flags a disagreement with the model or history. It does not locate the fault. Retain the command-only bound only if the command and model have independent support.

If the rate is unknown, minimize conservatively across its range. Let u(t) be the nonnegative stage command, zero before the supported start. Let k_c(a) be the c-th entry of E(a) C⁻¹ S, nonnegative by the heat equation. The change of variables a = r(t−s) in the forced solution gives a lower bound for the actual corner temperature

    L_c(t) = 0.95 ∫₀^{1.05t} k_c(a) min_{0.95≤ρ≤1.05} u(t−a/ρ) da.

Take the minimum over both ends and all enclosed knots of the piecewise-linear command at each age. A coarser certified calculation can set the input on each age interval to the minimum over that entire interval and rate range, then integrate the exponential kernel exactly. Use (1−α_c)[L_c(t) + α_c L_c(t−1)] as the two-tick lower check, or include earlier terms with their corresponding powers of α_c. Do not reuse the known-rate numerical cutoff. The uncertain-rate formula was derived here without a numerical evaluation.

### Separating the amplitude range from the failure

The paired peak is below the 3–15 K range in [the random-design specification](../../cycles/histories/heaters15.md). The analytical heater envelope covers arbitrary nonnegative prior commands in its model. The paired peak was chosen to straddle 1 nm and cannot support any statement about prevalence. As a check on relevance, keep the high case, the same times and the same complete pre-update reset but set the peak to **3 K**. By linearity the first displacement is 3 × 1.05 G ≈ **1.400 nm**, while the NE estimate scales to 0.4082261 × 3 / A₀ < **0.524 nm**. That single example has an in-range programmed amplitude and duration. Its electronics remain outside the carried-filter assumption. This rescaling is not a claim of a straddling pair at 3 K.

## Reproduction and limits

[check.py](check.py) uses the fixed model and the six-load factorization, with digests checked before calculating. It evaluates only analytical coefficients and finite sums, using double precision with one CPU thread. The retained [receipt](arithmetic.txt) reports the exact input scale, both bound checks and the memory inequalities. Reproduction in the local scientific Python environment uses `python -IB check.py` with permission to set low process priority. No estimator fitting, trial execution or observation archive is needed.
