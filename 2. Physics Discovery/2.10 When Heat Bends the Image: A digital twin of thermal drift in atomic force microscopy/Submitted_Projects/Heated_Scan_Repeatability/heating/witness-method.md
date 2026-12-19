# A necessary wait from an entire noisy thermometer record

**Purpose.** A sufficient controller may wait longer than the known-thermal-state mechanical floor B. To prove some of that gap unavoidable, exhibit another apparatus inside the declared calibration box that gives the operator exactly the same observations and violates the 1 nm requirement at a later restart. This is an evaluator-only test. Neither a hidden parameter nor the counterexample enters the release policy.

## What a successful witness proves

The heater programme ends at integer H. The input Y contains the four baseline-subtracted corner readings at **every** tick 0 through H+W, including the initial cold tick, all heating, holds, the programmed cooling and the additional wait. The unknown measurement errors are bounded independently at each tick in the sense of a deterministic rectangular uncertainty set. No probabilistic independence is required. The box applies **after** baseline subtraction.

For fixed candidate clock r, let Fᵣ be the filtered four-corner response to the 36 source multipliers x. If

    0.95 ≤ r ≤ 1.05,  0.95 ≤ xᵢ ≤ 1.05,
    |Fᵣ x − Y| ≤ e  at every tick and every channel,

then Y − Fᵣx is a legal error sequence for that apparatus. Use one clock and one source vector for the whole history. Mechanical coefficients do not enter Fᵣ. For the first exposure at an integer extra wait w ≤ W, let g be the six signed thermal contrasts of the residual state after w+96.0041015625 seconds. The same future heater forcing in the restarted and cold runs cancels. With nominal mechanical map A and E = 0.05|A|, the exact worst displacement is

    ‖ |g A| + |g| E ‖₂.

If this exceeds 1 nm, choose one fixed mechanical corner Δₖⱼ = sign(gₖ) sign((gA)ⱼ) Eₖⱼ. A sign at zero is arbitrary. The chosen apparatus passes the complete observation test and fails this exposure. Every causal rule guaranteeing the entire box and **all later integer restart waits** must therefore withhold approval through w. At any earlier candidate time its observation prefix is identical, and the later wait w is covered by that promise. Requiring agreement through W even when w < W makes the search more restrictive.

Let L = max(B, 1 + largest verified violating w), taking L = B if none was found. If W is a claimed guaranteed release, the information loss beyond ideal knowledge is at least L−B and at most W−L additional seconds are recoverable. L > W requires an investigation of the controller, arithmetic and common model. Failure to find a witness is inconclusive. A promise about just one isolated start, a probabilistic risk allowance, a known sinusoidal error law or a second independent sensor channel would change this argument.

## Search and verification

[witness19.py](witness19.py) receives the established nominal 40-mode dictionary, with source nodes 0–35, corner order SW, SE, NW, NE and the original 1 Hz lag constants. The initial thermal and filter states are cold. The nonnegative stage input has integer knots and is linearly interpolated. The common clock scales the decay and drive. No new heat enters during the wait.

For each proposed clock, integrate the unit-drive modal response and apply the four positive lag filters. This supplies Fᵣ and the source-to-terminal-mode matrix Cᵣ. At wait B form the 36 by 6 map

    Lᵣ = Cᵣᵀ diag(exp(−r λ (B+t₀))) Uᵀ D.

Choose a mechanical corner reinforcing the signs at the anchor source and maximize the displacement projected in its current direction. This linear objective avoids searching all 2¹⁸ corners. The proposal is deliberately incomplete. It can miss other directions, other clocks and violations after the first exposure.

Use one bounded dual-simplex LP at a time. Start with spaced observations, knot rows and the largest positive and negative normalized residuals per channel. On each solve, intersect the segment from the supplied anchor to the proposal with **all** measurement inequalities. Add up to 48 of the largest remaining violations for another solve. The LP and full segment screening include small inward search margins. Evaluate the cheap first-exposure support for all integer waits B through W, sort the best proposed violations by decreasing wait and excess, then verify the strongest first. Optional clock alternatives share the same total solve cap. The true clock goes first. Binary64 proposals sit just inside the exact decimal parameter endpoints.

**No LP result is accepted directly.** The verifier separately rebuilds the candidate state from the stage waveform, without using the LP matrix. For k = r λ, one exact step uses a = exp(−k), h = (1−a)/k, b = (1−h)/k and

    zᵢ₊₁ = a zᵢ + (h−b) uᵢ + b uᵢ₊₁.

The signed source loading r Uᵀ(S ⊙ x) is applied to these unit responses. Explicitly enclose each corner projection and then the recurrence yᵢ₊₁ = αyᵢ + (1−α)Tᵢ₊₁ with α = exp(−1/lag). The check rejects if **either endpoint** of a response interval leaves its allowable measurement interval. It then encloses the first-exposure contrast and checks a conservative lower bound for one fixed mechanical sign matrix with the existing floor helper. No fitted tolerance or optimizer residual enters acceptance.

The implementation uses 48-digit directed decimal operations for exponent arguments and step weights, and rounds elementary array operations outward using adjacent binary64 values. This assumes ordinary IEEE arithmetic, preserved subnormals and the supplied nominal basis, rates, source weights, load map, clock and recorded values interpreted as exact binary inputs. It does not enclose uncertainties in an upstream eigensolver, the apparatus definition or real readout calibration.

## Why ordinary sine errors may give little extra delay

For a fixed-clock uniform gain increase d, all true positive readings T multiply by 1+d. An unchanged record T+η requires d ≤ min over positive T of (e+η)/T as well as the source box. If a 1 mK sinusoid with 0.037 rad steps reaches a sampled trough within 0.0185 rad while the probe rise exceeds 1 K, that sample restricts d to roughly 1.72 × 10⁻⁷. Even an old pure 139 s decay would then shift its continuous crossing by only about 0.000024 s. This bound concerns that single scaling direction. Signed changes between source locations or a different clock can be much less visible. Repeated near-saturation can make a large improvement difficult to witness without demonstrating that it is impossible.

**Separate stress design.** Predeclare a fixed clock, an interior source x₀, the entire command and a common window through the full waiting horizon. Seek a direction v with x₀ ± v both inside the box and |Fᵣv| ≤ e. A common record Fᵣx₀ then corresponds to two exact worlds, with errors of opposite sign. For an explicit numerical example, enclose both worlds and choose a representable common reading in the intersection of their error tubes at every tick. Verify each world's feasibility separately. A hidden alternative can also be sought against a noiseless anchor with allowance 2e before constructing a midpoint with allowance e. The larger allowance is **never** valid for the final decision. Preserve these constructed stresses separately from ordinary or randomized panels. Their frequency says nothing about actual drift prevalence.
