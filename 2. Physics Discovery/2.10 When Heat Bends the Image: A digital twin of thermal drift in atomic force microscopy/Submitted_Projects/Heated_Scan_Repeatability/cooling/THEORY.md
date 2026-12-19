# A sharp mechanical limit and an ideal thermometer recovery bound

## 1. What remains hidden

Use the six-contrast model in [ROBUST.md](../cycles/ROBUST.md). Let C be the known positive diagonal heat capacity, H the nominal passive conductance matrix and U the generalized eigenvectors with UᵀCU = I and HU = CU diag(λ). A fixed multiplier r in [0.95,1.05] scales all thermal rates. The prior forcing may have unknown nonnegative stage strengths in the declared box. Let x be the terminal temperature rise, c = UᵀCx and dⱼ = rλⱼ. Let D map temperatures to six contrasts and A map those contrasts to three signed expansion components.

Each permissible mechanical matrix is A + Δ, where |Δₖᵢ| ≤ Eₖᵢ = |Aₖᵢ|/20 independently. It is fixed during the history, wait and next scan. The same matrix operates in the cold comparison. Changing Δ changes neither the thermal state nor any thermometer observation. This is true even with complete precise temperature data and arbitrarily many calibration programmes that observe only temperature. Direct motion measurements or information linking mechanical and thermal parameters would change the problem.

Prior and cold runs have identical forcing from restart onward. Subtract their linear equations to remove that forcing. At extra ambient wait w and local exposure time t, define the six-component row

    g(w+t) = Σⱼ cⱼ exp[−dⱼ(w+t)] (UᵀD)ⱼ.

The XYZ difference in a common, unre-zeroed frame is g(w+t)(A + Δ). A new origin subtracted at restart would yield a different expression. The expansion coefficients are not assumed nonnegative.

## 2. Exact maximum over all 18 coefficients

For any row g define R(g) = max over Δ of ‖g(A + Δ)‖₂. The exact formula is

    R(g) = ‖ |gA| + |g| E ‖₂.

All absolute values inside the norm are componentwise. The triangle inequality gives the upper bound on each axis. Taking Δₖᵢ = sign(gₖ) sign((gA)ᵢ) Eₖᵢ attains every axis bound at once. Either sign can be used at zero. A uniform +5% gain is one legal alternative but can be less extreme when signed thermal contributions cancel.

For each w, let P(w) be the maximum of R(g(w+t)) over all scheduled exposure centers. The worst-case last unsafe wait is well-defined for every positive tolerance L, since every decay rate is positive. Put

    B = 0 if no nonnegative integer w has P(w)>L,
    B = 1 + max {w a nonnegative integer with P(w)>L} otherwise.

Then every allowed mechanical matrix passes every exposure of every restart at or after B. If B>0, the maximizing exposure at B−1 supplies one fixed allowed matrix for which that restart fails. No mechanical matrix needs to maximize every exposure simultaneously. A universal guarantee must hold for each matrix at each exposure. One counterexample suffices. This explains why the exposure-wise support calculation is exact despite the physical coefficients being fixed across time.

An oracle knowing the thermal state and clock but lacking direct mechanical information can choose B. A universally valid thermometer rule cannot certify an earlier **all-later** wait. Its complete observation record up to the proposed earlier tick is identical for the failing matrix and the actual one. A rule using only those observations must give the same answer on both. This argument also applies to a randomized rule that requires certainty for every realization of its randomization. It does not give the same lower bound for a procedure allowed a nonzero population error rate.

## 3. How the implementation avoids a monotonicity assumption

Order modes by increasing actual decay rate. Write bⱼ(s) for their individual contributions to g(s), and Gₖ(s) for the corresponding partial sums. Since R is a supremum of seminorms it is subadditive and positively homogeneous. For every h ≥ 0, define uₖ = exp(−dₖ h), followed by a final zero. Then

    g(s+h) = Σₖ (uₖ − uₖ₊₁) Gₖ(s)
    R(g(s+h)) ≤ exp(−d₁h) maxₖ R(Gₖ(s)).

The same argument for every shorter prefix proves that the prefix maximum cannot increase. [floor16.py](floor16.py) uses ordinary floating point to propose the first waiting time where that envelope passes at the earliest exposure. It then checks the entire prefix maximum with outward bounds. This proves all later times safe. The envelope alone need not be tight.

The solver works backward from that certificate. It tests the first center, then encloses the remaining exposure times in groups using the monotonicity of each exponential separately. A certified upper below or equal to L accepts the group. A certified lower above L produces a single signed coefficient choice and an actual failed exposure. Otherwise, the group is split until the ambiguity resolves or just one center remains. An inconclusive tie at working precision raises an error. The first violating wait encountered is B−1. No extrapolation from a passing first pixel and no arbitrary truncation of later waits is required.

The solver uses 48-digit directed decimal arithmetic for each bound, expanding correctly rounded exponentials outward by one representable decimal step. Inputs are the supplied binary64 rates, basis, terminal modal temperatures, load geometry and exposure times interpreted as exact numbers. The coefficient fraction 0.05 is the decimal 1/20. The witness signs are stored in the order of the six rows and three columns of A. The pointwise peak and witness display numbers use ordinary binary64 and do not decide the answer. This certifies the modal problem supplied to the evaluator. It does not enclose upstream measurement errors, eigensolver errors or integration errors unless separately bounded.

## 4. What exact thermometry alone could recover

Assume that all thermal rates λⱼ are distinct, positive and known up to their common multiplier r, the slowest mode is strictly one-signed, and every mode appears on at least one measured corner. The [structural check](floor16.py) tests these properties for the supplied arrays. Suppose that no heat enters during the wait, that the terminal state is nonnegative, that the filter stays active at 1 Hz, and that its lag and constant offset are known. A cold baseline can determine that offset. Require exact temperature readings for the following sufficiency result.

At times n=0,1,… after the final heating history, let yₙ be the baseline-subtracted lagged output of a chosen thermometer. Its known lag coefficient is α. For n≥1 the instantaneous corner rise is

    xₙ = (yₙ − α yₙ₋₁)/(1 − α)
       = Σⱼ U_corner,j cⱼ ρⱼⁿ,    ρⱼ = exp(−r λⱼ).

Each equation uses only two successive readings. The initial filter state can contain arbitrary carried heat. No zeroing at the start of the wait is required.

Consider two candidate thermal states and clocks consistent with the same first 80 updates. Subtract their de-lagged records. At each corner this is a sum of at most 80 distinct geometric terms with nonzero poles after equal poles are combined. If the union has m poles, the first m zero samples form a Vandermonde system times a nonsingular diagonal matrix of the poles. Every coefficient of the difference therefore vanishes. The two noiseless sequences agree forever.

Choose the first mode's sign positive. For every nonzero nonnegative x, c₁ = U₁ᵀCx > 0. The first mode is thus visible at every corner. Its pole is strictly the largest one present in each case. Equality of the sequences forces those largest poles to coincide, which fixes r. An identically zero sequence implies the zero state by the same reasoning. Once r is known, 40 updates at each corner suffice to recover the 40 modal products there. Visibility across corners recovers every cⱼ. The source strengths and the previous programme need not be reconstructed.

This proves identifiability rather than merely counting equations. A constructive ideal procedure finds the minimal linear recurrence for the exact corner samples, takes the largest visible pole to recover r, and then solves the known-rate Vandermonde system. If r is known from the outset, use 40 updates. If the output offset is constant but unknown and no cold baseline is available, difference successive de-lagged values once more. This multiplies each nonconstant term by ρⱼ−1 and removes the offset. Then 81 updates suffice for the unknown-clock argument. In all cases count the terminal sample y₀ separately.

**Numerical limitation.** Exact distinctness guarantees no well-conditioned inverse. Fast modes can vanish to machine precision, and very close poles make the Vandermonde system nearly singular. A per-reading error ε can become as large as ε(1+α)/(1−α) under de-lagging before any inversion. A fixed baseline error and independent time-varying errors are different assumptions. No policy should invert these matrices on noisy data and present the result as a certified bound without an additional uncertainty proof.

## 5. Lower and upper bounds on recoverable seconds

Use F for a certified causal thermometer rule and W for the minimum possible uniformly safe all-later release time on the given history. With I exact update ticks sufficient for identification, run F while waiting. If it has not fired by I, recover the state and clock in principle and release at max(I,B). Thus

    B ≤ W ≤ min(F,max(I,B)),
    max(0,F − max(I,B)) ≤ F − W ≤ F − B.

This is a joint constructive policy in the ideal measurement model. It never needs future temperatures to certify a past release. A separately budgeted computation delay would increase I accordingly. At B≥I the lower and upper bounds coincide. A separately verified same-input rule G gives another constructive upper bound on W through min(F,G) even when ideal identification is unavailable.

With E an empirical trigger and K the release with all parameters known,

    F−E = (F−B) + (B−E),        B−K ≥ 0.

Only F−B can be recovered while retaining uniform protection. B−K is the price of not measuring mechanical coefficients at that state. B−E is signed because an empirical rule can be either faster or slower. Report max(0,B−E) separately when counting the empirical releases that no uniformly safe thermometer policy can match. Average the paired quantities only after per-history calculations. The earlier difference between two cohort means cannot by itself identify the mechanical price.

**Scale check.** On one pure slow mode let M₀ be the nominal XYZ gain and M₊ the box support. For unclipped positive continuous threshold crossings the difference in wait is log(M₊/M₀)/(r λ₁). The nearly sharp old-pulse NE gains 52.948 and 49.393 nm/K in the nominal-clock mechanical comparison imply approximately 9.7 s at r=1 and 1/λ₁≈139.015 s. Whole-second rounding can change a difference by less than a second. This is an illustrative limiting case. It cannot be used as a lower bound on a mean over arbitrary heater histories or subtracted from the roughly 10.6 s empirical gap.
