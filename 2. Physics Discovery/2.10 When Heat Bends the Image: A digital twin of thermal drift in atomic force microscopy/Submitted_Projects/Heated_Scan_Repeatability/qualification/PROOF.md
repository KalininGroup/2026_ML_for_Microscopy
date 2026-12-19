# What a command-normalized thermometer trace can disprove

## Scope

Write C for the diagonal capacity matrix, H for the conductance matrix including external losses, and S for the stage-contact vector in [the 40-node source](../cooling/physics.py). The calibrated class obeys

    C x′ = r(−H x + f u),    0.95 ≤ r ≤ 1.05,    0.95 S ≤ f ≤ 1.05 S.

The fixed vector f may vary by site. This uncertainty does not modify H. A genuine change of contact can modify both H and f and is a distinct fault. The initial rise and all four filter states are zero. The known command u is nonnegative, zero before tick 0, u₀ = 0, and linear between adjacent integer-second samples. The c-th channel reports a lagged rise

    y_c(k) = α_c y_c(k−1) + (1−α_c) x_c(k),    α_c = exp(−1/τ_c),

with τ = (1.2, 1.9, 2.6, 3.3) s at nodes (0,8,27,35). Let e bound the absolute error of each measured rise after baseline subtraction, simultaneously over all channels and ticks. There is no independence or stochastic noise assumption. Model coefficients, heater calibration, lag and timing must be supported independently.

## Why accumulated readings are ordered in the thermal rate

Put E(a) = exp(−C⁻¹ H a). It is nonnegative entrywise because −C⁻¹H has nonnegative off-diagonal entries. For a nominal source, let k_c(a) be component c of E(a) C⁻¹ S. Change variables from time to thermal age in the forced solution. With u zero before the start,

    x_c(k) = ∫₀^∞ k_c(a) u(k−a/r) da.

Fix n and a. Put s = n−a/r. For s < 0 the sum of delayed inputs through n is zero. For s = j+θ ≥ 0 with j an integer and 0 ≤ θ < 1, linear interpolation and u₀ = 0 give

    Σ_{k=1}^n u(k−a/r) = Σ_{i=1}^j u_i + θ u_{j+1}.

At j = n, θ is zero and no future input enters. This expression is continuous and nondecreasing in s, with slope u_{j+1} ≥ 0 between integers. As r increases, s increases. Integrating against the nonnegative kernel proves that the nominal cumulative raw temperature A_c(n,r) is nondecreasing in r for every prefix, including after cooling begins. The lagged cumulative response

    B_c(n,r) = Σ_{k=1}^n y_c(k)
             = (1−α_c) Σ_{p=0}^{n−1} α_c^p A_c(n−p,r)

inherits the same property. It holds for every nonnegative heater sequence on this clock. It does not imply that a single cooling reading rises with r. The cancellation uses the common rate multiplier on both the thermal operator and the forcing. Changing one of these alone needs a new argument.

Let U_n = Σ_{i=1}^n u_i. When U_n > 0 the cumulative corner temperature divided by U_n is a dimensionless response. For a completed programme with zero endpoints the command sum is exactly its integral in K·s at 1 Hz. During heating it is the discrete command sum. The delayed-input identity gives the rate-independent ceiling

    B_c(n,r) ≤ (H⁻¹ S)_c U_n.

For a finite programme and a complete infinite cooldown the inequality becomes equality, since the delayed-sample sum tends to the total command sum, the lag kernel has unit sum, and ∫₀^∞ E(a) C⁻¹ da = H⁻¹. This is a normalization identity. The finite-time gate below uses no unobserved remainder. A finite prefix cannot be treated as fully cooled.

## Checking all windows without fitting an apparatus

Let M_n denote the measured cumulative lagged rise on one channel. A cell [l,h] encloses the unknown r. For a window m+1 through n, the nominal true sum at a fixed r is B(n,r) − B(m,r). The actual window sum lies between 0.95 and 1.05 times this quantity because each individual heater contact contributes nonnegatively at every tick. Monotonicity at the two ends of the window gives the necessary inequalities

    M_n − M_m ≥ 0.95 [B(n,l) − B(m,h)] − (n−m)e,
    M_n − M_m ≤ 1.05 [B(n,h) − B(m,l)] + (n−m)e.

For m = 0 and U_n > 0 divide by U_n to recover the normalized command check. Without division the same inequalities handle ambient intervals. The allowance grows linearly in the window length because all errors may point in the same direction.

For each channel and cell, initialize two extrema to zero. At tick n exclude the cell when either

    M_n − 1.05 B(n,h) − n e > min_{m<n} [M_m − 1.05 B(m,l) − m e],
    M_n − 0.95 B(n,l) + n e < max_{m<n} [M_m − 0.95 B(m,h) + m e].

Update the extrema after testing the current tick. This is equivalent to testing all contiguous windows through n, at constant cost per tick, channel and rate cell after obtaining the two endpoint predictions. The true rate must survive in a common cell for every channel and prefix. Any partition including both box endpoints is valid. A nonempty result is necessary, insufficient evidence for the true network, because different inequalities may be satisfied by different rates or source strengths within a cell.

The optional predictor in [screen.py](screen.py) uses the exact linear-ramp recurrence. For mode j let λ be its nominal positive decay rate, z = r λ and b its nominal modal input. For one interval the update is

    w₁ = (z − 1 + exp(−z))/z²,     w₀ = (1−exp(−z))/z − w₁
    state_new = exp(−z) state_old + r b (w₀ u_old + w₁ u_new).

Reconstruct the four corners and update the 1 Hz lag filters. The cumulative lower and upper predictions at tick n are widened by n times an arithmetic allowance. Both window endpoints receive their own outward padding. This default numerical margin is an implementation safeguard, without a formal interval-arithmetic validation. The first-tick bound below uses exact fractions independently.

If the delivered command is uncertain, a separate analytical extension requires independently justified nonnegative lower and upper command sequences on the same interpolation clock. Evaluate each lower cumulative endpoint at the lower command and each upper endpoint at the upper command. Nonnegative kernels preserve both inequalities. In particular the lower window becomes 0.95 times the lower prediction at n minus 0.95 times the upper prediction at m. Use the converse pair for the upper window. This extension does not justify an unknown delay or hidden transitions between ticks. The supplied full-trace code assumes a known command.

## An exact first-tick contact test

For the cold linear input u(t)=h t on [0,1], loss of SW contact is represented by γ in [0,1]. Replace S₀ by γ S₀ in the stage forcing and in the loss diagonal of H, while preserving all lateral links. At γ = 1 the model is nominal before source and rate uncertainty. The source strengths still admit independent 5% relative perturbations.

Three orderings reduce this single-tick problem to coefficient bounds.

1. At fixed clock and graph, all positive source kernels imply that the minimum and maximum are achieved with every source multiplier 0.95 or 1.05, respectively.
2. For this increasing ramp each physical temperature at the first tick increases with r by the thermal-age representation. This does not require cumulative observations.
3. With every source multiplier at 1.05, the vector with every component 1.05 u(t) is a supersolution. At that upper input, increasing γ adds a source proportional to Δγ S₀ [1.05 u(t)−x₀(t)] ≥ 0 in the difference equation. Its response is nonnegative. Therefore a ceiling computed at γ = γ_max covers every smaller retained contact even though the sink also changes.

For each endpoint graph put P = I − C⁻¹H/4. In [first_tick.py](first_tick.py) all entries and row sums are checked using the exact decimal coefficients. P is nonnegative with row sums at most one. Let b = C⁻¹S for that graph and let g be the common endpoint source factor. Expanding exp(−r C⁻¹ H s) = exp(−4rs) exp(4rsP) gives the first lagged SW response per kelvin of command rise,

    y_SW(1)/h = (1−exp(−5/6)) r g Σ_{m≥0} a_m (P^m b)₀,
    a_m = ∫₀¹ (1−s) exp(−4rs) (4rs)^m/m! ds.

The weights are nonnegative and sum to 1/2. For m = 0,…,10 use the degree-31 Taylor polynomial of exp(−4rs) as a lower bound. The integral of s^(m+j)(1−s) is 1/[(m+j+1)(m+j+2)]. The Taylor remainder has the correct sign for all nonnegative s. Each resulting weight is verified nonnegative. A rigorous upper bound restores all missing weight up to 1/2 at maxᵢ bᵢ because P is substochastic. Odd and even Taylor bounds enclose the lag factor. For another corner replace both the impaired contact and the observed node by that corner's index and substitute its lag. The final printed brackets round outward. The underlying comparisons use rational values without rounding.

At nominal contact the supported SW coefficient lies in [0.040822, 0.049434]. For γ ≤ 0.25 the upper coefficient is ≤0.024518. Therefore with a total error of 0.003 K the two measured SW ranges are disjoint whenever h > 0.006/(0.040822−0.024518). A 0.369 K increment suffices. At h = 0.5 K the 3 mK separation also holds for a common rate at most 0.5. The full comparison is in [the operator guide](README.md). With h = 0.05 K the supported lower signal is smaller than 3 mK. This first-tick lower test cannot then guarantee detection even of a zero reading.

## A different unmodeled heat input

An additional constant 0.005 W at SW for the entire first second adds a power term outside the rate scaling. Drop all positive return from neighboring nodes. The direct response alone adds at least

    (1−exp(−5/6)) × [0.005/(1.05 H₀₀)] × [1−exp(−1.05 H₀₀/C₀₀)],

where H₀₀ = 0.186444 W/K and C₀₀ = 0.1035 J/K. The upper rate gives the largest damping. This adds more than 12.262 mK to the lagged reading, which exceeds the room between the nominal limits plus twice the 3 mK error. This example uses a specific location and duration. A simultaneous unrecorded jump at a remote mount can instead be invisible until the next observation.
