# Commissioning check during a 20-second ramp

The operator is deciding whether to keep trusting a calibrated thermal model. If the thermometer history contradicts that model, withhold its restart estimate and investigate the command, the sensors and the mount. An alarm does not identify a unique cause. Finishing the ramp without an alarm does not certify the apparatus or an ensuing scan.

[Solver](ramp20.py) and [owner-side deterministic checker](check_ramp20.py) use the nominal 40-node setup with four lagged probes in SW, SE, NW, NE order. The intended deviations are a 10%, 25% or 50% **loss** at one measured contact, leaving fractions 0.90, 0.75 or 0.50 respectively. The retained fraction multiplies that contact's source and sink. This is a different question from the 25% *retained* example in [the startup calculation](../qualification/README.md).

## Inputs and output

~~~python
import ramp20
import check_ramp20

g = ramp20.prepare(m, bins=8, lp=True)
check_ramp20.check(m, g)
alarms = ramp20.predict(g, rises, error_K=0.001)
~~~

Pass the nominal dictionary m supplied by `rescan15.setup()`. The cold tick is excluded from rises. Supply verified baseline-subtracted values in K, shape (n,4) or (...,n,4), one sample at each second from 1 through n, with 1 ≤ n ≤ 20. The commanded rise is exactly 0.5 t K throughout. Each of the three output fields is the first contradiction tick or 21 for none on that prefix. A nonfinite value forces refusal at that tick. Count a missing read separately from a diagnosed contact fault. A short prefix with code 21 has not yet been tested through 20 s.

The absolute error allowance is simultaneous after baseline subtraction, including offset, bias changes and readout error. Use 0.001 K or 0.003 K only with that support. A nominal standard deviation is insufficient. The caller must check cold equilibrium, command delivery, instrument identity, sensor order, filter continuity, timestamp coverage and calibration before calling this routine. No controller gets hidden contact loss, actual rate, actual source gains or future readings. A complete case contains 80 post-baseline readings plus four cold values. Include elapsed measurement and processing time in an operational result.

## Three nested tests

- **point** checks each individual lagged reading against its tight supported range. During a nonnegative rising ramp every positive heater-site contribution is nondecreasing in the common thermal rate. A slower clock sees an earlier part of the ramp at each fixed thermal age. For the nominal lagged response matrix A(r), the exact limits before readout error are 0.95 A(0.95)1 and 1.05 A(1.05)1. This control already checks the first tick. Summing its per-tick inequalities implies the corresponding simple cumulative envelope on this rising ramp. No extra detection gain follows from adding that envelope.
- **common** also requires one fixed thermal rate compatible with all readings so far. It intersects the rate constraints over the four channels and all available times. The 36 source multipliers are still bounded separately at each reading. The rate is continuous across eight cells by default. Endpoints are used to enclose intervening values, not as the only possible rates.
- **signed** adds precomputed combinations of readings. These exploit the fact that the same 36 source multipliers must explain the entire history. Every proposed contrast is evaluated in both directions with an independent support calculation. These are necessary conditions for a common source vector. They are not a complete characterization of feasibility.

All three tests use exactly the same observation prefix. A later test includes earlier rejections. This nesting makes an earlier alarm possible by construction. The relevant evidence is the incremental number detected by each deadline and the time gained on paired cases, with invalid reads, clean alarms and misses counted explicitly. Absence of false alarms within the assumed uncertainty box is a consistency check on the implementation, not evidence of an instrument-level false-alarm probability.

## Nominal response and continuity between clock endpoints

Write Cx′ = r(−Hx + f u), with u(t) = t/2, a fixed clock multiplier 0.95 ≤ r ≤ 1.05 and fᵢ = Sᵢgᵢ at the 36 heater sites, where each gᵢ is fixed in [0.95,1.05]. The calibrated model fixes H. For the optional contact-loss templates only, the corresponding diagonal term in H is reduced along with Sᵢ. In both cases the nonnegative semigroup and increasing ramp give the clock monotonicity used above. The lag filters use the original 1 Hz recurrence from zero with time constants 1.2, 1.9, 2.6 and 3.3 s.

For the C-normalized thermal modes U and rates λ, the scalar modal factor at elapsed time t is

    f_λ(r,t) = [t − (1−exp(−r λ t))/(r λ)] / (2 λ).

Multiply by U_cj U_ij Sᵢ for channel c and source i, sum over j and apply the causal lag recurrence. This gives one entry of the lagged observation matrix A(r). In thermal-age coordinates,

    |∂²f_λ/∂r²| = ∫₀^{λt} s² exp(−r s) ds / (2 λ²)
                 ≤ min((λt)³/3, 2/0.95³) / (2 λ²).

The absolute modal load products times this upper bound, pushed through the same positive filter and multiplied by the squared cell width divided by eight, give an entrywise interpolation allowance R. The code uses the largest cell width. No single heat trajectory or assumption about the sign of an individual mode is needed.

## How directions are chosen

At each prefix, compute 12 public contact-loss templates at nominal gain and clock. For each template y*, let d = [A(1.05) − A(0.95)]1 on the prefix. The setup LP minimizes

    ‖A(1)g + η d − y*‖∞

over g in its 36-dimensional box and unrestricted η. A free approximate rate direction encourages a contrast across times or sensors instead of rediscovering an isolated low reading. Take the difference of the two sets of inequality dual multipliers as the proposed w and normalize its absolute sum to at most one. A failed solve or degenerate multiplier uses the template-minus-nominal vector instead. The approximate clock direction never enters the certificate. No solver status authorizes an alarm. The default setup requests 240 sequential one-thread LPs. Case inference uses no LP. With `lp=False`, signed equals common.

## Independent support and alarm rule

For a fixed contrast w on the preceding readings, the measured contrast is wᵀy. Its error is at most e‖w‖₁ ≤ e. At rate endpoint s let q = wᵀA(s). The extremal supported values are

    L_s = Σᵢ qᵢ − 0.05 Σᵢ |qᵢ|,
    U_s = Σᵢ qᵢ + 0.05 Σᵢ |qᵢ|.

The absolute value comes **after** combining the readings at each physical contact. This retains cancellation of shared gain errors. For an intermediate rate at fractional position θ in [l,h], require

    (1−θ)L_l + θ L_h − b − e ≤ wᵀy ≤ (1−θ)U_l + θ U_h + b + e,
    b = 1.05 Σ_k |w_k| Σᵢ R_ki.

This follows by interpolating a common gain vector's response and applying the support bounds independently at the two endpoints. Also form an independent outer bound by replacing q in the upper expression with w₊ᵀA(h) − w₋ᵀA(l), where w₊, w₋ are the nonnegative parts with w = w₊ − w₋. Reverse l and h for the lower expression. Entrywise monotonicity justifies this second bound throughout the cell. Ordinary individual rows use the same construction with basis-vector contrasts.

At each prefix intersect the affine inequalities in θ with [0,1] for each cell and the corresponding earlier constraints. Require the outer bounds as well. Reject if all cells are contradicted. Numerical safeguards include 10⁻⁸ K added to the declared readout error, a 10⁻¹¹ K tolerance for near-flat slopes and a 10⁻⁸ margin in fractional clock position. These are double-precision precautions, not directed rounding. A returned alarm is a model discrepancy under these conditions. Independent checks should retain the exact model, input allowance and observation prefix.

## Deterministic timing benchmark

For point alone, its guaranteed alarm time against a fixed local retained contact γ on this increasing ramp has a simple analytical characterization. Let L = 0.95 A(0.95)1 and F_γ = 1.05 A_fault,γ(1.05)1. The earliest ideal guarantee occurs at the first tick with any released component satisfying L − F_γ > 2e. The upper faulty reading is monotone in γ because the extra source-minus-sink term is proportional to 1.05 u − x_contact ≥ 0 at the maximal forcing. Hence F_γ never exceeds the nominal upper envelope. The all-high faulty gains, high rate and +e at all ticks simultaneously realize the latest possible escape from this pointwise lower test. If no inequality holds by 20 s, a pointwise miss is possible. Include the numerical pad in the detector-side allowance for a software-level guarantee. This argument uses a simultaneous box on the errors. A narrower specified error process need not attain that extreme.

## Ownership of checks

The separate checker uses direct physical-coordinate propagation of a 42-state augmented matrix and predetermined algebraic fixtures. It checks the support bounds at endpoints and interior rates, the exact first-reading enclosures, both error allowances, prefix consistency, missing observations, batch dimensions and a constructed conflict between clock extremes. It is for the supervising worker to run. This method note reports no executed test or empirical result.
