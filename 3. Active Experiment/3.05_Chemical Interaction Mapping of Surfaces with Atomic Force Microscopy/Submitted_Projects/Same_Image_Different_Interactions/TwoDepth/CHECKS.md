# Checks added after the four forecasts

These checks leave the frozen decision rule and the four recordings unchanged. Run `python3 -BIS replay.py` first. It proves the numerical penalty tables consumed by the checks.

## Variation of the measurement itself

The primary result takes a recorded pair vector as given. A stronger conditional question allows the actual ideal reports of the two authored fields to change with the shared amplitude and offset. We can address this without simulating another trajectory.

For the four contrast modes (rates r and signed energy coefficients c in `truth.py`), the ideal frequency in field B is

    y(z,a,δ) = κ Σ c r² M(a,r) exp(−r (z−4+δ)).

Field A negates this expression. For a in [0.396, 0.404] Å and δ in [−0.005, 0.005] Å the registered total variation is largest at (0.404, −0.005) by positivity of the aperture series and its derivative. Its upper bound is 115.531349512154 meV/Å², just within the 115.532 cap. The derivative of the aperture under the amplitude convention used here satisfies

    ∂M/∂a = (a r²/2) Σ (ar/2)^(2k) / [k! (k+2)!],   k ≥ 0.

`sensitivity.py` proves strict signs for both derivatives of y at each command height over the whole rectangle by interval arithmetic. Thus it can enclose all ideal reports from corner values. For each locked coefficient vector c′ it minimizes the scalar product by taking the unfavorable interval endpoint separately at each depth. This relaxes common calibration and can only lower the bound.

Now take an arbitrary report vector within ±21 mHz per pair of those calibrated ideal values. Deduct 0.021 ||c′||₁ / κ for this possible movement **in addition to** the inverse penalty used by the primary certificate. The latter allows all signed profiles compatible with the resulting reports within ±21 mHz and covers the entire common re-registration box. The generating profile is always feasible, so opposite bands cannot both pass.

| Schedule | Uniform A far floor, µeV | Uniform B near floor, µeV |
|---|---:|---:|
| Two heights | 10.120599 | 23.087240 |
| Five heights | 11.315822 | 25.677679 |

This is a conditional analytic guarantee on the work decision for admitted reports. Exact source coefficients enter this extra test of possible inputs only. Neither a receiver running away from nominal calibration nor laboratory compliance with this error budget has been tested. A change of tip, spatial registration, dispersion, or gain outside the assumptions needs separate evidence.

## Independent force calculation

`audit.py` uses a 256-point midpoint quadrature of −2κ Fz(x,z+A cos θ) cos θ / A over θ uniform on [0,π]. It obtains force directly by differentiating the analytic energy. This separately checks both sign and aperture normalization, including the common attractive term. It reconstructs the command order and evaluates all penalty rows in floating point. The integer interval replay remains the rigorous calculation.

## What a singleton would miss

Treat each of the two selected differential readings alone. At its height zᵢ let f₊ and f₋ be the two negative absolute terminal values. A static conservative alternative on each ray is

    U₊,₋(z) = f₊,₋ exp[−r(z−zᵢ)] / [κ r² M(0.4,r)],   r = 1 Å⁻¹.

A smooth convex blend with weight (1 + sin(πx/8))/2 on the positive ray's function gives one energy on the surface. The averaged shifts at ±4 Å and zᵢ equal the two reports exactly. The signed registered curvature has one mass m = (f₊−f₋) exp[r(zᵢ−3.50)] / κ, with |m| below 6.609 meV/Å² in all four instances. At positive m the maximum of the chord gap occurs at z = 3.50 − log[(1−exp(−rL))/(rL)] / r = 4.040704 Å, outside both bands. At negative m the two endpoints tie.

This witness applies to the retained static two-ray scalar inverse without a promise that either band is correct. The alternative need not match dynamics, guard reports or the 4 Å anchor image. If the world were already restricted to the two named templates, a single off-plane pair could classify their sign. The work certificate instead excludes *all* out-of-band maxima in the stated signed class.
