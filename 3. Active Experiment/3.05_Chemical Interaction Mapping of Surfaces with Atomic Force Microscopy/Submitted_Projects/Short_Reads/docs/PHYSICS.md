# Classic FM-AFM inversion

**English** | [中文](PHYSICS_CN.md)

From the repository root run `.venv/Scripts/python.exe -m unittest tests.test_physics`. The interface uses SI units; the last array axis is a strictly increasing, evenly spaced Z. The CoPc file attributes give k = 2080 N/m, f₀ = 28520 Hz, A = 40 pm. Relative heights are for now interpreted as closest-approach coordinates; the absolute separation and the definition of the Z origin in the experiment still need to be confirmed. If the input is in oscillation-centre coordinates, the closest approach should be shifted by −A.

## From frequency shift to force and energy

`invert(z_m, df_hz, f0_hz, amplitude_m, k_n_m)` returns F (N) and U (J). It follows the finite-amplitude approximation of [Sader and Jarvis 2004, Eq. 9](https://doi.org/10.1063/1.1667267), with Ω = Δf/f₀ and r = t − z.

$$
F(z) = 2 k \int_z^{z_{max}}
\left[\left(1+\frac{\sqrt A}{8\sqrt{\pi r}}\right)\Omega(t)
-\frac{A^{3/2}}{\sqrt{2r}}\Omega'(t)\right]dt
$$

Each segment is linearly interpolated, the singular kernel is integrated analytically, and the sum is accelerated with an FFT. F and U are fixed to zero at the far end, and U is obtained by integrating F from z to the far end with the trapezoid rule. Far-field residuals cause a bias, and dynamic transients may also break the equilibrium frequency-shift assumption. When comparing several XY positions, the same reference boundary must be kept.

`forward` maps the force back to a frequency shift with a first-harmonic integral; force beyond the far end is taken as zero. It checks internal consistency. Passing this check can still leave the same systematic bias.

## Validation and limits

- `validate()` uses the attractive force −100 pN × exp(−z / 1 Å) and computes the analytic frequency shift independently with the scaled modified Bessel function I₁. With 3001 samples over 0–30 Å and 40 pm amplitude, the relative L2 errors of force and energy are both about 4.54 %, and the forward error is about 0.00078 %. This example shows that the inversion approximation itself is biased; it should not be read as experimental accuracy.
- `uncertainty` assumes independent frequency-shift errors at each height and propagates the variance with the squared weights of the linear operator, including the force covariance introduced by the integration. Pass a scalar or a per-height standard deviation (Hz). Interpolation correlation, drift, model bias and parameter errors are not covered.
- `separate` takes, at each height, the median of the four corner regions as the shared background (each corner about 7.5 % of the corresponding axis); the rest is the local residual. This is a reproducible operational definition. If the corners also contain local interactions, or the background varies with XY, the components mix. Only with a known reference region and enough physical constraints can the two be interpreted as true apex and bulk contributions.

## Error source for the exponential model

[audit_inversion.py](../src/audit_inversion.py) compares [9 synthetic cases](../reports/classic1024/physics_bias.csv). Let F = F₀ exp(−z/L) and x = A/L. Integrating the expression above to infinity, using the half-order integral of the exponential kernel, gives the ratio of inverted to true force

$$
2 e^{-x} I_1(x) (1 + \sqrt{x}/8 + \sqrt{\pi/2} x^{3/2})/x .
$$

At L = 1 Å and 0.4 Å amplitude this ratio is about 0.95469. With a 60 Å far end and the step reduced from 0.01 Å to 0.001 Å, the force bias at the start changes from −4.5351 % to −4.5310 %, close to the continuum value of −4.5308 %. In this case the main bias comes from the approximate kernel. The bias changes with decay length, so CoPc should not simply be multiplied by a fixed correction factor.
