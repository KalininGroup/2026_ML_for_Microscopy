# Finite-amplitude matrix inversion · 2026-12-16

**English** | [中文](README_CN.md)

The existing Sader–Jarvis baseline is kept. [matrix_inverse.py](../../src/matrix_inverse.py) is added as an independent physical comparison; run the commands below in the repository root to generate the [36 records](synthetic.csv) and verify.

~~~powershell
.venv/Scripts/python.exe src/matrix_inverse.py
.venv/Scripts/python.exe -m unittest test_matrix_inverse
~~~

## Method

The existing first-harmonic model is retained, with z denoting the closest approach point. Integrating the cosine-weighted force integral by parts gives

$$
\Delta f_i = -\frac{f_0}{k\pi}\int_{-1}^{1} F'(z_i+A(1+t))\sqrt{1-t^2}\,dt .
$$

Uniform step h, piecewise linear force, zero at and beyond the far end. The semicircle kernel is integrated exactly on each segment, and the weights are built from endpoint differences of (arcsin t + t√(1−t²))/π. Taking dᵢ = Fᵢ − Fᵢ₊₁ as the unknowns gives the banded upper-triangular system Wd = 2kh Δf / f₀. The frequency shift at the last point does not enter the solution. Without regularisation, solve by backward recursion; with regularisation, minimise the sum of squared residuals plus λ‖d‖², with λ = 0.001, used only as a fixed-parameter comparison. Accumulate backwards to get the force, and integrate with the trapezoidal rule to get the potential. The interface is the same as physics.invert, with an extra keyword ridge controlling λ, default 0.

## Results and limitations

Use 40 pm amplitude, 2080 N/m stiffness, 28520 Hz resonance frequency and 0.01 Å step. Analytic exponential, Morse and long-range-containing forces each generate the frequency shift directly with Bessel functions. Each noisy experiment is repeated 32 times with seed 42, and algorithms within the same group share independent Gaussian noise samples. The CSV gives the mean and population standard deviation of the relative L2 error; below are the means for the exponential force with a 30 Å far end.

| Method | Force, no noise | Potential, no noise | Force at 0.04 Hz noise | Potential at 0.04 Hz noise |
|---|---:|---:|---:|---:|
| SJ | 4.535% | 4.534% | 19.41% | 21.51% |
| Matrix | 0.000784% | 0.000049% | 106.41% | 21.10% |
| Regularised matrix | 1.655% | 0.128% | 2.69% | 20.62% |

The unregularised matrix readily amplifies noise. Regularisation markedly improves the force error in this example, but the potential is still affected by accumulated error. With the long-range model, even without noise, the matrix potential error rises from 6.08% to 68.32% when the far end is shortened from 30 Å to 5 Å. This error is relative to the true value at infinity and includes truncation and baseline offset. The above tests do not include the real CoPc dynamic bias, so experimental accuracy or the optimal regularisation strength cannot be inferred directly.
