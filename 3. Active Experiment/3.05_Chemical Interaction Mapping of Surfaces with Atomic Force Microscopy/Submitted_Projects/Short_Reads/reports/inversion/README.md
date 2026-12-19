# P17 · Correcting the inversion formula: removing the systematic bias of the SJ approximation

**English** | [中文](README_CN.md)

On the synthetic sample, P13 found that the scan error is only 0.1–0.6 meV, but the inversion formula itself introduces an error of 10.8 meV. There are two sources:

1. **Far-end tail**: SJ by default assumes no signal beyond 30 Å. P13 already corrected this by extrapolating with an exponential tail, 10.8 → 4.4 meV.
2. **The SJ formula is an approximation**: the closed-form formula of Sader–Jarvis (2004) systematically underestimates rapidly decaying forces. For example, for an exponential force with a decay length of 1 Å, at 40 pm amplitude it underestimates by about 4.5% (see PHYSICS.md). This stage corrects this item.

## Method ([inversion.py](../../src/inversion.py))

We have an exact forward model `physics.forward`: given a force F(z), it computes the frequency shift Δf by finite-amplitude first-harmonic integration. SJ is an approximate inverse of this forward model. We can therefore do a fixed-point iteration:

    F₀ = SJ(Δf)
    F₍ᵢ₊₁₎ = Fᵢ + SJ( Δf − forward(Fᵢ) )

That is: first compute a force with SJ, then feed this force back into the forward model to see what frequency shift it produces; invert the difference between that and the measured frequency shift with SJ once more, and add it back. Each round shrinks the residual to about 1/20 of its previous value, and 5 rounds converge. The potential is obtained by trapezoidal integration of the corrected force from the top downward.

## Validation

**Analytic exponential force**: the frequency shift is computed with the exact formula using the modified Bessel function I₁, independent of `physics.forward`.

| Decay length | SJ force relative error | 1 iteration | 2 iterations | 5 iterations |
|---|---:|---:|---:|---:|
| 0.5 Å | 2.36% | 0.059% | 0.0044% | 0.0031% |
| 1.0 Å | 4.54% | 0.21% | 0.010% | **0.0008%** |
| 3.0 Å | 2.94% | 0.096% | 0.020% | 0.018% |

**Synthetic sample (ground truth known)**: to avoid the circularity of "generating data with the same forward model and then correcting with it", the 57 Δf columns are regenerated here by an independent method: the analytic force is computed directly at each oscillation phase, using 96-point Gauss–Legendre quadrature, with no linear interpolation and without calling `physics.forward`. It differs from the result of `physics.forward` by 0.0003 Hz.

| Inversion method | Potential RMSE relative to analytic truth |
|---|---:|
| SJ, zero tail (original default) | 10.82 meV |
| Iterative correction, zero tail | 6.86 meV |
| SJ + exponential tail (P13) | 4.42 meV |
| **Iterative correction + exponential tail (P17)** | **0.0003 meV** |

With both corrections combined, the error from the inversion formula essentially disappears, leaving only numerical rounding.

**Noise**: add smooth noise to a 1 Å exponential force (one independent value per 1 Å, then interpolated). At 0.001 Hz the potential error goes 0.44 → 0.29 meV (improved); at 0.01 Hz 4.08 → 4.14 meV (amplified by about 2%). The iteration does not noticeably amplify noise.

## Effect on CoPc

Applied to the dense CoPc data (451 test columns):

| Correction | Mean change at Z = 0 | Z = 1 Å | RMS over all heights | Lateral variation at Z = 0 |
|---|---:|---:|---:|---:|
| Iterative correction only | −18.3 meV | −13.2 | 4.5 | +2.0 meV (originally 32.6, +6%) |
| Iterative correction + tail | **−35.1 meV** | −29.4 | 13.6 | +2.0 meV |

That is, the absolute potential of CoPc at Z = 0 should be about 35 meV deeper than before (about 4%), and the lateral contrast above the molecule should also be about 6% stronger.

## Usage and limitations

- `pipeline.py --absolute` now performs both tail extrapolation and iterative correction, and writes the result to `fields_absolute.npz`. Default output and scoring are unchanged, because the original reference potential itself follows the SJ zero-tail convention, so with a changed formula it cannot be compared directly with the old reference.
- The correction depends on an accurate forward model: the first-harmonic, small-Q approximation. We cannot confirm the formula TipVoxel used to generate the data, so the change on CoPc is "the correction that standard FM-AFM theory implies", not an error reduction validated on CoPc.
- The tail extrapolation assumes that the mean frequency shift above 15 Å decays exponentially (supported by P16).

## Reproduction

~~~powershell
.venv/Scripts/python.exe -m unittest test_inversion
.venv/Scripts/python.exe src/pipeline.py --budget 25.6 --grid 16 32 --absolute
~~~
