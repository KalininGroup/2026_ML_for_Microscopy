# P13 · Synthetic sample with known ground truth: an independent test of the whole pipeline

**English** | [中文](README_CN.md)

All previous results came from the same CoPc sample, and the reference potential was obtained by inverting dense data with the same SJ method, so it was not an independent ground truth. In this stage we build a sample whose **ground truth is completely known** and run the whole pipeline again.

## Synthetic sample ([synthetic_sample.py](../../src/synthetic_sample.py))

The grid and instrument parameters are the same as for CoPc (200×200×3001, same k, f₀, A), but the structure is different:

- **Tip component**: a four-fold symmetric molecule rotated by 20° and scaled by 0.9, plus a separate adsorbed atom. Each atom is described by a Morse potential (D = 25 meV, a = 1.6 Å⁻¹, r₀ = 3.4 Å).
- **Bulk component**: −850 meV·exp(−z/5 Å), with a 2% lateral tilt and a faint bowl shape.
- **Frequency shift**: the force is first computed from F = −∂U/∂z, then Δf is obtained with the finite-amplitude forward model (physics.forward). The forward computation is done over 0–40 Å and then cropped to 0–30 Å. The first version computed directly over 0–30 Å; since the forward model assumes zero force beyond 30 Å, this artificially created a step in the last ~0.4 Å, which amplified the PCHIP error to 6 meV. That was an error in generating the data and has been fixed.
- **Current**: 0.01 nA·Σexp(−2.2(r − d₀)) + 10⁻⁴ nA.
- The data volume is stored in a temporary directory outside the repository, about 1 GB. The simulator reads it as usual, exactly as for CoPc.

## Results ([synthetic.csv](synthetic.csv))

| Case | Relative to dense SJ reference | Whole-curve coverage of self-calibrated band | Tip component error (Z ≤ 3 Å) | Relative to analytic truth |
|---|---:|---:|---:|---:|
| Dense synthetic Δf direct SJ inversion (method error only) | 0 | – | – | 10.82 meV |
| 25.6 s, 16×32, no noise | **0.12 meV** | 0% (known blind spot) | 1.21 meV | 10.80 |
| 25.6 s, 16×32, 0.01 Hz | 0.56 | **96.7%** | 1.70 | 10.74 |
| 12.8 s, 16×16, 0.01 Hz | 0.42 | **99.6%** | 1.42 | 10.92 |

The RMS of the tip component at Z ≤ 3 Å is 27.3 meV, so the separation error is about 5%.

## Conclusions

1. **Sampling and reconstruction generalise to a new sample.** Without pixel texture, the 25.6 s scan differs from the dense inversion by only 0.12 meV (0.58 on CoPc; the difference may partly come from texture, but the two samples have different structures and this was not tested separately). With 0.01 Hz read noise it is 0.4–0.6 meV.
2. **The P14 self-calibrated confidence band also holds on an independent sample**: at realistic noise the whole-curve coverage is 96.7% and 99.6%. Without noise it is still too narrow, consistent with the P14 conclusion.
3. **The P9 tip/bulk separation generalises**: the molecule has a different shape and angle and there is an additional adsorbed atom, yet the tip component error is still only 1.2–1.7 meV, about 5%.
4. **The new bottleneck is the inversion physics, not the sampling.** Even when the dense data are inverted directly, the error relative to the truth is 10.8 meV, much larger than the sampling error (0.1–0.6 meV). The main reason is that the SJ inversion assumes no signal beyond 30 Å, while the bulk component still has Δf of −0.009 Hz at 30 Å.

## Correction for the far tail (`bulk_model.tail_invert`)

Method: fit the laterally averaged Δf at z ≥ 15 Å with the exponential form found in P16, attach this tail continuously at 30 Å of each curve, invert to 80 Å, and then take 30 Å as the zero point.

- **Synthetic sample**: the error relative to the truth drops from **10.82 to 4.42 meV** (−59%), and the fitted decay length is exactly 5.000 Å. The remaining ~4.4 meV is the bias of the SJ approximate formula itself (see PHYSICS.md).
- **CoPc**: the fit gives λ = 6.07 Å. After the correction, the potential at Z = 0 is deepened by **16.9 meV** on average, and the RMS change over all heights is 9.8 meV. That is, the main uncertainty of the CoPc absolute potential comes from the far tail, not from the scan.

Note that this is a different quantity from the "about 2.2 meV beyond 30 Å" of P16: 2.2 meV is the potential beyond 30 Å itself; the 17 meV here is the effect of the Δf tail beyond 30 Å, through the SJ integral kernel, on the force and potential within 0–30 Å, and both take 30 Å as the zero point. The decay lengths of the two fits are also different (5.05 Å fits B(z), 6.07 Å fits the laterally averaged Δf above 15 Å).

This correction was not put into the default scoring, because the existing reference potential itself uses the zero-tail convention. We suggest it as an optional correction when outputting the absolute potential, and that it be stated in the submission materials.

## Reproduction

~~~powershell
.venv/Scripts/python.exe src/synthetic_sample.py --scratch D:\afm_synthetic
~~~
