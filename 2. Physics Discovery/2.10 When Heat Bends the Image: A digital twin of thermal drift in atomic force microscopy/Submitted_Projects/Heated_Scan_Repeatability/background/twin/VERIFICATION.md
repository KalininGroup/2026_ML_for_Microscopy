# Reproducibility and provenance

This is a private, self-contained review copy of the forward model. The challenge is [2.10, When Heat Bends the Image](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/1f534a229ef7a149782220b2094428c85e434ff6/2.%20Physics%20Discovery/2.10%20When%20Heat%20Bends%20the%20Image%3A%20A%20digital%20twin%20of%20thermal%20drift%20in%20atomic%20force%20microscopy/2.10_README.md), proposed by Denis Alikin, University of Aveiro. The [detailed instructions, pp. 2–3](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/1f534a229ef7a149782220b2094428c85e434ff6/2.%20Physics%20Discovery/2.10%20When%20Heat%20Bends%20the%20Image%3A%20A%20digital%20twin%20of%20thermal%20drift%20in%20atomic%20force%20microscopy/ThermalDrift.pdf) were assessed against the project’s locally preserved challenge record. The recorded PDF SHA-256 is `9d614c96a1f707788250903f37c13a488f2a337cc4dcf41852bd6e4ece1e8be1`. The links identify the source. Execution requires no downloads.

## Scope and provenance

- **December 16, 2026.** The [original replay](replay/README.md) includes its synthetic input generator, exact modal solver, independent numerical checks, supplied data, plots and [receipt](replay/RECEIPT.json). It is preserved byte for byte. Its [source history](replay/software/source-history.txt) identifies earlier internal model influences. The generated inputs require no external data, model weights or random seeds. The original [verification history](replay/README.md) records a disposable repeat of A during packaging. That repeat was excluded from the numerical evidence.
- **December 17, 2026.** The new launcher, display, documentation and six-pixel integration test sit outside the original replay. The default viewer starts at the grid midpoint. Its illustrative pixel and the row-by-row exploration are descriptive. They were never scoring rules. The editable heater example is a copy of A. The supplied report was generated from the existing verified data. There was no new A or B solve, model selection or reanalysis of other experimental panels for this packaging step.
- **Attribution.** Codex assisted substantially with the project’s design, implementation, analysis, documentation and verification, including these additions. The original [notice](replay/software/NOTICE.md) describes prior project work and external dependencies. Public distribution, reuse terms, authorship and declarations require separate review. All supplied measurements are synthetic.

The archived manifest SHA-256 is `15b680498465eb370ce2fdeed367ed1ea3641319bbc0a4d82560000524642e79`. Its numerical pair manifest SHA-256 is `3a92089e4cee46ba102683b959d9aa6b28006caa6b8db642ff3a5b32b7de5804`. A matching digest protects against accidental changes when checked against a trusted copy. It cannot validate the physical assumptions.

## Independent checks

From a clean copy of this folder, using an existing compatible Python environment, run

~~~sh
shasum -a 256 -c SHA256SUMS
(cd replay && shasum -a 256 -c MANIFEST.sha256)
python -IB smoke.py
~~~

The first two commands inspect files only. The [smoke test](smoke.py) uses a temporary subdirectory here, so this folder must be writable. The archived [independent checker](replay/verify.py) and [arithmetic tests](replay/software/test_twin.py) are also directly runnable in a read-only copy with `python -IB replay/verify.py` and `python -IB replay/software/test_twin.py`.

| Check | What a pass establishes |
|---|---|
| Analytic heating ramp and augmented state propagation | Agreement on a solvable one-body problem, positive rates, energy balance and the lag recurrence. The archived example compares the network against a separate matrix exponential. |
| Both archived programmes | At 257 time points per programme, independent reconstruction of four sensor outputs and XYZ from stored states. At all 16,384 pixels per programme, independent time-grid and bilinear interpolation checks. The plateau comparison and 1,658 shared samples agree. |
| Offline display | Exact round-trip of every embedded time, nominal and displaced coordinate component, height and signed error component against the stored arrays. All 18 distinct static links in the archived report resolve locally. |
| Fresh six-pixel CLI fixture | A 2 × 3 raster reverses its second row over an 8 × 8 plane with height `2x − 3y`. Its expected lateral contribution is `2dx − 3dy`. The test checks both requested channels in order, numerical and plot manifests, the custom view, and failed requests for repeated sensors and an existing destination. |
| User input validation | Malformed programme, time order, grid, surface, nonfinite value and out-of-bounds cases are refused by the underlying arithmetic tests. Incorrectly declared units still require human inspection. |

The arithmetic checks, saved-data verification and six-pixel workflow passed on the local CPU with Python 3.12, one numerical thread and no external service. During test development the harness counted both an image and its enclosing link separately. Counting unique linked assets fixed the assertion without changing any model, record or plot. The separate [JavaScript test](check-viewer.cjs) passed in a minimal document stub for both programmes, including the central and boundary pixels. It can be repeated with `node check-viewer.cjs` if Node.js is already available. These tests do not verify browser layout. Node.js is optional.

To regenerate the saved-data viewer alongside the original without recalculating the thermal response, run

~~~sh
python -IB run.py review --name review-regenerated.html
~~~

The launcher rejects reused output names. The regenerated page expects the same relative `replay/` directory. The numerical solver and plotting commands remain available directly through the [original CLI](replay/software/README.md). The full paired `demo` route is supplied for independent reproduction. This packaging review exercised the original saved pair, both plotting and computation on the six-pixel fixture, and report assembly on both data shapes. It did not repeat the full paired solves or an identical heater cycle. A true second cycle with residual heat would require propagating the final thermal state, since each example begins at equilibrium.

## Optional correction evidence stays separate

The marker-assisted comparison is documented independently in the project’s *Thermal Drift Research 02* results and validation. Its measurements include survey and reference visits. It assumes a detectable landmark and a different motion family. The core twin assumes a fixed mechanical response and contains no estimator, correction command or positional landmark. Use this package to investigate how thermal history and sample timing create a distorted image. Evaluate any correction against alternatives on the separate study’s full acquisition budget.
