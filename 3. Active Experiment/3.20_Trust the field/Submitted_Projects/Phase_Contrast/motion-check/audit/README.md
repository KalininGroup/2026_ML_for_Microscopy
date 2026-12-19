# Technical verification and scope

The [transfer comparison](../README.md) includes training-derived numerical weights, source and aggregate evidence. Codex agents contributed to algorithm design, implementation, tests and interpretation. This verification record grants no authorization for public reuse or submission. See [component licenses and attribution](../../study/ATTRIBUTION.md). It does not include the study data generator, per-case forecasts, evaluation labels or microscope control software. The runnable set covers 12 of the 55 estimates in the team's separate simulation study. The public [challenge](https://github.com/DL4EM/michack3-trustworthy-holography) has its own scoring workflow.

## Which numbers were verified?

The [frozen software criterion](protocol.md) required byte equality. The [result](parity.json) records 20 deterministic analytical histories for each of twelve map names. The batch and single-input paths reproduced all **480 phase arrays** and all **480 gradient arrays** in the same shape, numeric precision and byte order as the reference on this Mac. The maximum absolute discrepancy in each comparison was zero. Each path separately reproduced the 240 corresponding phase arrays too. No fitted settings changed between comparisons. Equality on these fixtures does not imply cross-machine bit identity, accuracy on a specimen or reproducibility of trial outcomes from the fixtures.

The four initial fixed-piston illustrations and 16 distinct algebraic piston-offset examples use integer rounding without shot noise. The deterministic piston examples use different but linked arm offsets. They do not contain an independently sampled optics law. Their raw-path checks exercise numerical identities outside the CLI's raw-use recommendation. No trial input or outcome was used to make these fixtures. The [user checks](../test_demo.py) include both paths, malformed files, clipped and unsupported carrier cases, missing declarations, exclusive destinations, measured-use refusal, damaged parameters, aggregate arithmetic and a detached CLI session.

## Matching computation

The [portable code](../methods.py) uses the verified [numerical neural core](../local_phase.py), [analytical controls](../controls.py), and [observation utilities](../observation.py). The aligned path demodulates each frame, removes each arm's spatially constant phase and weights complex waves by measured visibility. Each prefix uses the same final aligned reference. The early-minus-full calibrated scale accounts for shared object exposures under the approximate shot model. Global alignment does not register spatial drift.

The raw path averages five 1, 1, 2, 4 and 8 frame sums into growing prefixes. The aligned path uses the corresponding frame boundaries. Both paths form four signed deviations from their own complete map. The global/local comparison uses a common four-layer architecture with separately fitted weights. Only the global selector averages temporal logits over the image. The physical template procedures fit up to two localized corrections using the same 32-square coarse differences. Elliptic5 prespecifies the three temporal shapes. Template5 uses free temporal coordinates. Multiscale4 smooths a directional temporal correction.

All adjustments share the source's zero-DC block projection and spectral taper. The pooled phase is added back without reapplying the taper to it. The 20-row projection dimensions and nine correction slots are retained for floating-point parity. When a single caller supplies one stack, the small feature tensors are copied to the numerical batch shape and only row zero is returned. Neither more measurements nor more independent data are implied. Scale factors for each path are 1 for elliptic5 and template5, and .8 for multiscale4. The [scale check](grid-check.log) recomputed the smallest supported minimizer from the designated pre-evaluation aggregate fitting grid. Support there required each stationary group to stay within 1.5% mean normalized error inflation and two percentage points of the anchor's complete-map fraction. Point fitting is separate from deciding whether a particular map can be trusted.

## Scope of the reference comparison

The [CPU comparison](verify_paths.py) feeds only deterministic fixtures to the unmodified reference inference function. Both original observations and model code are checked by source digest. It uses the same physical parameters, learned weights and selected scales for the twelve outputs. The original function also computes independent branches outside this subset. Their unavailable fitted coefficients (the ridge row and two older temporal responses) are zero placeholders, never used to form any of the twelve selected predictions. The other 43 estimates are outside the comparison. The reference process blocks access to trial paths and external coefficient files. The calibrated aggregate scale vector was extracted separately [before comparison](check_scales.py).

The first test [matched the original source](first-parity.json). The final version permits callers to compute just one observation path. [Recorded method revision](first_methods.py.txt) is the initial checked implementation, no longer on the Python import path. [First lock](first-lock.record), [same hashes remapped to the preserved name](first-remapped.sha256), [final lock](paths-lock.sha256). The reference checks require upstream study code outside this repository and cannot be rerun from these files alone. The main CLI and regression tests require only the included numerical files and the two documented external dependencies.

| Provenance | SHA-256 |
|---|---|
| Original study design | `9b73690cdf15074a382b7960872b292e7ba2c08193988555fddd788339da8b39` |
| Reference inference source | `da1a3064f1c5689e752338303a687361a80df8de97398a07c20733c8154e224e` |
| Earlier training-derived numerical weights | `6bb9b5370d00e9a7abdfac857d152ffa48aaee6822d8a6144e88693fa596c1c0` |
| Original analytical controls | `50ffe250d599be6d5704d97169b6a07c89f104244dd954ec42fd698dbf2d883b` |
| Original observation utilities | `c6ca7217435c1050a870c0ebee087da3447f46a65bc0f874d337dae45b9d82b7` |
| Fitting grid | `05edb4d4d5bed696cfb0d76230c67bd651657c266402ace2722311d56837635b` |

This code was checked on macOS arm64 with CPython 3.12.12, NumPy 2.3.5 and SciPy 1.17.0 on one low-priority CPU thread. The original source comparison also used threadpoolctl. All claims are scoped to the documented numerical paths. Use [the project guide](../README.md) for the declared synthetic input format and [evidence table](../EVIDENCE.md) for the prior and pulse limitations.
