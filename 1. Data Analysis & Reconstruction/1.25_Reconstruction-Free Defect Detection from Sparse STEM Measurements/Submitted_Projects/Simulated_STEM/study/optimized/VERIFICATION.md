# Reproduction and failure behavior

## What can be reproduced locally

From this directory, `python3 -IBS verify.py --hashes-only` verifies the local file inventory and both source manifests with only the Python standard library. `python3 -IB verify.py` adds evidence and reference checks. `python3 -IB verify.py --native` also compiles and exercises C++17. No download, microscope or training is required. Use a trusted environment, assertions enabled, and a filesystem that supports hard links for the batch check.

On 16 December 2026 a temporary clean-copy run passed on macOS arm64, Python 3.12.12, NumPy 2.3.5, SciPy 1.17.0 and Apple clang 21.0.0. The compiler used C++17, O3, PIC, disabled fast math and disabled floating-point contraction. Original timing used one numerical thread on macOS 26.7.3. Retest after changing the host, platform, compiler or scientific libraries.

| Check | Observed outcome |
|---|---|
| Numerical kit | 14 portable files and 11 timed files matched their pinned source digests |
| Drawing and packet CLI | 132 direct and 131 completion calls with matching order and returned coordinates |
| Native numerical check | Maximum absolute score and image differences both zero on the drawing |
| Negative inputs | 18 malformed-packet checks and 4 invalid IDs on each backend passed. Flat inputs withheld and mismatched support refused |
| Fallback | Six forced reruns passed, one tie, one nonfinite score and one arithmetic error on each path |
| File handling | Changed library receipt refused. Repeated output path protected. A malformed second batch input produced no finalized partial file |
| Series mode | Each issued list matched the corresponding single-packet call. Flat samples produced an explicit withheld status |
| Clock demonstration | Four implementations in four balanced orders produced matching outputs on one analytical drawing |
| Aggregate arithmetic | All 54 inspection rows, numerical agreement, historical speed criteria and the hypothetical review-time calculation passed |

A separate clean-copy integration check ran the parent `run.py packet` with and without the local kernel and compared its numerical output to batch mode. Both paths and the batch agreed on the support, measured intensities, candidate coordinates, scores and counts. The first integration check omitted the parent training-source manifest and stopped, confirming that the whole parent package is required for that command. Once restored, an initial exact comparison identified the parent command's additional list-limit metadata. The batch schema documents this difference. The shared numerical fields agreed exactly.

The [fixture clock](fixture_clock.py) measures mask generation through candidate formation after one warm-up per implementation. Its 16 invocations use one mathematical drawing. There is no experimental or statistical accuracy endpoint for this drawing. The local checks cannot recreate the historical 48-field sample, bootstrap trajectories or original system load. Their released summary values remain in [the evidence tables](EVIDENCE.md). A second machine has yet to be verified.

## Interpreting a failure

A changed source or library receipt is an integrity failure. Stop, verify the source and rebuild in a fresh trusted directory. A malformed or unsupported packet is rejected. Flat signal, poor lattice evidence or an unresolved fit can produce a withheld response. Even a successful fit can be wrong under a new geometry, contrast or noise law.

A successful native read can set `fallback=true`. A close score tie, proximity to a threshold, nonfinite scores or unsupported kernel arithmetic trigger the original scoring calculation with the same fitted geometry. This conservative check does not bound numerical error on every input. The paired study charged all of these reruns. The fixture tolerances on scores were 10⁻⁹ absolute and 10⁻¹⁰ relative. The corresponding limits on completed pixel values were 2×10⁻⁶ and 2×10⁻⁷. Measured values must preserve their exact float32 bytes.

Continuous uses the longest ranked prefix whose endpoint strictly exceeds the corresponding frozen intact-field boundary. Equality does not trigger acceptance. The separately reported Tuned, archived and fixed-capacity controls cannot replace that policy after inspection. Check all decisions on independent, relevant examples before treating a shortlist as reliable.
