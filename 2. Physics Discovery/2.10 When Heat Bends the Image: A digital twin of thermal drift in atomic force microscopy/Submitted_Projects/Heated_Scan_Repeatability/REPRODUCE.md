# Reproduce the decision

This is an offline research bundle. Read [INSTALL.md](INSTALL.md) for the Python environment. The interactive pages run without Python. The commands below assume you are in the top-level extracted directory.

## A short path through the evidence

~~~sh
python3 -IB verify.py --files-only
python3 -IB cooling/demo.py --index 2560
python3 -IB operator/full_history.py --example --through-s 300 --error-mK 1 --json
python3 -IB verify.py
~~~

The first command checks the distribution manifest with the standard library. The example reconstructs one release using the documented simulated sensor trajectories, then evaluates the decision against a permitted worst-case mechanical response. The operator command consumes a prefix of a different temperature record. It does not need the true load coefficients. The final command checks the stored results and software examples in sequence with one numerical thread.

Run `python3 -IB verify.py --full` for the longer check. It reconstructs all 4,096 nominal assessment decisions and the separate 512-profile challenge using already saved inputs and produces an example report in a temporary directory. To keep a report, run `python3 -IB operator/run_full.py --example --out scan-report` with a new destination.

## What is reproducible?

| Evidence | Where to inspect it | Independent check |
|---|---|---|
| Two forward scans and the stored surfaces | [Thermal twin](background/twin/README.md) | The replay verifier checks the archived files. The combined example creates a new deterministic scan. |
| The two repeat clocks | [Waiting times](cycles/decision.csv) | [Saved repeat checks](cycles/verify_saved.py) inspect 3,601 integer waits per programme. The [response bounds](cycles/check_reset.py) check the physical assumptions. |
| Previous controls on 768 histories | [Audit](cycles/HEATER_REVIEW.md) | [Summary verifier](cycles/histories/verify_histories.py) checks 12,288 saved method decisions. |
| Four-probe estimator | [Reconstruction guide](cooling/DEMO.md) | [Numerical audit](cooling/audit/audit16.py) verifies cutoffs, counts, cost and bootstrap summaries. [Mechanical audit](cooling/audit/support16.py) uses a separate eigenproblem and independent integration. |
| Alert timing | [15T audit](evidence/15T/audit-results.md) | [Response table](evidence/15T/response.csv), [timing review](evidence/15T/audit-findings.md) and [reader](marker-reader/README-14B.md). The reader uses the earlier 14B protocol. |
| Independent calibration recording | [Measured data](calibration/README.md) | [Refit and audit](calibration/audit.py) checks all 50 recorded curves including the 10 used for setup. |
| Registration on two materials | [External support](registration/README.md) | [Audit](registration/audit.py) checks stored predictions, loop closure and masks. It does not recreate missing source scans. |

The directories below `evidence/` preserve result tables, code excerpts, calibration and simulation assumptions, and receipts. The [public archive guide](ARCHIVE.md) lists excluded administrative files and explains how to check historical hashes. The supplied commands replay completed records.

## Follow the later comparisons

* [What changes under 1 and 3 mK error?](noise/audit/RESULTS.md) · [Read a complete heating prefix](operator/FULL-HISTORY.md) · [Review the independent full-history audit](heating/audit/RESULTS.md)
* [Learned versus physical rules](learning/audit/RESULTS.md) · [Calibration and held assessment](learning/risk21.md)
* [Rising-stage qualification](ramp/audit/REVIEW.md) · [Local CSV reader](operator/ramp.html) · [Sensor input guide](operator/RAMP.md)
* [Two-corner reporting](snapshots/audit/RESULTS.md) · [Older channels](channels/audit/RESULTS.md) · [Export report times](operator/SNAPSHOTS.md)

For the two-corner example, compare `python3 -IB operator/snapshots.py --example` with `python3 -IB operator/full_history.py --example --error-mK 1`. The probes update internally at one hertz in both cases. Use the stored assessment table for performance comparisons. The specimen in the example is an illustration.

The cold-ramp page reads only the CSV selected in your browser and performs its calculation locally. It uses the precomputed signed contrasts in [the frozen matrix](ramp/study/fixed.npz). To rebuild it, run `python3 -IB operator/export_ramp.py`. The browser implementation has been checked against all 19,968 recorded first alerts across the three methods. That comparison checks software agreement, not hardware sensitivity.

## Rebuild the illustrated material

The [two-page paper](article/README.md) and [separate optional supplement](supplement/README.md) have their own LaTeX sources, evidence summaries, build scripts and verification instructions. Rebuild them in a working copy to preserve the packaged hashes.
