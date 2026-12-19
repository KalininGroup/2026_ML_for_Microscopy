# How to read the evidence

The [offline viewer](RESULTS.html) lets you change the simulated specimen, observation setting or method. Each choice selects stored aggregate results. Open the HTML file locally in a browser with JavaScript enabled. For the regional stopping comparison across eight conditions, start with [sections 2–4 of the notebook](Replay.ipynb) or the [acquisition checker](../check_acquisition.py).

## Which result answers your question?

| Question | Evidence | Interpretation |
|---|---|---|
| Can another pair recover the reading? | [Acquisition replay](science/ACQUISITION.md) | Compare issued readings, errors above 30 mrad and total frames. A refusal consumes all observations up to its stop. |
| Does a lower threshold help? | [Generator default and six demonstration settings](evidence/recovery/README.md) | At 30 counts and 0.35 visibility, fixed 16-pair pooling tied the lower threshold. At 50 counts, the lower threshold reported too early to meet the vulnerability requirement. |
| Can the full stack recover the initial map? | [Whole-field comparisons](science/RECONSTRUCTION.md) | Every method uses 32 frames. Success requires every interior pixel and both derivatives to pass. The changing-only comparison is secondary. |
| Is any part safe to display? | [Selective reporting](science/REPORTING.md) | All tested common policies withheld every display. A forced overlay illustrates what would have been lost if shown. |
| Does an apparent reversal establish physical sign? | [Reference checks](science/REFERENCE.md) | Repeat the analysis with one shared signed Fourier origin. A stable systematic tilt can remain invisible to repeat measurements. |

**Keep the denominators distinct.** The viewer’s six demonstration settings exclude the generator default. The five cases printed by `run.py demo` are deterministic examples. The [transfer study](../motion-check/EVIDENCE.md) uses its own camera models and independent simulated fields. None of these numbers are additional trials for the 19,200-attempt comparison.

## What can be reproduced here?

[Offline checks](START-HERE.md) verify the included files, frame accounting and archived reference arithmetic. The [run guide](README.md) covers local inference, teaching examples and notebook execution. The [provenance record](science/SOURCES.md) distinguishes aggregate tables from raw histories and explains the two study interruptions. Replaying the examples does not repeat training, reconstruct the measured magnetite stack or resample the reported intervals.

[Statistical assumptions](STATISTICS.md) · [Software verification](VERIFICATION.md) · [Attribution](ATTRIBUTION.md) · [Research contributions](../CONTRIBUTIONS.md)
