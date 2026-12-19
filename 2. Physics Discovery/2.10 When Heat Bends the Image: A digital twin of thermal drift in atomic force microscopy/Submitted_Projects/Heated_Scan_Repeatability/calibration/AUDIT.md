# Verified calibration forecast replay

**PASS · 17 December 2026, 16:14:48 MST.** A separate implementation reconstructed the completed trace14b panel from both archived byte ranges. It agreed on all 560 forecasts and error rows, 14 methods, three decisions and three paired intervals. The largest numerical difference was 3.23 × 10⁻⁹ nm after rounding up. All counts matched exactly.

**What changed the forecast.** The best forecast made before the approach carried forward the last offset. Reading 450 points of the current approach reduced mean absolute error from 1.330 nm to 0.184 nm for the nominated transfer rule. That rule beat carry-forward on 39 of 40 paired errors. Its error was at most 0.5 nm on 38 approaches, compared with 8 for carry-forward. The tolerance is illustrative. At the same 450-point cost, updating the median transfer offset after every approach produced an even smaller 0.168 nm error. Both this running median and the simpler first-curve transfer met the tolerance on all 40. The matched-cost advantage required for the nominated algorithm failed.

## Matched summaries

Positive difference means lower mean absolute error for the nominated predictor. Each descriptive interval reselects the lowest-error rival within each resample.

| Predictor | Rival | Difference in nm | 95% block interval in nm | Wins / losses / ties | Registered gate |
|---|---|---:|---:|---:|---|
| Three prior offsets, median | Last offset | −0.5444 | [−0.8678, −0.3121] | 12 / 20 / 8 | Failed |
| Current prefix and setup median | Last offset | +1.1459 | [+0.7635, +1.5626] | 39 / 1 / 0 | Passed for additional observations |
| Current prefix and setup median | Current prefix and running median | −0.0159 | [−0.0673, +0.0059] | 13 / 24 / 3 | Failed at equal cost |

All 40 assessment targets were valid. No fallback occurred. Processing used 50 curves from **one apparatus in one session**, with 10 setup curves and 40 sequential evaluation curves. The remaining 651 points follow the paid 450-point prefix in the same approach. The two readings share the stage, the response curve and the instantaneous conditions. This tests transfer between response levels under those conditions. It cannot isolate a heater effect, diagnose marker motion, establish cross-device uncertainty, establish usable lead time, prove a hardware saving or validate a new acquisition schedule. The 3,600-count target is a local fitted estimate with measurement error. The low-level side check gave 0.3330 nm MAE.

## Independent checks

- Read the public directory derivative, range metadata and stored bytes only. Verified all filenames, chronology, ZIP signatures, CRCs, lengths and member hashes, then checked the design, result and completion manifests. The complete manifest has SHA-256 `b292fceb3e2475a4ba2c7ad4e8d7ec7a64fb0f737f066b93546e035eb0fc94ee`. This verifies local digest consistency. It does not independently verify the publisher's full ZIP hash.
- Parsed 1,101 finite six-column observations per approach. Used columns 3 and 4 as the stage z coordinate and AFM amplitude from the [record description](https://zenodo.org/records/7318734). Converted metres to nm after subtracting a shared stage origin for numerical stability. Mean step per test file ranged from 0.099687 to 0.100336 nm, consistent with [the acquisition description](https://link.springer.com/article/10.1007/s41871-022-00143-9).
- Independently fitted all 150 local intercepts by centered least squares, including the −4,800-count diagnostic. Checked sample counts, strict selection windows, slope and bracketing. No-current forecasts used completed approaches only. The high-response predictor used the first 450 observations (44.57–45.19 nm). The 12,000-count fit ended by row 447. The 3,600-count fit began at or after row 451. Indices are one-based.
- Verified all 130 history, prefix and target events in the stored order. Each archived forecast was reconstructible from its permitted prefix. This establishes information sufficiency in the replay. File hashes and event order alone do not attest to a physical controller's timing.
- Regenerated the same 10,000 circular block index sets using PCG64 seed 140635377831, eight blocks of five per draw. Computed each method's 40 potential block means first, combined the chosen means for each draw, reselected the best comparator, then computed inclusive percentiles. All three interval endpoints agreed within 3.24 × 10⁻¹⁰ nm. Dependence and a single session preclude population inference.

The portable [audit](audit.py) checks the published file ranges, every intercept and every prediction against the archived records. Its input paths refer to this folder. Local launch checks used by the study supervisor are kept out of the portable audit.
