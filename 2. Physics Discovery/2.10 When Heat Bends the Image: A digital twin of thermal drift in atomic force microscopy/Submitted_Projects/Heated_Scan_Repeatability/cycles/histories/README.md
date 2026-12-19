# Heat histories · Offline results check

Run this command in the extracted histories folder with Python 3.9 or later. The verifier uses only the standard library and writes no files.

```sh
python3 -I -B -S verify_histories.py
```

You can also pass the evidence folder as a positional argument. A successful check prints `PASS` and exits with status 0. A missing or altered evidence file causes a nonzero exit. Preserve the original file bytes, including CSV line endings.

## What to expect

The combined command and four-thermometer rule (HF) saved **110.88 seconds** on average against a fixed 414-second wait. HF had no early starts in 768 simulated cases. The fastest qualifying empirical controls averaged **10.58 seconds less** than HF and started early once. The adaptive superiority criterion failed. Four thermometers alone reproduced every HF decision.

## What is reproducible here

- The [protocol](heaters15.md), [settings](heaters15.json), [512 calibration summaries](training.csv) and [thresholds](trained.json) define the comparison.
- [Recorded histories](episodes.jsonl), [waits](releases.csv), [oracle times](oracle.csv) and `scores.npz` cover 768 paired cases and 16 methods including the oracle.
- The verifier checks 12 evidence hashes, 12,288 releases, threshold arithmetic, early starts, one-sided risk limits, throughput, paired gains and losses, and agreement with the [saved audit](verification.json). See [outcomes](outcomes.csv), [comparisons](comparison.csv) and [boundary checks](checkpoints.csv).

This is a tally check. It compares the recorded intervals with the audit receipt. It does not generate histories, run the physics model, rebuild the original calibration traces or repeat the bootstrap. The included scientific source files describe the model and policies. The results concern the stated simulation and 1 nm target. Hardware performance remains untested.
