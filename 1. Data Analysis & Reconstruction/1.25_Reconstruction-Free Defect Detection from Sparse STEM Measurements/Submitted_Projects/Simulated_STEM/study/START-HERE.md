# Sparse STEM · What can I reproduce?

[Overview](../README.md) · [Paper](../docs/Sparse-STEM-paper.pdf) · [Notebook](Study.ipynb) · [Input formats](INPUTS.md) · [Evidence guide](RELEASE.md)

All commands here start at the **repository root**. The [detailed physical reader guide](README.md) instead starts in `study/`.

## 1. Verify the archived CNN comparison

No packages or data download are required. Use CPython 3.12 with assertions enabled.

```sh
python3.12 -IBS check_results.py
python3.12 -IBS study/check_package.py
```

The [first check](../check_results.py) reads the counts and original timing rows. Look for 52.34 versus 71.48 ms at 20% sampling, +0.3431 F1 percentage points from unrounded values and a final `PASS`. Precision on the direct detector’s noisy views alone was 89.7%, below the 90% target. The [second check](check_package.py) verifies the study inventory, saved notebook outputs and separate sparse-field recovery arithmetic. Neither reruns the CNNs.

[Study.ipynb](Study.ipynb) opens with those results. [All 30 rows and study settings](CNN-METHOD.md) identify the split, masks, cutoffs and input source. The field-wide neural study’s original training and inference code, raw EMSeek inputs, fitted weights and Fourier training procedure are excluded.

## 2. Inspect a known input, prediction and match

The [physical example](example/README.md) uses one project-generated drawing. To inspect saved outputs immediately, run

```sh
python3.12 -IBS study/example/verify.py
```

This checks the [209,715 observed positions](example/packet.csv), [planted sites](example/targets.csv) and [stored outputs](example/expected.json). In the direct list, rank 1 is a match at 0.146 px. Rank 98 is a false call at 42.251 px. No learned model runs in this example.

## 3. Recompute the physical lists and visual demonstration

These commands use a new local environment and new output locations. For an offline installation with matching local wheels, add `--no-index --find-links "$WHEELS"` after `pip install`.

```sh
WORK="$(mktemp -d)"
python3.12 -m venv "${WORK:?}/env"
. "${WORK:?}/env/bin/activate"
python -m pip install -r study/requirements.txt
python -m pip check
python -IB study/run.py packet --field-id 1 --fraction 20 --arm both \
  --input study/example/packet.csv --out "${WORK:?}/my-sites.json"
python -IBS study/example/verify.py "${WORK:?}/my-sites.json"
python -IB study/run.py demo --out "${WORK:?}/demo"
printf '%s\n' "$WORK/demo/report.html"
```

Open the printed HTML path. The physical direct reader returns 99 candidates on the native 20% drawing, and periodic reconstruction returns 98. The example also exercises all five masks. A withheld result or an empty list cannot rule out a defect.

- For your own recorded packet or labeled full fields, use the same environment and run `cd study` before following the [input guide](INPUTS.md).
- For more extensive checks, run `python -IB study/run.py verify` from the repository root. See [verification scope](VERIFICATION.md).
- To rerun the notebook, use its [separate environment](README.md#reproduce-the-notebook). It checks archived CNN arithmetic, then exercises the physical demonstration and reviews the separate physical studies.

[Statistical limits](STATISTICS.md) · [Sources and notices](ATTRIBUTION.md) · [Research contributions](../CONTRIBUTIONS.md)
