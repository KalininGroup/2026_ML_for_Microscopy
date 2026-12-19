# 1.16 · Replay the synthetic example

Slots 1 and 3 of the same synthetic field independently return column 120, row 76. Within each slot the archived implementations produced matching hashes.

## Check the saved result

From the repository root with Python 3.10 or later, run

```sh
python3 -B tools/reproduce.py 1.16 --details
```

## Run with inputs

Follow the [isolated setup](../../../REPRODUCIBILITY.md#isolated-setup) for this task first. Run the following in the copied reproduction folder.

Use Python 3.12 and NumPy. Keep `../baseline/spare_pattern1_v1.py` beside the reproduction directory. No portal access is needed.

```sh
bash run.sh
```

The script creates two separate inputs, runs the same comparator twice and checks the center in each output ZIP.

## Verification scope

Both synthetic centers reproduced. This example does not validate real frames, Pattern 2 or a historical portal score.
