# 1.5 · Predict optical brightness

Equal-sized row and column holdouts give pooled errors of 99.786, 76.383 and 70.851 counts for the baseline, registered height and channel selection. These measure one previously examined field.

## Check the saved result

From the repository root with Python 3.10 or later, run

```sh
python3 -B tools/reproduce.py 1.5 --details
```

## Run with inputs

Follow the [isolated setup](../../../REPRODUCIBILITY.md#isolated-setup) for this task first. Run the following in the copied reproduction folder.

Use Python 3.12. Download all 15 files from [Zenodo 24968106](https://zenodo.org/records/24968106) with the original filenames. The first stage checks publisher digests. The remaining stages fit the models and write `out/evaluation.json`.

```sh
python3 -m pip install -r requirements.txt
PLB_DATA15=/absolute/path/to/files bash run.sh
```

## Verification scope

The complete source-file replay reproduced all three pooled errors to the reported precision. This does not resolve fine emission width.
