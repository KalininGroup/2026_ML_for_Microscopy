# 2.1 · Replay domain motion

The shared step forecast averaged 30.578 nm absolute error versus 31.984 for persistence and 32.910 for simple warp. Each series receives equal weight.

## Check the saved result

From the repository root with Python 3.10 or later, run

```sh
python3 -B tools/reproduce.py 2.1 --details
```

## Run with inputs

Follow the [isolated setup](../../../REPRODUCIBILITY.md#isolated-setup) for this task first. Run the following in the copied reproduction folder.

Use Python 3.12 and the original [Zenodo files](https://zenodo.org/records/23320090). Place `CC Series.zip`, `DD Series.zip`, `HH Series.zip` and `pfm_series_metadata.csv` under `inputs/`. Use metadata from the [organizer revision](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/1f534a229ef7a149782220b2094428c85e434ff6).

```sh
python3 -m pip install -r requirements.txt
bash run.sh
```

## Verification scope

The native replay regenerated `outputs/frame-losses.csv` byte for byte. Steps with no matched endpoint remain unscored.
