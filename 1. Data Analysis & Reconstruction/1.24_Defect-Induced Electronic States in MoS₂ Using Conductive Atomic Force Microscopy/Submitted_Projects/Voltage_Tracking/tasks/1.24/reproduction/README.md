# 1.24 · Check repeated site currents

Both repeats passed for 107 of 246 site, direction and bias combinations.

## Check the saved result

From the repository root with Python 3.10 or later, run

```sh
python3 -B tools/reproduce.py 1.24 --details
```

## Run with inputs

Follow the [isolated setup](../../../REPRODUCIBILITY.md#isolated-setup) for this task first. Run the following in the copied reproduction folder.

Use Python 3.12 with NumPy, SciPy, opencv-python-headless and igor2. Keep the neighboring `solutions/discovery/candidate.py`. Place the 328 native organizer files under `inputs/raw/` as `MoS2_NNNN.ibw`. The [roster](roster.json) also records reference filenames for voltage checks.

```sh
bash run.sh
```

The first scan numbers are 24, 106, 481 and 563. The analysis writes two tracking tables and two broad-feature tables under `results/`.

## Verification scope

The four result tables matched the originals byte for byte. A supported pair does not prove continuity of site identity across a gap.
