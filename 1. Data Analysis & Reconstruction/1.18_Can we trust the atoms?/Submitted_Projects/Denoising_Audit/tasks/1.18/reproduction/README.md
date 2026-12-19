# 1.18 · Compare warnings at equal workload

At 42 alerts on ten images the frozen and combined rankings flagged 1 and 5 of 51 unmatched peaks respectively. They caught 28 and 19 of 28 newly missed columns.

## Check the saved result

From the repository root with Python 3.10 or later, run

```sh
python3 -B tools/reproduce.py 1.18 --details
```

## Run with inputs

Follow the [isolated setup](../../../REPRODUCIBILITY.md#isolated-setup) for this task first. Run the following in the copied reproduction folder.

Use Python 3.12 with NumPy and SciPy and the [organizer package](https://github.com/DL4EM/michack3-trustworthy-atoms/tree/cd3a2869c19a840492ccdd50ed6e9e414465baf3) at that revision. Install its dependencies. Use the organizer-imported ParticleLocSeg experimental folder with `manifest.csv`, `metadata.json` and `images/`.

```sh
PYTHONPATH=/absolute/path/to/organizer/src python3 code/check_images.py /absolute/path/to/experimental
```

## Verification scope

The ten-image check reproduced both totals and the matched workload. An unmatched edge peak can have an ambiguous reference.
