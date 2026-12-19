# 2.6 · Distinguish physical regimes

With diagonal interactions, the fitted descriptor made 17 errors versus 40 for the textbook features. On the nearest-neighbor grid the counts were 85 versus 70.

## Check the saved result

From the repository root with Python 3.10 or later, run

```sh
python3 -B tools/reproduce.py 2.6 --details
```

## Run with inputs

Follow the [isolated setup](../../../REPRODUCIBILITY.md#isolated-setup) for this task first. Run the following in the copied reproduction folder.

Use Python 3.12. Save the [pinned organizer notebook](https://raw.githubusercontent.com/pycroscopy/IMC21-Workshop/e21bdaf46a70394beca5178330084c698d9b1447/notebooks/13_00_Knowledge_Extraction_FeSeTe.ipynb) as `inputs/IMC21.ipynb`. The launcher checks its SHA-256 before using the generator.

```sh
python3 -m pip install -r requirements.txt
bash run.sh
```

Read `results/spatial-replay.csv`. The diagonal interactions are a local extension.

## Verification scope

The fit and replay reproduced all four error counts on 64 diagonal and 136 nearest-neighbor images. This check covers the spatial test only.
