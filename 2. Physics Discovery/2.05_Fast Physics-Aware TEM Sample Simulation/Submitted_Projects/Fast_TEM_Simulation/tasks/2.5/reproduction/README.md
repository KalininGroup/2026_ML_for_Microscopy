# 2.5 · Generate TEM previews

Equal weighting across 17 simulated specimen types gives 0.33082 for the fixed filter and 0.39803 for the selected generator.

## Check the saved result

From the repository root with Python 3.10 or later, run

```sh
python3 -B tools/reproduce.py 2.5 --details
```

## Run with inputs

Follow the [isolated setup](../../../REPRODUCIBILITY.md#isolated-setup) for this task first. Run the following in the copied reproduction folder.

Use Python 3.12, NumPy 2.5.1, SciPy 1.18.1, h5py and PyTorch 2.12.1 with CUDA. Check out [EDMORE](https://github.com/ben-mengz/EDMORE/tree/4d8f5d606af7915a44ecdff2b3c5c902c5bc9d9b) and the [challenge code](https://github.com/christophys/MLM3_Challenges/tree/e87da644bd550933a3cc0ddb9ec11f6263c3587f) at those revisions. Supply trusted `weights-all.pt` and `weights-1600.pt` beside `replay.py`. The checker verifies both digests. For each of the 170 entries in [frames.json](frames.json) place the 16 released NOMAD patches at `data/<sample>/<frame>_p*.nxs`.

```sh
EDMORE=/absolute/path/to/EDMORE PYTHONPATH=/absolute/path/to/MLM3_Challenges python3 replay.py
```

## Verification scope

Reassembling all 2,720 input patches reproduced both scores within 0.00001 on GPU. The test covers preview quality with the archived models. It omits training, timing and the secondary track.
