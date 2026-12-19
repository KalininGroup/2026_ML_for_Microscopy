# 1.25 · Replay sparse STEM detections

At 10% sampling, the reconstruction-first pipeline scored 0.59677 F1 and direct detection scored 0.60004. F1 pools correct detections, false calls and misses across the 60 masks at each rate.

## Check the saved result

From the repository root with Python 3.10 or later, run

```sh
python3 -B tools/reproduce.py 1.25 --details
```

## Run with inputs

Follow the [isolated setup](../../../REPRODUCIBILITY.md#isolated-setup) for this task first. Run the following in the copied reproduction folder.

Use Python 3.12 with CUDA, PyTorch 2.12.1, NumPy 2.5.1, SciPy 1.18.1 and Pillow 13.0.0. Supply EMSeek WSe₂ frames 88 through 107 as `inputs/WSe2/image/88.png` through `107.png` and matching `bbox/88.txt` through `107.txt` under the same WSe2 directory. Supply the original trusted `model/aware-4500.pt` and `model/direct-4500.pt`. [thresholds.json](thresholds.json) pins both hashes and every threshold.

```sh
python3 infer.py
```

The script generates identical masks for both arms from three seeds and eight rates. It compares all six counts per pair in `counts.csv` with the recorded rows.

## Verification scope

Disabling reduced-precision TF32 convolutions reproduced all 480 paired records on CUDA. Enabling them changed 18 rows. CPU results may also differ. This check covers inference with fixed weights on previously examined frames.
