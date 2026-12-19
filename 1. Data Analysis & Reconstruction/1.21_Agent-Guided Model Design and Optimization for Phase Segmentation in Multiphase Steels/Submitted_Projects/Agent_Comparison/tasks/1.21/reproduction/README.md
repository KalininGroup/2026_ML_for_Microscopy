# 1.21 · Measure steel phase fractions

Mean area error across the 20 validation fields was 4.884 percentage points initially, 4.340 with continued training and 3.690 with the revised loss.

## Check the saved result

From the repository root with Python 3.10 or later, run

```sh
python3 -B tools/reproduce.py 1.21 --details
```

## Run with inputs

Follow the [isolated setup](../../../REPRODUCIBILITY.md#isolated-setup) for this task first. Run the following in the copied reproduction folder.

Use Python 3.12 with CUDA. Place original DP800 pairs in `inputs/training/input/` and `inputs/training/output/` using [split.json](split.json). The full training path checks file hashes before fitting the initial model and two branches.

```sh
python3 -m pip install -r requirements.txt
bash run.sh
```

For inference alone put trusted `B0.pt`, `continuation.pt` and `dice.pt` under `checkpoints/` in a fresh copy. Then run

```sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8
for m in B0 continuation dice; do python3 model_cuda.py "$m" --replay validation; done
```

## Verification scope

All 60 validation maps matched using the original checkpoints. Fresh training was not repeated. One training field overlaps a validation field. The official split is unresolved.
