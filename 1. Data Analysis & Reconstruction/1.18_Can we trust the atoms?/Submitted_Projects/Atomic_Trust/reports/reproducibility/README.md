# Reproducibility evidence

The final results (`reports/final/`) come from the Kaggle notebook on a Tesla T4. To show that they do not
depend on that machine, the same commit was run again, independently, on Modal (NVIDIA L4, 32 CPU cores),
from an empty cache. Three checks follow. Every table in the linked files is written by a script from the
result files; no number is typed by hand.

| Check | What is compared | Result | Details |
|---|---|---|---|
| 1. Starter reproduction | published starter numbers, both platforms | all 6 published F1 / error pairs matched on both; the two platforms agree to about 1e-16 | `reports/final/reproduction.json`, `modal_l4/reproduction.json` |
| 2. Kaggle T4 against Modal L4 | everything frozen before evaluation | same main track (supervised U-Net + v1), same acceptance rule (threshold 0.5, at most 10 % failures); 14 of 14 tracks without in-run training identical in F1 and error; learned tracks within 0.0012 F1 | [kaggle_vs_modal_development.md](kaggle_vs_modal_development.md) |
| 3. Same run twice from scratch | every result of the 3-scene run, ladder, experimental and Wei | 21 of 21 tracks without in-run training give the same F1 on every set; learned tracks within 0.0053 F1 | [smoke3_twice_from_scratch.md](smoke3_twice_from_scratch.md) |

**What is exact and what is not.** Everything that does not involve a network trained during the run (raw
images, the six classical enhancers, detectors v1 and v2, the published ParticleLocSeg network) reproduces
exactly: same detected columns, same F1, same failure rate; with BM3D the mean position error differs by less
than 0.001 px (floating-point noise in its transforms). The networks trained in the run (supervised U-Net,
Noise2Void U-Net, heatmap U-Net ensemble) use fixed seeds, but GPU convolution kernels do not fix the order of
floating-point additions, so they differ slightly between runs. These differences (at most 0.005 F1) are
far smaller than the 95 % scene-bootstrap intervals reported with every result, and they do not change any
decision frozen before evaluation.

**Scope.** The full Modal run reproduced the whole development stage and then stopped during evaluation,
after about 40 000 of 43 632 jobs, because the Modal storage volume it used allows at most 500 000 files
and the cache holds one file per image, enhancer and detector (`modal_l4/modal_run.log`). The evaluation and
transfer stages are covered by check 3. The launcher now uses a version-2 Modal volume, which has no file limit.

## Files

| File | Content |
|---|---|
| `kaggle_vs_modal_development.md` | check 2, written by `scripts/compare_freeze.py` |
| `smoke3_twice_from_scratch.md` | check 3, written by `scripts/compare_runs.py` |
| `modal_l4/` | freeze, development log, Learn-then-Test table, starter reproduction and log of the Modal run |
| `environment_modal.txt` | exact package versions of the Modal image (`pip freeze`), commit 42a8616 |

## Run the checks yourself

```bash
pip install modal && modal setup
modal run scripts/modal_run.py::main --smoke              # 3-scene run (~15 min, L4 + 32 cores)
modal run scripts/modal_run.py::check_repro               # rerun it from scratch, write check 3
modal run --detach scripts/modal_run.py::main             # full run (~3 h); then ::download
python scripts/compare_freeze.py reports/final/freeze.json results/freeze.json --out compare.md
```

Without Modal, the Kaggle notebook and the local commands of the main README give the same runs.
