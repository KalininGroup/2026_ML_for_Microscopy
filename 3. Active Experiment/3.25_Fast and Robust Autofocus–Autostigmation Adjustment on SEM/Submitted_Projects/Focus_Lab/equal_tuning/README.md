# Reproduce the equal-tuning run

The [local registration](../PREREGISTRATION_325_EQUALTUNING.md) governs this comparison. The 40 volumes and fixed classical feasibility results were previously observed. Per-date rates and descriptive intervals are in [decision.json](results/decision.json). The seven dates are not guaranteed to be independent specimens.

## Fast verification

From the repository root, `python -I -B equal_tuning/verify.py` reads only saved results and pinned files. It checks the input manifest, validation exclusions, selection arithmetic, stop positions, charges, travel, matched controls and paired date statistics. This path requires NumPy. It does not refit trees.

## Full reproduction

Use the research environment and a fresh destination. Install the pinned dependencies for numerical reproduction from the repository root. Start a new run instead of editing the original directory.

```sh
python -I -B equal_tuning/run.py seal my_run
python -I -B equal_tuning/run.py run my_run
python -I -B equal_tuning/check_paths.py my_run
python -I -B equal_tuning/verify.py my_run --write
```

The full run uses 21 distinct inner models and seven outer models. Every inner fit excludes both the outer test date and the inner validation date. Search and zero-command policies require no learned parameters. Their outcomes are reused only on permitted dates. The four-scale comparison is the subset of classical candidates with a fixed score. The four primary arms and two matched controls are encoded in that order. The selected score index is integer division of the menu index by three. The remainder selects (1), (2,1) or (3,1). See [kernel.py](kernel.py). The archived Python controller provides the reference for complete trajectory replay.

Each volume receipt contains `records[arm,target_index,start_index,metric]` and `paths[arm,target_index,start_index,request]`. A local position index is 16 × focus + 4 × X + Y. Indices run from 0 to 63. Unused path slots contain −1. Metrics are exact hit, charged requests, Manhattan grid travel, explicit budget guard and exact hit at fixed convergence. Correction vectors use the two neighboring focus measurements. An inaccessible pair has a sentinel vector that must never be read.

To rebuild the score cache, set SEM_DATA to the unpacked [SEM-FASTGym V1.0](https://doi.org/10.5281/zenodo.25042491) folder containing vol_01 through vol_40. Run `python -I -B equal_tuning/prepare.py rebuilt.npz --compare equal_tuning/scores.npz`. This checks source image hashes and numerical equality without changing the saved cache. The first import attempt stopped before scoring. See [preflight_01/STOP.txt](preflight_01/STOP.txt).
