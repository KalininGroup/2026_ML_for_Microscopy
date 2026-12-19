# How to reproduce every result

Moved here from section 4 of the earlier README draft (commit `66fe28f`) so that `README.md` can stay short. Section references below (§2, §5) are to that earlier draft; the long write-up is now `docs/DETAILS.md`. Commands added after it was written are at the end. Updated on 16 Dec: the one-field tool (its default rule changed) and E16 to E22.

Run everything from the repository root. On Windows, use `.venv\Scripts\python.exe` for `python`. Only training, the prediction cache and the other-microscope check need a GPU; everything else runs on a CPU from the cached probability maps.

**Install** (versions used: Python 3.12.1, torch 2.14.1+cu126, `segmentation_models_pytorch` 0.6.0, timm 1.0.32, OpenCV 5.1.0 headless, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2):

```
python -m venv .venv
python -m pip install -r requirements.txt          # the starter package (pip install -e .[dev]), incl. src/ours
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126   # torch for your own CUDA, first
python -m pip install -r requirements-entry.txt    # the other extra packages, pinned
```

**Data and starter baselines** (CPU):

```
python scripts/download_data.py                                               # 12 fields x 4 views, standard 1024 crops
python scripts/download_data.py --prepare-only --crop 0 --output data/processed_full   # full frames, for training
python scripts/run_baseline.py --data data/processed --output results/public --abstain
python scripts/run_baseline.py --data data/processed --output results/public_otsu --method otsu --abstain
python scripts/data_checks.py           # results/data_checks/: fractions, noise floor, registration
python scripts/label_alignment.py       # view-to-label offsets
python scripts/boundary_profile.py      # results/boundary/: grey level across the label edge
```

**Training and prediction cache** (GPU; 10–14 minutes per model on an RTX 4070 Laptop GPU, peak GPU memory 3580–3780 MiB as logged):

```
python -m ours.queue --stages outer0 inner0 outer12
```

This trains each model and then caches its probability maps (`runs/`, `cache/probs/`; both are not in the repository). One model at a time:

```
python -m ours.train --data data/processed --train-data data/processed_full --fold outer_AsCast --seed 0
python -m ours.predict --data data/processed --fold outer_AsCast --seed 0
```

The six D2 inner models were made one at a time, for `<fold>` in `inner_AsCast inner_Q980_0h_WC inner_Q980_9h_AC` and `<seed>` in `1 2`:

```
python -m ours.train --data data/processed --fold <fold> --seed <seed> --out-root runs --train-data data/processed_full --log-dir logs
python -m ours.predict --data data/processed --fold <fold> --seed <seed> --out-root runs --cache-root cache/probs
```

**No training needed:** `python scripts/fetch_weights.py` downloads the nine trained outer models (840 MiB; `--fold outer_AsCast` for three) and checks each SHA-256 against `weights_manifest.json`. Then run `ours.predict` (second line above) to fill the cache, or `ours.measure` without `--from-cache`. In the browser: [`notebooks/02_try_our_method.ipynb`](https://colab.research.google.com/github/neal4146/michack3-reliable-sem/blob/main/notebooks/02_try_our_method.ipynb) in Colab.

**Experiments** (CPU, from the cache):

```
python -m ours.evaluate e1 --data data/processed --cache-root cache/probs --seeds 0 --out results/e1 --baseline-dirs results/public results/public_otsu
python -m ours.evaluate e1 --data data/processed --cache-root cache/probs --seeds 0 1 2 --out results/e10 --baseline-dirs results/public results/public_otsu
python scripts/inner_check.py
python -m ours.evaluate e2 --data data/processed --cache-root cache/probs --seeds 0 1 2 --out results/e2
python -m ours.evaluate e3 --data data/processed --cache-root cache/probs --seeds 0 1 2 --inner-seed 0 --out results/e3 --states bse_low bse_low+se_low bse_low+se_low+bse_high bse_low+bse_high
python -m ours.policy --data data/processed --cache-root cache/probs --risk-models results/e3/risk_models.json --seeds 0 1 2 --out results/e4 --baseline-dirs results/public results/public_otsu
python -m ours.policy --data data/processed --cache-root cache/probs --risk-models results/e3/risk_models.json --seeds 0 1 2 --out results/e4_bse_low_bse_high --baseline-dirs results/public results/public_otsu --arm bse_low bse_high
python -m ours.phase_errors --data data/processed --raw data/raw --cache-root cache/probs --seeds 0 1 2 --out results/e6
python scripts/e6_boundary_bands.py
python scripts/e7_dwell_rescue.py
python scripts/fig1_headline.py
python scripts/fig_error_cost_raw.py    # results/e4_figures/
python scripts/human_review_figs.py
```

D2 (post hoc), for `<s>` = 1 and 2, then E9 (post hoc):

```
python -m ours.evaluate e3 --data data/processed --cache-root cache/probs --seeds <s> --inner-seed <s> --out results/e3_seed<s> --states bse_low bse_low+se_low bse_low+se_low+bse_high bse_low+bse_high
python -m ours.policy --data data/processed --cache-root cache/probs --risk-models results/e3_seed<s>/risk_models.json --seeds <s> --out results/e4_seed<s> --baseline-dirs results/public results/public_otsu
python -m ours.policy --data data/processed --cache-root cache/probs --risk-models results/e3_seed<s>/risk_models.json --seeds <s> --out results/e4_seed<s>_bse_low_bse_high --baseline-dirs results/public results/public_otsu --arm bse_low bse_high
python scripts/e9_extrapolation_guard.py
```

E8 and E8b (post hoc; the two-seed ensembles use `--members 0 1` and so on), then E11 (post hoc):

```
python -m ours.ensemble build --members 0 1 2 --out cache/probs_ens/s012
python -m ours.ensemble e3 --ensemble cache/probs_ens/s012 --seed-features --out results/e8_ensemble/e3
python -m ours.ensemble e4 --ensemble cache/probs_ens/s012 --risk-models results/e8_ensemble/e3/risk_models.json --out results/e8_ensemble/e4 --baseline-dirs results/public results/public_otsu
python -m ours.ensemble e4 --ensemble cache/probs_ens/s012 --risk-models results/e8_ensemble/e3/risk_models.json --out results/e8_ensemble/e4_bse_low_bse_high --arm bse_low bse_high --baseline-dirs results/public results/public_otsu
python -m ours.ensemble e3 --ensemble cache/probs_ens/s012 --fixed-model seed_frac_spread --out results/e8b_fixed/e3    # then the two e4 commands with results/e8b_fixed
python scripts/e11_seed_spread_rule.py    # needs results/other_sem/roi_results.csv and results/e8_ensemble/e3
```

Independent check of E3 and E4 (prints the report kept as `results/verify/report_*.txt`); for D2, add `_seed<s>` to the three result folders:

```
python scripts/verify_e3_e4.py --e3 results/e3 --e4 results/e4 --e4-bse results/e4_bse_low_bse_high --data data/processed --cache-root cache/probs
```

The E1 and E2 tables were made with an earlier, uncommitted version of `evaluate.py` (see `results/README.md`); the current file reproduces their per-field results exactly (notebook below).

**Reproduction notebook.** `notebooks/02_reproduce_results.ipynb`, saved with its outputs, re-runs from the cache E1 (seed 0 and seeds 0–2), E2, E3, E4 (both orders), E6 and the E6 bands into a temporary folder and compares the 13 per-field CSV files it writes with those in `results/`: 8 of 8 PASS, largest numeric difference 0, 1.8 minutes on a CPU (needs `opencv-python-headless`). Without the data (or with `REPRO_DATA` set to an empty folder) it runs a CPU smoke test on the starter's synthetic data in about 6 minutes; its numbers mean nothing. That needs torch and `segmentation-models-pytorch` 0.6.0; the first run downloads the ResNet-34 ImageNet weights (about 85 MB).

**Other microscopes** (GPU; fetches 378 single files, images and masks, from the Zenodo archive by HTTP range, never the whole 4.3 GB archive; list in `results/other_sem/downloads.csv`):

```
python -I scripts/other_sem_fetch.py
python -I scripts/other_sem_eval.py
```

**One field, one command.** `ours.measure` runs the agreement rule of E12 (the default, `--rule agreement`, limit `--tau 2.5`) on one field: the three outer models of the field's fold read the fast BSE image; if their range is at most 2.5 pp the mean is accepted, otherwise the slow BSE image is taken and fused per model and the test is repeated; otherwise no answer. It prints each step, the fraction and the decision, and writes a card, an overlay and one row per step in `agreement_log.csv` (readings, range, decision, reason, beam so far) under `--out` (default `results/cards/`). For a field of the dataset, using the models that never saw its specimen (CPU with `--from-cache`; without it the models run, on the GPU if there is one):

```
python -m ours.measure --roi AsCast_Detail_Nital --from-cache
```

For image files of a new field (2-D greyscale PNG, TIFF or .npy; `--fold` names which trained models to use):

```
python -m ours.measure path/to/bse_low.png --fold outer_AsCast                               # prints REQUEST bse_high if the slow scan is needed
python -m ours.measure path/to/bse_low.png --high path/to/bse_high.png --fold outer_AsCast
```

If the rule needs the slow scan and `--high` is not given, the decision is `REQUEST bse_high`; nothing is guessed. Give `--dwell bse_low=SECONDS bse_high=SECONDS` to have the beam reported for image files. The preregistered fitted check, which failed, is kept as `--rule fitted` (with `--seed`, `--arm`, `--level`, `--risk-models`, `--calibration`, `--se`); the agreement rule refuses those options. All three forms were run on 16 Dec in the working copy: the dataset form from the cache (fast 66.3, 68.0, 70.6 %, range 4.32 pp, REQUEST bse_high; fused 62.6, 63.8, 64.8 %, range 2.27 pp, ACCEPT 63.7 %; beam 34.3 fast-scan units), and the image-file form on CPU on PNG copies of the same field's two crops (the same readings; range 4.31 pp on CPU; REQUEST bse_high without `--high`, ACCEPT 63.7 % with it). A fresh clone has no weights and no cache: run `python scripts/fetch_weights.py` first and leave out `--from-cache`.

**Tests** (CPU): `python -m pytest`. Tests that need torch, OpenCV or the downloaded data are skipped when these are missing.

## Added later: E12, E13, E14 and the report tables

E12 reads `results/e3*/heldout.csv`, `results/e3*/calibration.csv` (seeds 0, 1, 2, so E3 and the D2 runs above come first), `results/other_sem/roi_results.csv` and the cached other-microscope maps in `cache/other_sem/` that `scripts/other_sem_eval.py` writes (GPU). Then, on a CPU from the caches, except E13, which runs the inner models in `runs/` (GPU if available):

```
python scripts/e12_seed_agreement_rule.py    # E12 -> results/e12_seed_agreement_rule/
python scripts/e12_verify.py                 # independent check of the 12-field numbers
python scripts/e14_training_thresholds.py    # E14 -> results/e14_training_thresholds/
python scripts/report_tables.py              # per-specimen tables, random controls, file IDs -> results/report_tables/
python scripts/e13_dwell.py --stage validate # E13 -> results/e13_dwell/
python scripts/e13_dwell_verify.py           # independent check of the E13 table
```

`scripts/e13_dwell.py --stage main` runs only if the validation passes; it did not (`results/e13_dwell/summary.md`).

## Added later: E15 (post hoc, trained with extra images)

Needs the other-microscope images in `data/other_sem/raw/` (`scripts/other_sem_fetch.py`) and a GPU for the first two steps. Run with `-I`, because the fetched images are untrusted files.

```
python -I -u scripts/e15_queue.py                       # 9 outer models, one at a time -> runs_e15/, logs/e15_training_log.csv
python -I -u scripts/e15_evaluate.py --check-starter    # the evaluation code on a starter-only model (needs runs/) -> results/e15_extra_images/starter_check.md
python -I -u scripts/e15_evaluate.py                    # fractions only, no maps -> results/e15_e1, e15_e12/heldout.csv, e15_other_sem
python -I scripts/e15_summary.py                        # tables next to the starter-only numbers, E12 rule and sweep
python -I scripts/e15_check.py                          # separate pandas recomputation of the E12 headline -> results/e15_e12/check.md
```

## Added 16 Dec: figures, E16 to E22

**README figures** (CPU, from saved E12 rows; each also writes a small CSV of the totals it plots):

```
python scripts/fig_headline_v2.py              # results/figures/headline_v2.png, headline_v2_numbers.csv
python scripts/fig_error_cost_coverage.py      # results/figures/error_cost_coverage.png, error_cost_coverage_numbers.csv
python scripts/fig_shell_misses.py             # results/e16_shells/missed_9h_overviews.png
```

**E16 and E17** (post hoc; GPU for the queue and the evaluation). Run with `-I`, because E17 reads the fetched other-microscope images:

```
python -I -u scripts/e16_queue.py                         # 9 outer models with painted shells -> runs_e16/, logs/e16_training_log.csv
python -I -u scripts/e16_evaluate.py --check-starter      # the evaluation code on a starter-only model -> results/e16_shells/starter_check.md
python -I -u scripts/e16_evaluate.py                      # E16 models (runs_e16)
python -I scripts/e16_summary.py                          # results/e16_shells/summary.md, tables.md
python -I scripts/e16_check.py                            # separate pandas recomputation -> results/e16_shells/check.md
python -I -u scripts/e17_queue.py                         # E15 images + E16 shells -> runs_e17/, logs/e17_training_log.csv
python -I -u scripts/e17_evaluate.py --check-starter
python -I -u scripts/e17_evaluate.py
python -I scripts/e17_summary.py                          # results/e17_combined/summary.md, tables.md
python -I scripts/e17_check.py                            # results/e17_combined/check.md
```

**E18** (post hoc, partial slow rescan):

```
python -I -u scripts/e18_rescan.py --stage pilot --part crop        # CPU, inner rows, optimistic bound
python -I -u scripts/e18_rescan.py --stage pilot --part predict     # GPU, real windows, inner models
python -I -u scripts/e18_rescan.py --stage pilot --part report      # results/e18_rescan/pilot.md
python -I -u scripts/e18_rescan.py --stage main --confirm-main-run  # GPU, 12 held-out fields, run once
```

**E19** (new metal, blind labels; run once on 17 Dec with `--labeller "Chenxuan Zhang" --allow-partial`). Fetch and prepare the eight images, build the labelling page, save the labels and their SHA-256, and only then predict and score. `scripts/e19_predict.py` refuses to read any image until the label files are saved and hashed in `logs/e19_labels_sha256.txt`:

```
python -I scripts/e19_fetch.py                            # data/e19/raw/ (single files from two Zenodo records)
python -I scripts/e19_prepare.py                          # info bar cut, 19.2 nm/px, central 2048 px -> results/e19_new_metal/prepared.csv
python -I scripts/e19_make_label_page.py                  # tools/label_new_metal/index.html
python -I scripts/e19_labels.py write EXPORT.json         # label files and logs/e19_labels_sha256.txt
python -I -u scripts/e19_predict.py --labeller NAME       # GPU, once, behind the label guard
python -I scripts/e19_score.py                            # CPU
```

**E20** (post hoc; failed its validation) and **E21** (post hoc, descriptive), CPU:

```
python -I scripts/e20_field_sampling.py                   # results/e20_field_sampling/
python -I scripts/e21_count_both_ways.py                  # results/e21_count_both_ways/ (overlays are not kept in git)
```

**E22** (a person marks 100 dots on the 8 unanswered images; not marked yet):

```
python -I scripts/e22_make_dot_page.py                    # tools/dot_check/index.html, results/e22_dot_check/dots.csv, images.csv
python -I scripts/e22_score.py EXPORT.json --check-only   # checks the exported marks; reads no label
python -I scripts/e22_score.py EXPORT.json                # checks, then the scores
```

**The closed loop** (`src/ours/loop.py`): the same rule, asking a microscope for each scan. CPU with `--from-cache`; without it the three models read every scan (GPU if present). The log goes to `--out` (default `results/loop/`):

```
python -m ours.loop --from-cache                              # replay of the 12 held-out fields: 12 answers, 3 slow scans, 7.25 x
python -m ours.loop --set other-sem --from-cache              # the 35 other-microscope fast BSE images: 27 answers, 8 without, 7.21 x
python -m ours.loop --from-cache --beam-limit 25              # no scan past 25 s of beam in the session
python -m ours.loop --folder D:/scans --fields pos01 pos02 --fold outer_AsCast --dwell bse_low=3e-7 bse_high=1e-5 [--timeout 600]
```

The first three were run on 16 Dec with `--out` set to a scratch folder and gave the numbers above (beam limit: 9 answers, 3 without, 24.96 s). The folder form, for an SEM without a programming interface, was started with `--timeout 5` and no files: it printed which scan to save where, timed out and ended with exit code 3, as documented. It has not been tried on a real microscope. For a microscope with a Python interface, see the example in the docstring of `src/ours/loop.py`.

**E23** (nine freshly trained models; GPU for the first two steps, 10 to 14 minutes per model):

```
# for <fold> in outer_AsCast outer_Q980_0h_WC outer_Q980_9h_AC and <seed> in 3 4 5:
python -m ours.train --data data/processed --train-data data/processed_full --fold <fold> --seed <seed> --out-root runs --log-dir logs
python -m ours.predict --data data/processed --fold <fold> --seed <seed> --out-root runs --cache-root cache/probs
python -I scripts/e23_other_sem_predict.py --check    # must say PASS
python -I scripts/e23_other_sem_predict.py            # GPU: seeds 3 to 5 on the other microscopes
python -I scripts/e23_fresh_models.py                 # results/e23_fresh_models/
python -I scripts/e23_verify.py                       # independent recomputation
python scripts/e23_averages.py                        # means over the 20 trios
```
