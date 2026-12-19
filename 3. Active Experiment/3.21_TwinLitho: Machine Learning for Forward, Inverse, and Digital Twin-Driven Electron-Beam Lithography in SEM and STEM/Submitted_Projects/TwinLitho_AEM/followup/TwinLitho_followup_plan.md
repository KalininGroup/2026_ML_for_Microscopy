# TwinLitho-AEM follow-up plan: dose control, out-of-range shift, documentation, repository

Repository: https://github.com/AEM2026-Molina-Luna/TwinLitho-AEM, base commit 78d23ee (2026-12-15).
Place this file at `followup/TwinLitho_followup_plan.md` in the repository. All new work goes into `followup/` on a new branch.

## 0. Ground rules

- Work on a new branch `followup/dose-and-shift` from 78d23ee. Commit once per work package. Never push, never force-push, never rewrite history without an explicit OK.
- Do not modify the submitted results: `Report.pdf`, `benchmark.csv`, `summary.csv`, `all_scores.csv`, `plans.npz`, `best.pt`, `history.csv`, `baseline.csv`, `train.npz`, `validation.npz`, `TwinLitho_AEM_TU_Darmstadt.zip`. Do not modify `twinlitho.py`, `twinlitho_workflows.py` or `LICENSE` (byte-identical to upstream KenanElibol/TwinLitho 4c700eb). New code imports from them; changed variants live in `followup/`.
- After every change outside `followup/`, run in a temporary copy of the repository: `verify.py` must print `Verified all 32 scores, 20 plans and both virtual bowtie replays.`; `build_site.py` followed by `node test.cjs` must print `64` and a deviation below 1e-10; `git diff --stat` must list none of the submitted files above.
- Tune any hyperparameter on validation layouts (seeds 500–511 from `validation.npz`) only. Benchmark splits (100–103, 200–207, shift) and fresh sets are evaluated once, after the setting is fixed. Report every variant evaluated, not only the best.
- Mark every new number as post-submission and unpublished. Keep it out of the official score table.

## 1. Environment (stop and report after this step)

1. Inventory the machine before creating anything: conda/miniconda, mamba, uv, available Python versions, existing Jupyter kernels, existing `.venv`, GPU. Report the list.
2. Never modify a base environment. Reuse an existing `.venv` only if `pip freeze` matches `requirements.txt`; else create `.venv-followup` with Python 3.11 and exactly the pinned versions (numpy 2.4.6, scipy 1.17.1, torch 2.15.0, matplotlib 3.11.2) plus jupyterlab and nbclient.
3. Pinned versions are a deliberate exception to "use the latest tagged release": the checkpoint and the submitted scores were produced with them. Record the latest tagged releases of these four libraries in the log for information. If an API is missing, report it; do not downgrade.
4. Hardware: experiments use all CPU cores (`torch.set_num_threads(os.cpu_count())`, NumPy/SciPy threads unrestricted). Any timing comparison with submitted numbers uses the submission protocol instead (4 PyTorch threads, `OPENBLAS_NUM_THREADS=1`, five warm-ups). Use a GPU if present, CPU otherwise; the physics optimizer stays in NumPy.
5. Fail-safe: run each experiment first on 3 layouts and extrapolate the runtime. If a step is projected or observed to take more than ~5 min, stop and report. After 3 identical errors or ~10 min without progress, stop and report.

## 2. Already verified (do not repeat)

On Linux x86-64, Python 3.11.18 and the pinned versions: `check.py` passes (max error 6.6e-7); `verify.py` passes on a clean checkout (restores the four virtual inputs from the ZIP); `score.py` regenerates all 32 IoU, Dice and edge values exactly, with plan doses within 1.24e-6 of `plans.npz`; `build_site.py` reproduces `index.html` up to 1.3e-15 in the physics plans; `node test.cjs` gives 64 rows, maximum deviation 3.7e-15 (Node 22); `TwinLitho_AEM.ipynb` runs top to bottom in ~33 s with identical printed output. `baseline.csv` equals upstream `reference-results/benchmark.csv`. All checked numbers in `Report.pdf` match the CSVs.

## 3. WP1: physics optimizer at the U-Net's dose (notebook `followup/wp1_dose_control.ipynb`)

Question: is the U-Net better than physics optimization at equal dose, or does the headline gain come from dose? Context: the Selected U-Net uses 1.83× the Physics 35 mean dose on held-out layouts (0.606 vs 0.331) and 2.29× on bowties (0.548 vs 0.239). The only existing equal-dose control (`robust/`, earlier unfiltered network) moved the U-Net down to the physics budget; the reverse is missing.

1. Physics dose sweep. Copy `TwinLitho.inverse` into `followup/physics.py` with the hard-coded target exposure 1.4 exposed as a parameter. Grid: target exposure {1.4, 1.7, 2.0, 2.5, 3.0} × steps {35, 200} × penalty {0.008, 0}. Score on validation layouts under nominal conditions.
2. Budget-matched physics. Projected gradient on the original squared-error objective with projection onto {0 ≤ d ≤ 4, mean(d) = b} after each step (bisection projection as `project()` in `robustness.py`), where b is the per-layout mean dose of the Selected U-Net plan. Steps {35, 200}, target exposure chosen on validation. Optional second variant with the soft-Dice objective of `refine()`.
3. U-Net side: Selected U-Net plans from `plans.npz` for the benchmark; for fresh layouts 1100–1111 (12 per family, 48 in all) run `predict` and the fixed adjustment (cutoff 0.25, gain 1.04) as `sweep.py` does.
4. Evaluate on held-out layouts (12), bowties (8) and fresh 1100–1111 (48), nominal conditions. Per layout: mean dose, IoU, Dice, edge_nm, empty flag.
5. Outputs: `followup/wp1/scores.csv` (one row per layout × method), `followup/wp1/summary.csv`, figure `followup/wp1/iou_vs_dose.png`: mean IoU (0 to 1) against mean dose per split, physics variants as a curve, U-Net as a point plus its 64 cutoff/gain variants.
6. Decision criterion (fixed before running; thresholds are a proposal to be confirmed): at matched per-layout dose, on held-out and on fresh layouts separately.
   - Supported: U-Net mean IoU exceeds the best validation-selected physics variant by ≥ 0.05, and the U-Net wins in ≥ 75% of paired layouts. Report a Wilcoxon signed-rank test on the 48 fresh layouts.
   - Refuted: the physics variant comes within 0.02 of the U-Net or exceeds it.
   - Otherwise: not resolved. Report all three numbers in every case.

## 4. WP2: process shift outside the training ranges (notebook `followup/wp2_out_of_range.ipynb`)

Context: the public shift (core 1.35 nm, gain 0.87, dx 4, dy 0) lies inside the U-Net's training randomization (core 0.85–1.45 nm, gain 0.82–1.18, dx 0–4, dy −3 to 1), and the report states that the shift was examined during development. The Process-shift column therefore measures in-distribution robustness for the U-Net and nominal-only planning for the baselines.

1. Conditions, fixed now (proposal, to be confirmed before running; do not change after seeing results): single-parameter shifts core {1.6, 1.8} nm, gain {0.75, 1.25}, dx {−2, 6}, dy {−5, 3}, all others nominal; the public shift for reference; 16 joint draws with seed 2027 from core 1.45–1.9 nm, gain 0.70–0.82 or 1.18–1.30, dx {−2, −1, 5, 6}, dy {−5, −4, 2, 3}.
2. Methods: Selected U-Net (nominal planning input); Physics 35; best budget-matched physics from WP1; robust physics, i.e. expected-loss projected gradient averaged over K = 8 process draws from the U-Net's training distribution (seed fixed and printed), at the U-Net's per-layout dose. Robust physics gets the same process information as the U-Net received in training.
3. Layouts: fresh 1100–1111 (48) as the main set; held-out 100–103 (12) reported separately.
4. Outputs: `followup/wp2/scores.csv`, `followup/wp2/summary.csv`, figure `followup/wp2/iou_by_condition.png` (mean IoU 0 to 1 per condition and method, in-range and out-of-range conditions visibly separated).
5. Decision criterion (proposal): the claim "the U-Net is more robust to process shifts" is supported only if, on out-of-range conditions, U-Net mean IoU exceeds robust physics at matched dose by ≥ 0.05 on the 48 fresh layouts. Otherwise state that the advantage holds within the training ranges only.

## 5. WP3: documentation

1. `followup/FOLLOWUP.md`: question, method, numbers with their CSV source, outcome of each decision criterion, deviations from this plan, limitations (synthetic data only, single simulator, no physical validation). Status label at the top: post-submission analysis, unpublished.
2. README (only if the authors allow edits after submission): add a mean-dose row or column to the headline table (from `summary.csv`); state that the public shift lies inside the training ranges; give the bowtie dose ratio (2.29×) next to the 83%; link `followup/FOLLOWUP.md` under a separate heading. Use one method name everywhere ("Selected U-Net"; the site and notebook currently say "AEM U-Net").
3. Site (`site.tpl`, then `build_site.py`): same name change and a dose note under the benchmark table. Rebuild and run `node test.cjs`.

## 6. WP4: repository

1. Add `.gitignore` for `.venv*/`, `__pycache__/`, `test.cjs`, and the files `verify.py` and `sweep.py` write into `trade/`.
2. README links `evidence/GUIDE.md` and `evidence/METHODS.md`, which exist only inside the ZIP: either add `evidence/` (two small text files, byte-identical to the ZIP) or change the links to say "inside the submission ZIP".
3. `maps.py` writes `../preview.png` outside the repository: write to `robust/preview.png` or drop the line.
4. `plot.py` hard-codes index 57 as "Selected" and `score.py` hard-codes cutoff 0.25 and gain 1.04: derive both from `trade/validation_curve.csv` with the rule in `sweep.py` and assert that the result is (1.04, 0.25). Outputs must stay identical.
5. `requirements.txt` pins `torch==2.15.0+cpu`, which installs only from download.pytorch.org; on Linux without that index the PyPI build pulls ~5 GB of CUDA libraries. Add a short README note for Linux/macOS instead of changing the pin.
6. Optional CI: `.github/workflows/verify.yml` on ubuntu, Python 3.11, torch from the PyTorch CPU index, running `check.py`, `verify.py` in a copy, `build_site.py` and `node test.cjs` (Node 24). Use the current release of each GitHub Action.
7. Optional: give the site's JSON export a `schema`, `version`, `pitch_nm` and units, so an exported map can be read back.

## 7. Finish

Report in one short message: outcome of the WP1 and WP2 criteria with the numbers and their CSV paths, files changed per work package, checks run after each change and their output, anything not done and why.
