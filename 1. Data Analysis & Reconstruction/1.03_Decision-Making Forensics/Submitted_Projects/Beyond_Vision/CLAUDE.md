# Decision-Making Forensics — project guide

Entry for challenge 1.3 of the ML for Microscopy Hackathon 3 (15–17 Dec 2026), team "Beyond Vision", one participant.
Goal: infer, from recorded choices, what each agent values when it picks 1 of 20 AFM image patches — an interpretable reward function first, prediction accuracy second.

## Read first

- `docs/RESEARCH_PLAN.md` (v0.2) — model, features, hypotheses with current status, evaluation protocol, schedule.
- `docs/DECISION_LOG.md` — D-012 … D-020, D-026 … D-028 and D-033 … D-041 are the approved protocol; D-042 records an overrun of the agreed work boundary; **D-043 closes the modelling phase and sets the delivery and release rules** (D-044: how they are implemented); D-045 and D-046 cover the presentation package and the final presentation revision (no presentation change may open the held-out labels); D-024 is **not** an approved rule (D-027); D-029, D-031, D-032 are superseded.
- `docs/GPT2_TRANSFER_PROTOCOL.md` (approved v1.0; its hash is in the freeze record — do not edit), `docs/FINAL_EVAL_PROTOCOL.md` (approved v1.0; its hash is in the final freeze record — do not edit), `docs/RECOVERY_BENCHMARK.md`.
- `docs/EXPERIMENT_LOG.md` — every quoted number, including nulls and uncertain results. **E-030 is the LOCKED result**; `reports/final_results.md` is its table form.
- Deliverables: `README.md`, `docs/ABSTRACT.md` (+ `docs/abstract/`), `docs/VIDEO_SCRIPT.md` (+ `reports/video/`), `notebooks/final_report_aggregate.ipynb` (distributed version), `notebooks/final_report.ipynb` (full, local), `docs/SUBMISSION_CHECKLIST.md`.
- `docs/REVIEW_LOG.md` — review rounds; reports filed under `docs/reviews/`.
- `docs/DATA_AUDIT.md` — verified facts about the data.
- Official sources of truth: `1.3_README.md`, `Introduction.md`, `llm_decision_making.ipynb`. Never edit these.

## Deadlines and deliverables

All times Swedish local time, CET (UTC+1): official deadline 2026-12-18 05:59 CET; internal deadline 2026-12-17 22:00 CET. Deliverables: ≈ 2-minute video, 1–2 page English abstract (Google Docs preferred), repository or shared-drive link. Day 3 afternoon is reserved for these; no modelling after the LOCKED batch.

## Facts that are easy to get wrong

- 1,000 decisions = **200 distinct choice problems**. `gpt0`, `gpt1`, `sim0`–`sim6` share identical candidate sets (set A); `gpt2` has its own (set B).
- Sample size is 100 decisions per trace. The 2,000 patches per trace are alternatives, not observations.
- Patch = `minmax(Amplitude2.T)[y-10:y+10, x-10:x+10]`, `position = (x, y)` = centre.
- Every held-out candidate overlaps training candidates in the image: results are "same image, unseen candidate sets", never "new image content".
- Notebook `TRACE_ID` indexes the file list: 0–2 = GPT, 3–9 = simulated 0–6. `simulated_decision_trace_7.pkl` does not exist; do not create it.
- `score` is 1.0 everywhere and is never an input. `selected_patch` is the label.
- Filters on stacked patches must use kernels with a leading length-1 axis; `scipy.ndimage.sobel` on a 3-D stack mixes neighbouring patches.

## Non-negotiable rules

0. **Current state (D-041, D-043).** **The modelling phase is closed (D-043): nothing is refitted, re-selected, redefined or rescored, and no new experiment is run to improve the result; only the delivery layer changes, and never a file listed in a freeze record.** **Release (D-043):** the research repository is never pushed — its history contains `reports/locked_eval_per_step.json` — and its history is never rewritten or deleted; anything that leaves the machine is a copy built by `scripts/make_submission_export.py` (`restricted` or `public` profile), and pushing, publishing or submitting it needs the lead's explicit go-ahead. Background: The `gpt0`/`gpt1` freeze and the one-off `gpt2` DEV transfer are done (`reports/frozen/gpt01_content_models.json`, `reports/gpt2_transfer_dev.json`); neither is ever rewritten or rerun. The lead has authorised the final freeze and **exactly one** LOCKED evaluation (D-041), in the order of `docs/FINAL_EVAL_PROTOCOL.md` §8. Once `reports/locked_eval_attempt.json` exists the evaluation has been started and is never run again; never delete the marker, the result or the per-step file. After the evaluation nothing is refitted, re-selected or redefined (D-041); later analysis is labelled exploratory. `reports/locked_eval_per_step.json` contains LOCKED labels: keep it out of review packages; publishing it is the lead's decision.
1. **Labels only through `dmf.dataset.load_choices`** (the modelling pipeline; `scripts/audit_data.py` is a legacy script with its own restricted loader and is not rerun). It refuses LOCKED steps (70–99) and `gpt2` unless the corresponding freeze record is *valid* (`dmf.protocol.verify`: schema, status, authorising decision, seal, model consistency, data hash) — a file's existence unlocks nothing. Never hand-write or edit a record to get past the guard. Protected reads are logged in `reports/label_access_log.jsonl`; commit the log with the result it belongs to. Tests of protected access use mock data only (`tests/conftest.py`).
2. **One LOCKED batch.** Models, comparators, metrics and report tables are fixed in the freeze file first; nothing is tuned afterwards; later analysis is labelled exploratory.
3. **Leakage.** Inputs may use candidate patches, candidate index, recovered coordinates, and earlier steps of the same trace (teacher-forced, chronological folds only). Never the current selection, `selected_patch`, current `position`, `score`, or another trace's choice on the same step.
4. **Resample over steps.** Folds and bootstraps are over steps, with every trace's answer to a step kept together. Scaling, tuning and selection happen inside training folds. Quoted DEV numbers come from nested CV and are called model-selection evidence.
5. **Comparisons** use paired out-of-fold log scores with a bootstrap over steps. No likelihood-ratio tests after penalisation. Coefficient intervals come from a bootstrap of the whole pipeline and are described as stability.
6. **Headline reward = patch-content features only.** Context, list-position, history and off-stimulus-channel terms are separate, audited comparators.
7. **Raw data is read-only**; load pickles only through `dmf.io`.
8. **Log everything.** Each quoted number has an `EXPERIMENT_LOG.md` entry, failures and uncertain results included. A changed decision gets a new `DECISION_LOG.md` entry; old decision text is never edited.
9. **Wording.** "Behaves as if", "is predicted by", "predictive heterogeneity", "model-implied expected top-1". `ridge_dark` = positive-curvature / dark-valley proxy, `stripe_peak` = spectral concentration; neither is a detector of domain walls, dark lines or periodic stripes (D-038). From ranks: "ranks chosen candidates higher", not "predicts". No claims about internal reasoning, latent objectives, prompts, a shared internal goal, or a noise ceiling. A null transfer is "no detectable alignment", never "a different hidden objective".
10. **Two kinds of representation result (D-026).** Controlled comparisons hold the representation fixed and compare pooling modes; optimised prediction lets inner CV choose the representation per trace. Report them separately and never read a representation effect as a difference between traces.
11. **Recovery benchmark (D-028).** A simulated recovery rate is a property of the method. It is never evidence about a real trace, GPT's randomness, or an accuracy ceiling. `gpt1`: direction and families only.
12. **Explanation vs prediction (D-033).** Explanation models: `gpt0` raw, `gpt1` display (families and direction only). Prediction models: inner-CV selection. Frozen and evaluated separately; never swapped after results are seen. The scaled pooling model is a limited comparator (start- and anchor-dependent, E-023).

## Priorities

GPT traces first. sim0–2 are calibration; sim3–6 go through the same pipeline with no dedicated feature work. Deferred unless the core is complete: embeddings, mixture models, symbolic search, dashboard, spatially separated test. No model or feature is added for the sake of complexity.

## Working conventions

- Environment: `python -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .` (numpy ≥ 2 is required to read the pickles).
- Run from the project root: `.venv/bin/python -m pytest -q`; experiment scripts `scripts/run_*.py` (scan, pooling, per_trace, history_drift, recovery, representation, leading_feature, drift_diagnostics, optimizer_checks, feature_probe, gpt2_own); `scripts/make_figures.py` → `reports/figures/` (DEV); `scripts/make_final_report.py [--aggregate]` → `reports/final_results.md` and `reports/figures/final_*.png`, `scripts/build_notebook.py [--aggregate]` → `notebooks/final_report[_aggregate].ipynb` (from the committed LOCKED result; they read no label; `--aggregate` needs neither `data/` nor the per-step file); `scripts/make_video_assets.py` → `reports/video/` (nine slides and three `*_public.png` alternates; summary files only — it never opens the per-step file, and slide 6 is composed from `reports/video/assets/06_map_panels.png`, D-046); `scripts/build_abstract.py` → `docs/abstract/`; `scripts/make_submission_export.py --profile restricted|public [--git]` → `release/` (git-ignored; built from a clean commit; every tracked image and notebook must be classified in the script); `scripts/make_review_package.py --round N [--tag T]` builds a review ZIP from a clean commit; `scripts/make_presentation_package.py` builds `BeyondVision_Final_Presentation.zip` (delivery material only, for the presentation review, D-045; it contains slides and figures with AFM imagery and held-out choices and is not a publication copy).
- Code: `src/dmf/` — `io`, `dataset` (protocol guards), `features` (frozen library, D-020), `choice` (conditional logit, four pooling modes), `evaluate` (metrics, nested CV with representation selection, bootstrap, rule scan, rolling origin), `transfer` (stored models applied without refitting), `protocol` (freeze records: seal, verification, write-once, access log), `experiment` (config and result files).
- Git: local repository on `main`. Commit protocol freezes as soon as they are written. Never push to a remote without the lead's approval. `data/` is not tracked.
- Experiment settings live in `configs/`; results go to `reports/` as JSON with the config embedded; seeds are fixed.
- Any change to a feature needs a test, and invalidates earlier results that used it.
- Documents in English; replies to the project lead in Chinese.

## Roles

- **Project lead (human):** objectives, final decisions, the submission. Report to the lead at once on: a scientific problem that affects conclusions, a data anomaly, or any need to change an approved protocol. Ordinary implementation choices are made and logged without asking.
- **Claude Code:** investigation, modelling, implementation, experiments, documentation. After each research milestone: a short Chinese report (done, results, problems, next steps, files for review).
- **ChatGPT:** independent reviewer. Its points are answered with evidence in `docs/REVIEW_LOG.md`, neither accepted nor dismissed by default. The subject of study is a GPT model, so reviewer agreement is never treated as evidence.
