# METRIX Workbench — Demo Script (reproducible, ~8 minutes)

All commands from the clone `G:\michack3-wb`. No network access, no API keys, no login. Frozen v1 is read-only.

## 0. Launch

```powershell
cd G:\michack3-wb
C:\Python314\python.exe workbench\serve.py --port 8765
```

Wait for `[METRIX Workbench] engine ready ... frozen rows matched 12/12, mismatches=0` and open **http://127.0.0.1:8765/**. Header shows `Scientific engine: metrix-reliable-sem v0.1.0 · frozen METRIX v1`, `Frozen v1 · policy METRIX_adaptive · T = 0.70`, `Engine ready · offline`.

## 1. Accurate acceptance at the cheap pair — `AsCast_Detail_Vilella` (default view)

1. ROI selector → `Detail_Vilella — AsCast_Detail_Vilella`. Replay runs automatically: BSE-low → SE-low → Stage-1 gate. (Or press **↺ Reset**, then **▶ Start replay (acquire BSE-low)**, then **▶ Step: acquire SE-low + Stage-1 gate** to step manually.)
2. Observation viewer shows only acquired views (`BSE-low ✓`, `SE-low ✓`; `BSE-high` and `SE-high` remain disabled, SE-high marked N/A). Caption: detector BSE, dwell 0.5 µs (5e-7 s), file_id 240, 1024×1024 px, no physical scale bar.
3. Measurement: **ACCEPT**, accepted measurement **45.53 %** = Stage-1 fused fraction = mean(BSE-low raw 49.10 %, SE-low raw 67.98 % + fold offset −26.01 pp = 41.96 %). Displayed segmentation = BSE-low Otsu mask, mask area 49.10 % — explicitly not the fused fraction.
4. Reliability: `D_low = 1 − IoU(BSE-low mask, SE-low mask) = 0.5136 ≤ T = 0.70 → gate passed`. `D_high` = N/A (BSE-high not acquired). N/A rows visible for 95 % uncertainty interval, error probability, SE-high cross-check.
5. Decision trace: 2 steps; step cost 524,288.0 each; cumulative cost proxy **1,048,576.0** (dwell-based proxy, not time or dose). Evaluation-only column reads "hidden — enable Evaluation mode".
6. Try zoom (wheel / buttons / drag on the image), mask chips (`SE-low mask` is labelled as cross-detector inspection mask, not the reported segmentation) and overlay opacity slider.

## 2. Escalation → REQUEST → abstention — `AsCast_Detail_Nital`

1. ROI selector → `Detail_Nital — AsCast_Detail_Nital`. Press **↺ Reset** to clear state (viewer empty, cost 0, trace empty).
2. **▶ Start replay**: only BSE-low acquired (cost 314,572.8); Measurement pending, no estimate.
3. **▶ Step** (acquire SE-low): Stage-1 gate fails, `D_low = 0.9249 > T = 0.70` → **REQUEST** (`request_bse_high_low_se_mask_disagree`), next action acquire BSE-high. Measurement: **withheld pending escalation**; trace step 2 shows `Candidate fractions withheld`. Cumulative cost 629,145.6.
4. **▶ Step** (acquire BSE-high): `D_high = 0.9241 > T = 0.70` → **ABSTAIN** (`abstain_high_se_mask_disagree`). Measurement: **withheld — no accepted measurement**; no candidate fraction anywhere in observation mode. Cost 314,572.8 + 314,572.8 + 10,485,760.0 = **11,114,905.6**.
5. Pipeline: SE-high row is dashed N/A ("NOT part of frozen METRIX v1 — unavailable (not implemented)"). `▶ Step` is disabled ("Decision final"); pressing Reset → replay again gives byte-identical trace/cost/decision.

## 3. Evaluation mode for the abstained ROI (retrospective, evaluation-only)

1. With `AsCast_Detail_Nital` decided, switch **Evaluation mode (retrospective only)** ON. Amber banner appears; Evaluation-only trace column turns on; the amber Evaluation panel appears above the trace.
2. Read: outcome "ABSTAINED — avoided a wrong acceptance"; **Withheld candidate — COUNTERFACTUAL (NOT accepted) 21.50 %** vs reference 62.05 %, |error| 40.55 pp (over-estimate? signed −40.55 → under-estimate); it is **not** an accepted measurement. Stage-1 candidate 21.66 % (40.39 pp; would have been a wrong stop if accepted). Counterfactual controls table (METRIX_pair, METRIX_high_pair, METRIX_se_calibrated, METRIX_fixed_low, METRIX_fixed_high) and threshold sweep T=0.50…0.95. Reference mask & reference overlay (mint-green) on BSE-low shown at right; session consistency check ✓.
3. Toggle Evaluation mode OFF → panel disappears and no reference/error is shown.

## 4. Wrong acceptance visible only in Evaluation mode — `Q980_9h_AC_Detail_Vilella`

1. ROI → `Q980_9h_AC_Detail_Vilella`. Observation mode: **ACCEPT 40.18 %** at Stage 1, `D_low = 0.5387 ≤ 0.70`; no reference or error visible.
2. Turn **Evaluation mode** ON: outcome **WRONG ACCEPTANCE — error exceeds tolerance**; reference 19.32 %, accepted 40.18 %, |error| **20.86 pp > 5 pp**, signed +20.86 (over-estimate), IoU vs reference 0.417, wrong stop = YES. Counterfactual table shows controls; threshold sweep shows T=0.55–0.95 all wrong-accept.
3. Turn Evaluation mode OFF again; trace's evaluation column returns to "hidden".

## 5. Benchmark tab

Click **Benchmark**. Verify:
- Top amber/red disclosures: outer-test exposure ("not pristine") and unequal coverage (adaptive 11/12 = 0.9167 vs controls 12/12 = 1.00; equal-cost random matched on cost only — NOT coverage).
- KPI cards: accepted-only macro MAE **8.20 pp** (11 accepted), all-region candidate MAE **11.32 pp**, pooled accepted MAE **8.66 pp**, coverage **0.9167**, wrong-stop/all **0.583**, wrong-stop/accepted **0.611**, accepted IoU **0.521**, total cost proxy **20,552,090** (15.7 % of always-high).
- Policy table (7 controls + equal-cost random 11.27 ± 0.06 at coverage 1.00), 3 SVG charts (chart 2 shows accepted-only 8.20 and all-region 11.32 at coverage 0.9167 vs random 11.27 at coverage 1.00 with an UNEQUAL COVERAGE label), per-specimen table with policy switch chips, threshold sensitivity & random budget tables, per-ROI frozen rows (amber "evaluation only" badge), cross-checks (all consistent, 0 mismatches), frozen file links with SHA-256, supplementary status note (not exposed pending MTC/S01 confirmation), cautions.

## 6. Dataset, Methods & disclosures

- **Dataset & ROIs**: 12 ROIs in 3 specimen cards with held-out fold, training specimens, SE offset, crop/orig dims, dwell, file ids, per-view cost proxy, SE-high N/A. "Open in workbench" jumps back.
- **Methods & disclosures**: engine version and function map, frozen policy, units, explicit N/A list, observation/evaluation isolation, limitations, supplementary status, launch command.

## 7. Export the actual selected state

1. Return to Workbench with a decided ROI (e.g. `AsCast_Detail_Vilella`). Export panel shows current state summary and asset counts.
2. **⬇ Download ZIP**: `METRIX_AsCast_Detail_Vilella_decided.zip` containing `manifest.json`, `trace.csv`, `roi_summary.csv`, 2 observation PNGs, 2 Otsu mask PNGs, 2 overlay PNGs; no evaluation files unless "include evaluation-only section" is ticked (allowed only after final decision). **⬇ JSON** gives the same manifest + CSV text (inline).
3. Open `AsCast_Detail_Nital` (ABSTAIN) and export: observation-mode ZIP has no candidate fraction; tick "include evaluation-only section" to add `evaluation/` files (reference mask/overlay, `evaluation_only.json/.csv`) while observation files remain identical.

## 8. Isolation check from the command line (optional, ~1 min)

```powershell
# 1) self-check: live engine vs frozen rows.csv + benchmark cross-checks
C:\Python314\python.exe workbench\selfcheck.py
# 2) acceptance tests (includes guarded future-view/label access, hidden-evaluation equivalence, W1/W2/W3 guards)
C:\Python314\python.exe -m pytest workbench\tests -q
```

Manual browser variant: stop the server, relaunch with `$env:METRIX_EVAL_DISABLED='1'; C:\Python314\python.exe workbench\serve.py --port 8765` — Evaluation toggle is disabled, `/api/evaluation/*` returns 403, and all 12 replay decisions/measurements/traces/costs are unchanged.

## 9. Screenshot map

| Screenshot (`workbench/docs/screenshots/`) | URL query |
|---|---|
| `01_overview_accepted_AsCast_Detail_Vilella.png` | `/?roi=AsCast_Detail_Vilella&replay=full&tab=workbench` |
| `02_ready_before_replay_AsCast_Detail_Vilella.png` | `/?roi=AsCast_Detail_Vilella&replay=ready&tab=workbench` |
| `03_request_bse_high_AsCast_Detail_Nital.png` | `/?roi=AsCast_Detail_Nital&replay=1&tab=workbench` |
| `04_abstention_AsCast_Detail_Nital.png` | `/?roi=AsCast_Detail_Nital&replay=full&tab=workbench` |
| `05_evaluation_mode_wrong_accept_Q980_9h_AC_Detail_Vilella.png` | `/?roi=Q980_9h_AC_Detail_Vilella&replay=full&eval=1&tab=workbench` |
| `06_evaluation_mode_abstention_AsCast_Detail_Nital.png` | `/?roi=AsCast_Detail_Nital&replay=full&eval=1&tab=workbench` |
| `07_benchmark_policies.png` | `/?roi=AsCast_Detail_Vilella&replay=full&tab=benchmark` |
| `08_benchmark_charts.png` … `11_benchmark_full.png` … `14_benchmark_crosschecks_files.png` | `/?roi=AsCast_Detail_Vilella&replay=full&tab=benchmark` (08/09/10/14 are crops of 11) |
| `12_dataset_rois.png` | `/?tab=dataset&roi=AsCast_Detail_Vilella` |
| `13_methods_disclosures.png` | `/?tab=about&roi=AsCast_Detail_Vilella` |
