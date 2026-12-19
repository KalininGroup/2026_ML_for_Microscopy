# METRIX — Interactive SEM Metrology Workbench

Local, offline, interactive scientific workbench for **METRIX v1** (dFRYX LAB · Microscopy Hackathon 3, Challenge 3.19 "Know when to stop"). It wraps the **frozen scientific engine** (`src/reliable_sem`, policy `METRIX_adaptive`, method `otsu`, threshold `T = 0.70`) with an inspectable browser interface: browse the 12 standard ROIs, step through the real acquisition replay, read the real measurements, reliability indicators, decisions, cost proxy and trace, switch on a strictly separated retrospective **Evaluation mode**, inspect the frozen benchmark, and export the actual selected state with provenance.

No static mockup, no fabricated values, no LLM/API calls, no login/payment/database, no network access beyond `127.0.0.1`. Frozen engine code and frozen results are **read-only**; the workbench writes only inside `workbench/**` (plus its local `.cache/` ignored by git).

---


> **UI update (2026-12-18).** Changes in this pass:
> - Below 1440 px the sidebar collapses into a horizontal tab bar.
> - A **Sequential acquisition** strip (Initial observations → Measurement → Reliability → Decision → Additional acquisition → Updated result) is built from the real replay history. It shows per-view state chips: Acquired / Requested / Not acquired / N/A in frozen v1, plus Reference · Retrospective only when Evaluation mode is ON.
> - Image panels are larger, and the decorative styling is calmer.
> - Bug fixed: ROI Prev/Next/select were never re-enabled after the first load.
> - Screenshots at 1920×1080, 1366×768 and 1024×768: `docs/screenshots/final-2026-12-18/ui_*.png`.
> - **Final pass (10:25 ICT):**
>   - The SEM viewers are sized to fit the window at 1920×1080, 1366×768 and 1024×768.
>   - Zoom and pan are shared between both viewers: mouse-wheel zoom, drag-pan and a **Fit** button.
>   - A **Compare** button shows every acquired detector view side by side.
>   - Keyboard shortcuts: `1`/`2`/`3` switch views, `+`/`−` zoom, `F`/`0` fit, `C` compare.
>   - The final-decision gate label now names the correct stage (D_low at Stage 1, D_high at Stage 2). This changes the text only; decisions are unchanged.
>   - Screenshots: `docs/screenshots/final-2026-12-18/ui2_*.png`.

## 1. Launch — one command

From the repository clone `G:\michack3-wb`:

```powershell
C:\Python314\python.exe workbench\serve.py --port 8765
```

Open **http://127.0.0.1:8765/** in a browser (Edge/Chrome/Firefox). Stop the server with `Ctrl+C`.

- On first launch (no cache) the server fits the three specimen-held-out fold models with `fit_final_v1` (~1 min) and caches the fitted parameters in `workbench/.cache/fold_models_v1.pkl`; later launches load the cache and re-verify every ROI against frozen `results/v1_outer/rows.csv` (~5–10 s). Delete `workbench/.cache/` or pass `--refit` to force a fresh fit.
- Dependencies: see [`requirements.txt`](requirements.txt). Verified with Python 3.14.4 (FastAPI 0.136.1, uvicorn 0.47.0, numpy, scipy, Pillow, httpx, pytest 9.2.0). Only `pytest` (+ its small dependencies `iniconfig`, `pluggy`) had to be installed for the tests; `httpx` was already present. Nothing else was installed and no external JS/CSS/font/CDN is used (the UI is vanilla HTML/CSS/JS + SVG).
- Useful flags: `--host 127.0.0.1`, `--port 8765`, `--data-dir`, `--results-dir`, `--no-cache`, `--refit`, `--no-prewarm`.

Environment variables (all optional):

| Variable | Default | Meaning |
|---|---|---|
| `METRIX_DATA_DIR` | `G:\michack3-work\data\processed` | Read-only processed starter data (`index.json`, `images/*.npy`, `labels/*.npy`). Explicit 503 error state if missing. |
| `METRIX_RESULTS_DIR` | `<clone>\results` | Read-only frozen results; the Benchmark tab reads `<dir>\v1_outer\*`. |
| `METRIX_EVAL_DISABLED` | unset | `1` disables the evaluation layer entirely (`/api/evaluation/*` → 403, evaluation-only export → 403). Replay decisions are unchanged (tested). |

Deep links (also used by the screenshot script): `/?roi=AsCast_Detail_Nital&replay=full|ready|<N>&eval=1&tab=workbench|dataset|benchmark|about&section=bench-charts`.
`replay=N` runs N steps after the mandatory first BSE-low acquisition (`replay=1` on `AsCast_Detail_Nital` stops at the REQUEST state; `replay=full` runs to the final decision).

---

## 2. What the workbench shows (all values computed live by the frozen engine)

| Module | Where | What it does |
|---|---|---|
| Dataset / ROI browser | **Dataset & ROIs** tab + ROI selector | 3 specimens × 4 standard ROIs = 12; shows held-out fold, training specimens, recomputed training-fold SE offset (−26.01 / −23.00 / −17.76 pp), crop/original pixel dims, dwell, file ids, per-view cost proxy, mask/view policy status. |
| SEM observation viewer | Workbench → **Observation** | Shows **only acquired** views, enforced server-side (`403` for unacquired views / `se_high`). View chips, detector, dwell (µs and s), file_id, source `.npy`, pixel dims. Shared wheel/drag zoom + pan, buttons, double-click reset. No physical scale bar — pixel dimensions only. |
| Measurement / segmentation | **Measurement** + **Segmentation overlay** | Shows the actual accepted fused fraction or an explicit pending/withheld state. Purple Otsu mask overlay on its own acquired view with opacity slider; mask-source label, inspection vs reported segmentation, and the explicit statement that the fused fraction is not the area of the displayed BSE mask (both numbers shown). |
| Reliability panel | **Reliability indicators** | Stage-specific indicators with definitions: `D_low = 1 − IoU(BSE-low, SE-low)`, `D_high = 1 − IoU(BSE-high, SE-low)`, IoUs, D at gate/stop, engine `reliability_score = 1 − D`, engine `risk_at_stop_pp = 100 × D`. Explicitly labelled **cross-detector mask disagreement — not an error estimate, confidence probability, risk probability or uncertainty interval**. Unavailable indicators show **N/A** (95 % uncertainty interval, error probability, SE-high cross-check, D_high before BSE-high). |
| Acquisition replay | **Acquisition replay** | Server-side state machine per session: `ready → awaiting_se_low → (decided ACCEPT | awaiting_bse_high → decided ACCEPT/ABSTAIN)`. Step, Replay all, Reset. Frozen v1 always acquires BSE-low then SE-low before the first gate, computes the Stage-1 fused fraction and `D_low`; `D_low ≤ 0.70 → ACCEPT`; else REQUEST BSE-high; `D_high ≤ 0.70 → ACCEPT`, else ABSTAIN. **SE-high is not part of frozen v1** and is never requested, shown, costed or exported. |
| Decision & cost | **Decision engine** + Measurement/Replay | ACCEPT / REQUEST / ABSTAIN with engine reason codes, trigger rule, acquired views. Step and cumulative cost proxy `dwell_s × 10⁶ × pixel_count` over distinct requested views (1024×1024 = 1,048,576 px), disclosed as a proxy — not time or dose. Withheld candidates never appear as accepted measurements. |
| Decision history | **Decision trace** | Per-step table: observation, observed evidence (D, gate, fractions only when reported), decision after step, step/cumulative cost, plus a clearly separated **Evaluation only** column (off by default). Reset clears everything; repeated replay is byte-identical. |
| Evaluation mode | Toolbar toggle + amber banner + **Evaluation mode — retrospective comparison** panel | Explicit opt-in after the decision is final. Shows reference fraction/mask/overlay (starter approximate annotation), |error| pp, signed error, tolerance, wrong-stop flag, outcome class, IoU vs reference, Stage-1/Stage-2 counterfactual candidates, frozen counterfactual controls (`METRIX_pair`, `METRIX_high_pair`, `METRIX_se_calibrated`, `METRIX_fixed_low`, `METRIX_fixed_high`) and the post-hoc threshold sweep 0.50–0.95. Never fed back to the policy. |
| Benchmark | **Benchmark** tab | Real frozen `results/v1_outer` artefacts: 8 KPI cards including accepted-only macro MAE 8.20 pp, pooled accepted MAE 8.66 pp and all-region candidate MAE 11.32 pp (distinct definitions), coverage 0.9167 (11/12), both wrong-stop denominators, cost totals, 7 controls + equal-cost random mean ± sd, per-specimen table per policy, 3 functional SVG charts, threshold sensitivity table, random budget sweep, per-ROI frozen rows, cross-checks against `policies_summary.csv` / `summary.json` / `threshold_sensitivity_rows.csv`, frozen file links with SHA-256, outer-test exposure and unequal-coverage/not-matched-coverage disclosures. |
| Export | **Export — actual selected state** | `GET /api/export/{sid}?format=zip|json&include_evaluation=0|1`. Reflects the session state at download time: `manifest.json` (observation state, identifiers, units, provenance, engine verification, asset manifest), `trace.csv`, `roi_summary.csv`, acquired observation PNGs, Otsu mask PNGs, composed overlay PNGs. Evaluation files only when explicitly requested after a final decision (`evaluation/…`, `evaluation_*` columns). No candidate fraction is written for an ABSTAINED region in observation-mode exports. |
| **U1 supplement (supplementary, not primary)** | **U1 supplement** tab (teal dashed, SUPPLEMENTARY badge); `GET /api/u1/meta`, `/api/u1/rois`, `/api/u1/roi/{roi}?tau=5&include_evaluation=0|1` (`workbench/u1_supplement.py`) | Read-only display of the precomputed retrospective METRIX-U1 run (`claude_u1/results`, SHA-256 checked against `handoff_manifest.json`). Shows U1 action + reason code with a plain gloss, estimate, u_sens/u_det/u_meas, training-observed bias envelope B_train, half-width, shared-bias status "NON-IDENTIFIABLE from acquired views", requested views/access log/cost, whether BSE-high was acquired, a 0–100 % range graphic labelled **non-probabilistic — NOT a confidence interval, NOT a calibrated guarantee**, the τ = 5 summary (0/12 accepted; "0 wrong stops at 0 coverage is not superior performance") and the U1 comparison table. Reference/error/inclusion fields appear only when Evaluation mode is ON (amber, retrospective). Never changes the v1 replay or decision. Corrections: `claude_u1/METRIX-U1-CORRECTIONS-v1.0.1.md`. |
| Methods & disclosures | **Methods & disclosures** tab | Engine version, function map, units, what is N/A, observation/evaluation isolation, limitations, outer-test exposure, supplementary status, launch instructions. |

UI header always shows the **scientific engine version**: `Scientific engine: metrix-reliable-sem v0.1.0 · frozen METRIX v1` (policy `METRIX_adaptive`, `otsu`, `T = 0.70`). API `/api/meta` exposes `engine_version` and `engine.version`.

---

## 3. Engine integration (`workbench/engine_adapter.py`)

- Adds `<clone>/src` to `sys.path` and imports the frozen engine directly: `reliable_sem.core` (`Dataset`, `normalize`, `otsu`, `iou`), `reliable_sem.v1` (`NormalizedStore`, `fit_base`, `BaseThresholdModel`, `view_cost`), `reliable_sem.v1_final` (`FinalConfig`, `FinalEvidence`, `FinalV1Model`, `fit_final_v1`, `decide_final`, `evaluate_final_decision`, `fixed_low_decision`, `fixed_high_decision`, `pair_fusion_decision`).
- Fold logic replicates `scripts/run_outer.py` by calling `fit_final_v1` on the two training specimens of each specimen-held-out fold with a guarded label loader that raises on any held-out ROI. `scripts/run_outer.py`'s `high_pair_decision` and `se_calibrated_decision` are loaded read-only for evaluation counterfactuals.
- **Step-by-step isolation:** after Start (BSE-low) no pixels of SE-low/BSE-high are needed; after acquiring SE-low the Stage-1 evidence is built from **only** `bse_low` and `se_low` using the engine's `base.predict_mask`, `_se_fraction`, `iou`, `view_cost` and the evidence is passed to the engine's `decide_final`. Only when the policy requests BSE-high does the step acquire it and call `model.evidence(region, store)` + `decide_final` on the full evidence. A test compares the adapter's Stage-1 partial evidence field-by-field with the engine's full `evidence()` output.
- **Verification against frozen rows:** on every start, all 12 ROIs are recomputed and compared field-by-field with `results/v1_outer/rows.csv` (accepted, reason, requested, cost_proxy ±1e-6, prediction_fraction, risk/reliability, stop_stage and all evidence fractions/IoUs; tolerance 1e-9 for fractions). In this environment: **12/12 matched, 0 mismatches**.
- **Fold-model cache:** `workbench/.cache/fold_models_v1.pkl` (git-ignored) stores only the fitted parameters (per-view threshold/polarity, SE offset, training specimens, config) keyed by a fingerprint of `index.json`, `.npy` file stats and the three frozen engine source files. On load they are rebuilt into real `FinalV1Model` instances. `--refit`/`--no-cache` bypass the cache and re-fit with `fit_final_v1` (verified in tests).
- **Observation vs evaluation separation:** `engine_adapter.py` never reads a held-out ROI's label. Reference labels, reference masks, errors, IoU vs reference and counterfactuals are produced only by `workbench/evaluation.py` through a separate endpoint, and only after the session decision is final.
- **Cost proxy:** `dwell_s * 1e6 * pixel_count` over distinct requested views (engine `view_cost`). Values: BSE-low/SE-low 0.3 µs → 314,572.8; 0.5 µs → 524,288.0; BSE-high 10 µs → 10,485,760.0 proxy units per 1024² ROI. `AsCast_Detail_Nital` = 314,572.8 + 314,572.8 + 10,485,760.0 = **11,114,905.6**; accepted-at-Stage-1 ROI = 629,145.6 or 1,048,576.0. These match frozen `rows.csv` exactly.

### Files

```
workbench/
  serve.py                 FastAPI app + uvicorn launcher (observation-state, evaluation-only, benchmark, export routes)
  engine_adapter.py        Thin adapter: fold models, replay state machine, public payloads, PNG assets
  evaluation.py            Evaluation-only retrospective layer (reference labels, errors, counterfactuals) — never imported by replay
  benchmark.py             Read-only frozen v1_outer reader + derived all-region/pooled metrics + cross-checks
  export.py                ZIP/JSON export of the actual selected state
  selfcheck.py             CLI self-check: live engine vs rows.csv + benchmark cross-checks (no server needed)
  static/                  index.html, styles.css, app.js (vanilla, offline, SVG charts)
  tests/                   conftest.py, test_workbench.py (32 tests), test_u1_supplement.py (6 tests)
  scripts/capture_screenshots.py   Headless Chrome/Edge screenshot capture of the running app
  scripts/crop_benchmark_sections.py  Pixel-exact section crops of 11_benchmark_full.png
  docs/                    FEATURE-CHECKLIST.md, TEST-REPORT.md, DEMO-SCRIPT.md, test-output.txt, selfcheck-output.txt, screenshots/README.md
  REQUIREMENTS-TRACE.md    Scope requirement → implementation → test → status
  requirements.txt, README.md
```

---

## 4. Scientific definitions, units and honesty constraints

- **Fraction / percent:** eutectic-carbide area fraction in the ROI (0–1); percent = 100 × fraction. **Error:** percentage points (pp) = 100 × |prediction − reference|; tolerance 5 pp; wrong stop = accepted and error > 5 pp.
- **Accepted measurement** = the fused fraction: Stage 1 `0.5 × (BSE-low raw Otsu fraction + clip(SE-low raw + fold offset, 0, 1))`, Stage 2 `0.5 × (BSE-high raw + calibrated SE-low)`. **Displayed segmentation** = the BSE mask of the stopping stage (BSE-low for Stage 1, BSE-high for Stage 2). The fused fraction is **not** the area of that mask (e.g. `AsCast_Detail_Vilella`: fused 45.53 %, displayed BSE-low mask area 49.10 %).
- **D = 1 − IoU(mask_BSE, mask_SE)** is cross-detector **mask disagreement** (0–1). For frozen v1 it is not an error estimate, confidence probability, risk probability or uncertainty interval. Engine field names `risk_at_stop_pp` (= 100 × D) and `reliability_score` (= 1 − D) are displayed only with those explicit definitions. The 5 pp tolerance is never presented as an MAE target.
- **N/A (not defined by frozen v1):** 95 % uncertainty interval / confidence bound, error probability P(error > 5 pp), SE-high cross-check, physical scale, per-ROI uncertainty bands.
- **No mockup values:** the concept image's example numbers (20.83 %, risk 0.18, 95 % uncertainty ±2.11 pp, 5 µm scale bars, 0.929 IoU) are not used anywhere in data, UI or docs; a test greps the UI for mockup values.
- **Withheld candidates:** ABSTAINED regions expose no accepted measurement; fractions are withheld in observation state (API payload, UI, trace and observation-mode exports). Only Evaluation mode shows the withheld candidate and its counterfactual error (e.g. `AsCast_Detail_Nital`: 21.50 % vs reference 62.05 %, |error| 40.55 pp — never an accepted measurement).
- **Outer-test exposure:** `scripts/diagnose_views.py` previously printed evaluator-only outer-test predictions/labels for all 12 ROIs. The outer test is not pristine; all benchmark numbers are retrospective. The Benchmark tab and About tab state this prominently.
- **Unequal coverage:** METRIX_adaptive accepts 11/12 (0.9167); deterministic controls and equal-cost random accept 12/12 (1.00). Accepted-only macro MAE is not comparable at face value across coverages; pooled accepted MAE and all-region candidate MAE (using the withheld Stage-2 candidate for the abstained ROI) are shown separately. Equal-cost random matches total cost proxy only — **not coverage**.
- **Cost proxy:** not measured acquisition time, not electron dose.
- **Masks/annotations:** starter reference annotations are approximate; IoU is measured against them. Only 3 specimens / 12 ROIs; no confidence intervals or significance claims.

---

## 5. Tests & self-check

```powershell
cd G:\michack3-wb
# engine + benchmark self-check (no server needed)
C:\Python314\python.exe workbench\selfcheck.py
# acceptance tests (FastAPI TestClient; real engine, real data, frozen results)
C:\Python314\python.exe -m pytest workbench\tests -q
```

Coverage of `workbench/tests/test_workbench.py` (32 tests; actual run output in `docs/TEST-REPORT.md` and `docs/test-output.txt`): meta/dataset/folds/offsets/engine version; acquired-only observation viewer and SE-high unavailability; all 12 ROIs matching frozen `rows.csv`; withheld-candidate non-leakage; escalation → REQUEST → abstention trace; wrong acceptance visible only in evaluation mode; evaluation requires a final decision; future-view pixel and reference-label access isolation (guarded/poisoned dataset wrappers); hiding evaluation data leaves all 12 decisions identical; reset/replay/sequential determinism and session isolation; evaluation consistency with frozen controls and threshold sweep; benchmark numbers vs CSV cross-checks and isolation of the retrospective `/api/benchmark` payload from undecided replay sessions; export reflecting partial/decided/abstained/evaluation states; explicit missing-data error; static UI + mockup-value guard; **Claude B W1/W2 static-UI literal guard** (no hard-coded result numbers in `static/app.js` / `index.html`; charts bound to `/api/benchmark`, with the error–coverage chart showing adaptive accepted-only 8.20 pp and all-region 11.32 pp at coverage 0.9167 vs equal-cost random 11.27 pp at coverage 1.00 and an explicit unequal-coverage label); slow full re-fit with `fit_final_v1` (no cache) + Stage-1 partial-evidence equivalence.

Independent review closure (Claude B Round 1 adjudication, `G:\michack-overview\CLAUDE-B-ROUND1-ADJUDICATION.md`): **W1** hard-coded benchmark literals removed and bound to `/api/benchmark` via `benchFacts()`/`thresholdText()` with a guard test; **W2** all-region MAE added to the error–coverage chart with unequal-coverage labels; **W3** `/api/benchmark` is explicitly flagged retrospective/evaluation-only (`retrospective`, `evaluation_only`, `contains_reference_annotations`, `replay_isolation_note`), its per-ROI reference/error rows are labelled "evaluation only" in the UI, and they never enter observation/replay state (tested); **W4** tests/selfcheck run (32 passed; selfcheck PASS), commit and branch push recorded in `G:\michack-overview\STATUS-S03.md`.

---

## 6. Screenshots (`workbench/docs/screenshots/`)

Captured from the real running app at `http://127.0.0.1:8765` with headless Chrome (`workbench/scripts/capture_screenshots.py`); URLs and viewport sizes are listed in `docs/DEMO-SCRIPT.md` and `docs/screenshots/README.md`.

---

## 7. Limitations, blockers, omitted & supplementary status

- **Supplementary analyses (S01):** not exposed. S01 supplementary files under `G:\michack3-work\results\supplementary` are in-progress and have not been confirmed as validated by MTC/S01; per instruction the workbench does not hardcode unstable files. Frozen v1_outer is shown alone. The Benchmark and About tabs state this explicitly. When a validated supplementary set is confirmed, a versioned, clearly labelled supplementary panel can be added without touching frozen v1.
- **SE-high / adaptive detector selection:** not implemented (not part of frozen v1), shown as N/A everywhere.
- **Not a live instrument controller:** recorded processed observations only; no uploads or arbitrary new-sample inference; no new estimators or policies; no threshold retuning in the workbench.
- **Physical scale:** not available in the processed pipeline; no scale bar or physical-area units.
- **Headless screenshots:** Chrome launches take ~20–40 s each in this environment; the capture script uses unique browser profiles and retries.
- **Workbench is not the official notebook/submission:** the official notebook and frozen scientific deliverables remain independently runnable in the repository.
- No Claude or paid API was used; no final submission was pressed.

## 8. Attribution & licence

Scientific engine, frozen v1 results and starter data pipeline: METRIX — Reliability-Aware Microstructure Analysis (dFRYX LAB), Microscopy Hackathon 3 Challenge 3.19, repository `https://github.com/dFRYXlab/METRIX` (MIT licence, see `LICENSE`). Workbench developed in branch `workbench/metriex` inside `workbench/**` only; frozen science files untouched.
