# METRIX — Verification Report (17 December 2026)

- Project: **METRIX — Reliability-Aware Microstructure Analysis** (dFRYX LAB, Challenge 3.19 Know When to Stop).
- Scope: closure verification of frozen METRIX v1 + supplementary/post-hoc analyses (a)–(h) + user/Claude-B wording revisions (M1–M10) + Figure Source Package.
- Session: S01b continuation (fresh low-context session after S01 provider interruption). Model: free TokenRouter model only; **no Claude or paid API call was made by this session** ($0); no Final Submission pressed.
- **Data scope:** Standard Starter data only — 3 specimens × 4 ROIs = 12 ROIs, 48 starter images, 1024×1024 crops. **Extended Dataset: HOLD / CONDITIONAL GO — not downloaded, extracted, processed, trained on or tuned on; not used in any result** (criteria text only in `docs/AMENDMENTS.md` §4).
- **All outer and supplementary numbers are retrospective/post-hoc.** The outer test was exposed by an earlier evaluator-only diagnostic (`scripts/diagnose_views.py`) before the design was frozen; the frozen outer evaluation was then run once. Effective n ≈ 3 specimens. No specimen-generalizable significance claim is made.

## 1. Environment

- Python **3.14.4** (`C:\Python314\python.exe`), Windows (`win32`), numpy **2.4.6**, scipy **1.17.1**, pytest **9.2.0** (`pytest` provided locally via untracked `.tools`; no heavy installs).
- Repository: `G:\michack3-work`; origin `https://github.com/dFRYXlab/METRIX.git` (push target only; starter repo never pushed).
- Commands run from repo root with `$env:PYTHONPATH='src;.tools'` and `$env:PYTHONIOENCODING='utf-8'` (or `-X utf8`).

## 2. Frozen v1 immutability

- `results/v1_outer/**` and `results/v1_inner/**` are immutable. The 16 frozen files (12 outer + 4 inner) were hashed before and after every supplementary/packaging step; SHA256 recorded in `results/supplementary/frozen-sha256-{before,after}.txt`.
- Independent check in this session: **16/16 current frozen file SHA256 match `frozen-sha256-after.txt`**, before/after digest lists agree, and `git status` shows **no modifications** under `results/v1_outer` or `results/v1_inner`.
- Supplementary re-derivation: 72/72 frozen policy rows reproduced exactly (max abs diff 0.0); fold SE offsets and base parameters match frozen `summary.json`.

## 3. Commands and results (local final run)

| Step | Command | Exit | Time | Result |
|---|---|---:|---:|---|
| Supplementary pipeline | `python -X utf8 scripts\supp_run_all.py` | 0 | 67.9 s | 72/72 frozen rows verified; replay 37 rows 0 violations/0 label accesses; provenance checks pass; frozen unchanged 16 files; **40 files in `results/supplementary/` = 39 manifest-listed outputs + `supp_outputs_manifest.csv`** (includes new `h_cluster_aware_reliability.json` and `d_immediate_abstain_tgrid.csv`) |
| Notebook 03 | `python -X utf8 scripts\run_notebook_03.py` | 0 | 95.4 s | Executed `notebooks/03_METRIX_supplementary.ipynb`: **11 code cells, 11 output blocks, errors=0**; real captured stdout/stderr embedded (local documented harness; nbformat/nbclient not installed); outputs include specimen-cluster-aware reliability and immediate-abstain T-grid table |
| Full pytest suite | `python -X utf8 -m pytest tests -q` | 0 | 15.29 s pytest (24.06 s wall) | **50 passed, 1 warning** (`50 passed, 1 warning in 15.29s`); warning is third-party `anyio` pytest deprecation only. Breakdown: **33 baseline** (11 `tests/test_v1.py` + 22 starter tests) + **17 supplementary tests** in `tests/test_supp.py` |
| Figure Source Package | `python -X utf8 scripts\supp_build_figure_package.py` | 0 | 106.6 s | **303 package files, 303 manifest rows, 0 unlisted, 0 missing, 303 ZIP entries, testzip None**; ZIP `deliverables/METRIX-Figure-Source-Package.zip` = **71,049,774 bytes (71.05 MB), SHA256 `43de50d67b89bc292d2c7226047c6bb3f178094c9f47ff19231375e596c32d1c`** |
| Rendered docs rebuild | `python -X utf8 scripts\build_project_summary.py`; `python -X utf8 scripts\build_presentation.py`; PowerPoint COM export PPTX→PDF | 0 | — | `docs/PROJECT-SUMMARY.pdf` (96,725 bytes), `docs/METRIX-Presentation.pptx` (11 slides) and `docs/METRIX-Presentation.pdf` (597,395 bytes) rebuilt after M1–M10 wording corrections |

### Test-count reconciliation and added tests

- Earlier docs listed 33 baseline tests (11 METRIX + 22 starter) and later a stale "13 new supplementary tests" (46 total). Final reconciled count: **50 = 33 baseline + 17 supplementary**.
- `tests/test_supp.py` now has 17 tests; the 4 added in closure are:
  1. `test_exact_stratified_permutation_auroc_hand_computed` — hand-computed 36-assignment stratified permutation;
  2. `test_cluster_aware_reliability_is_descriptive_and_labels_nominal_p` — determinism, descriptive labels, nominal p-values labelled EXPLORATORY/UNCLUSTERED;
  3. `test_immediate_abstain_threshold_grid_reads_frozen_rows_and_matches_expected` — T-grid determinism/metrics/scope note;
  4. `test_decide_final_branch_logic_covered` — all `decide_final` branches: low-stage accept, escalation high-stage accept, escalation abstain, abstain-disabled accept, escalation-disabled immediate accept/abstain.

## 4. Code notes and disclosures (Claude B accepted)

- **Frozen `FinalV1Model.evidence` pre-reads `bse_high` for every ROI** during evidence extraction (all view masks/predictions are computed before `decide_final` branches). **Outcomes are unaffected** because `decide_final` uses `D_high` only in the escalation branch. The frozen runner itself therefore does not prove sequential access; sequential-access proof is the supplementary poisoned-label `Replay` audit (37 trace rows, allowed view order `bse_low → se_low [→ bse_high]`, `se_high` never requested, 0 label-access attempts, deterministic rerun identical, terminal rows equal frozen rows) plus the workbench stage-1 adapter (S03). `decide_final` branch logic is now directly unit-tested.
- **Cross-fitted SE offset reduction:** with image-only Otsu and all-dark fixed polarity, raw `se_low` fractions do not depend on other training ROIs; the training-only "cross-fitted" offset algebraically reduces to the mean residual over the 8 training ROIs. The pooled calibrated SE bias 0.0 pp is an **algebraic identity / zero by construction** of fold-mean offsets (e.g. AsCast offset −26.01 = −(20.77+31.26)/2); the calibration result is the per-specimen residual spread **−11.27 / −2.23 / +13.50 pp** (AsCast / Q980_0h_WC / Q980_9h_AC).
- **BSE-low-only flowchart deviation:** Revised Plan flowchart allowed acceptance from `bse_low` alone; frozen v1 always buys `se_low` (cheap pair). BSE-low-only is retained only as a comparator (`METRIX_fixed_low`, 15.67 pp).
- **`core.iou` edge case:** returns 1.0 for empty-vs-empty masks; not triggered by any ROI here (documented code-review note only; frozen code/results untouched).
- **Macro vs pooled/micro (M9):** macro averaging is primary per official protocol. Frozen adaptive pooled/micro across the 11 accepted ROIs: accepted MAE **8.6578537 pp** (vs macro 8.2005), wrong-stop/accepted **7/11 = 0.636364** (vs macro 0.6111), accepted IoU **0.512088** (vs macro 0.5209). All-region MAE is 11.3152 both ways (4 ROIs per specimen).

## 5. Provenance chronology (M4; no invented timestamps)

| Event | Evidence | Recorded timing |
|---|---|---|
| Evaluator-only diagnostic `scripts/diagnose_views.py` printed outer predictions/labels for all 12 ROIs | File in repo (`scripts/diagnose_views.py`); disclosure repeated in all docs; `summary.json` | **Date-only / self-attested** for execution: script file filesystem mtime `2026-12-16 19:36:21` ICT; no git commit timestamp for the diagnostic run itself. Historical timing order (before freeze) is documented by the team, not cryptographically verifiable. |
| Design freeze `docs/v1-freeze.md` | Tracked file; first committed in `571df50` | Date-only in doc (`2026-12-16`, Thai time); filesystem mtime `2026-12-16 22:20:41` ICT; **date-only/self-attested, no git timestamp of the freeze act** |
| Frozen outer run `scripts/run_outer.py` outputs (`results/v1_outer/*`) | Tracked frozen outputs; re-derived 72/72 rows later | Filesystem mtimes `2026-12-16 22:24:25` ICT for `rows.csv`/`summary.json` (`results/v1_inner/summary.json` 21:37:23); **no git timestamp of the execution itself**; first git commit containing frozen outputs: **`571df50` 2026-12-16 23:48:10 +0700** |
| Git history (commit timestamps) | `git log --date=iso` | `571df50` 2026-12-16 23:48:10 +0700 (frozen v1) → `c13031b` 2026-12-17 00:13:59 +0700 (docs) → `07f8d9d` 2026-12-17 01:27:22 +0700 (figures/notes) → `467e252` 09:30:34 +0700 (supp analyses a–h) → `fc27040` 09:52:10 +0700 (figure package v1) → `b0752f7` 10:57:47 +0700 (cluster-aware reliability + immediate-abstain summary) → closure commit(s) recorded in `G:\michack-overview\STATUS-S01.md` |
| Ordering/implication | — | **Exposure preceded the design freeze.** Design was frozen on training-only inner validation after the earlier evaluator-only diagnostic had exposed outer predictions/labels; the frozen outer evaluation was then run once; **all outer numbers are retrospective**, not pristine held-out confirmation. |

## 6. Scientific revisions applied (user requirements + Claude B Round 1 M1–M10)

1. **Immediate abstention (T=0.70 only, post-hoc).** `pair_gate_immediate_abstain_no_upgrade` reduces cumulative cost proxy 20,552,089.6 → 10,066,329.6 = **51.02%** ((20,552,089.6−10,066,329.6)/20,552,089.6 = 0.51018; 15.7% → 7.7% of always-high). Accepted MAE 8.2005 pp, coverage 11/12 = 0.9167, accepted IoU 0.5209, wrong-stop/all 0.5833 and wrong-stop/accepted 0.6111 unchanged; all-region MAE 11.3020 vs 11.3152 pp. Limitations stated in all docs: wrong-stop remains high (7 accepted errors >5 pp among 11 accepted; macro per specimen, pooled 0.6364); coverage 11/12 not all; cost proxy = `dwell_s × 1e6 × pixel_count`, not real acquisition time or electron dose; retrospective/post-hoc on an already-exposed outer test with effective n ≈ 3 specimens; at T=0.70 the upgrade changed no accept/abstain decision and flipped 0/12 tolerance statuses; **not a free/unconditional improvement**. Added T-grid 0.50–0.95 `d_immediate_abstain_tgrid.csv`: decisions differ at T=0.50/0.60/0.65 (3/2/2 ROIs), so this is **not evidence high-dwell is never useful**; the 51.02% saving is the cost identity of one `bse_high` view on the one escalated ROI.
2. **Within-specimen clustering-aware reliability review.** Nominal ROI-level exact permutation p-values for D_low AUROC 0.875 (one-sided 0.0242, two-sided 0.0485 over 495 assignments) are explicitly labelled **exploratory/unclustered**; cannot claim specimen-generalizable significance. New `h_cluster_aware_reliability.json` (deterministic, tested): per-specimen AUROC 1.0 (AsCast, 2pos/2neg), 1.0 (Q980_0h_WC, 2pos/2neg), undefined (Q980_9h_AC, 4pos/0neg); exact within-specimen stratified label permutation (36 assignments) pooled one-sided p=0.0278, descriptive only; LOSO 0.833–1.0; specimen-cluster jackknife SE 0.100, descriptive interval 0.444–1.306 (not a formal CI); fragility retained (no-Nital-outlier 0.857, unclustered p2=0.0727; no-Nital n=6 0.667; Spearman permutation p=0.109). **M10 confound:** within-specimen discrimination is confounded with ROI type/etchant/magnification (AsCast positives both Nital / negatives both Vilella; Q980_0h_WC positives both Overview / negatives both Detail; Q980_9h_AC all positive).
3. **M1:** removed unequal-coverage "equal realized cost" headline; every doc leads with all-region MAE 11.315 vs equal-cost random mean 11.266 (11.32 vs 11.27), explains accepted 8.20 is at coverage 11/12 due to abstaining on the worst ROI, and states matched-control percentile is not significance.
4. **M2:** escalation/no-decision consequence and 51.02% saving scoped to T=0.70 only; T-grid table added (above).
5. **M3:** "robust positive result" replaced by **most consistent positive result; improves 2 of 3 held-out specimens; worse than BSE-low 12.72 and BSE-high 9.40 on Q980_9h_AC**; per-specimen table beside every headline MAE (README, results doc, summary, checklist, PDF/PPTX rebuilt).
6. **M4:** freeze/exposure wording corrected everywhere; provenance chronology in §5 above (date-only/self-attested where no git timestamps exist).
7. **M5:** 144 controls labelled a **12×12 escalation×abstention grid, not independent draws**; 7/144 lower accepted MAE mainly reflects abstaining on the single worst ROI (1/12 possible abstentions); removed "gate adds value over random"/"equals best"; descriptive positions, not significance tests.
8. **M6:** pooled calibrated SE bias 0.0 labelled algebraic identity / zero by construction; per-specimen spread −11.27 to +13.50 pp reported as calibration result; cross-fit reduction clarified.
9. **M7:** plateau T=0.70–0.90 stated as identical decisions because no ROI has D_low between 0.684 and 0.925 (data sparsity, not robustness).
10. **M8:** equal-cost random comparator reported as exact enumeration (12 single-ROI escalations: 11.232 ± 0.187 pp, range 10.678–11.364; seeds 0–19 retained per protocol but sample only 4 distinct subsets in AsCast fold, so seed SD ±0.06 overstates information).
11. **M9:** pooled/micro footnote beside macro: adaptive accepted MAE 8.6579 vs macro 8.2005; wrong-stop/accepted 7/11=0.6364 vs 0.6111; accepted IoU 0.5121 vs 0.5209.
12. **Code notes:** §4 above; tests added for `decide_final` branch logic and test count reconciled to 50.
13. **Rendered docs:** `docs/PROJECT-SUMMARY.md` + `.pdf`, `docs/METRIX-Presentation.pptx` + `.pdf`, `docs/VIDEO-SCRIPT.md`, `docs/TALLY-SUBMISSION.md` updated consistently; package README/DATA-DICTIONARY/manifest regenerated.

## 7. Figure Source Package verification (canonical)

- Path: `deliverables/METRIX-Figure-Source-Package/` and `deliverables/METRIX-Figure-Source-Package.zip`.
- Directory files: **303**; `FIGURE-MANIFEST.csv`: **303 rows**, all 303 on-disk files listed, **0 missing, 0 unlisted** (including `FIGURE-MANIFEST.csv` itself).
- ZIP: **303 entries**, **testzip None**, size **71,049,774 bytes (71.05 MB)**, SHA256 **`43de50d67b89bc292d2c7226047c6bb3f178094c9f47ff19231375e596c32d1c`**.
- `SHA256SUMS.txt`: 302 entries (all package files except `SHA256SUMS.txt` itself), **0 mismatches** locally and in clean clone. Package text files are CRLF-normalized and covered by `.gitattributes` (`eol=crlf`) so Git checkout preserves bytes across platforms.
- `README.md` count text agrees: "303 rows; every one of the 303 files"; includes new `raw/supplementary/h_cluster_aware_reliability.json` and `raw/supplementary/d_immediate_abstain_tgrid.csv`; scripts copies match repo `scripts/supp_build_figure_package.py`, `scripts/supp_run_all.py`, `scripts/run_notebook_03.py` in normalized text content (CRLF-normalized); `raw/frozen_sha256.txt` attests frozen files.
- Raw supplementary outputs match `results/supplementary/` byte-for-byte in the local build (39 outputs + manifest); `supp_outputs_manifest.csv` lists 39 outputs (40 files with manifest itself).

## 8. Clean-clone verification (pushed origin)

- Fresh clone: `git clone https://github.com/dFRYXlab/METRIX.git C:\Users\worap\AppData\Local\Temp\opencode\metrix-verify-s01b`.
- Verified commit at closure commit: **`668611d05abcde8b72bfeab94d94b5f6158d27c6`** (`668611d`, branch `main`; parents `db6ba37` closure S01b, `b0752f7` cluster-aware reliability; origin `https://github.com/dFRYXlab/METRIX.git`).
- **Frozen v1:** 16/16 frozen files in the clone match `results/supplementary/frozen-sha256-after.txt`; no frozen file modified in working repo (`git status` clean).
- **Full pytest in clean clone:** `python -X utf8 -m pytest tests -q` with `PYTHONPATH='src;C:\michack3-work\.tools'` (pytest harness from untracked local `.tools`; no heavy installs) → **exit 0, `50 passed, 1 warning in 34.53s`** (39.04 s wall; same third-party `anyio` deprecation warning only).
- **Package in clean clone:** ZIP `deliverables/METRIX-Figure-Source-Package.zip` = **71,049,774 bytes (71.05 MB), SHA256 `43de50d67b89bc292d2c7226047c6bb3f178094c9f47ff19231375e596c32d1c`**; **303 ZIP entries, testzip None**; package directory **303 files**, `FIGURE-MANIFEST.csv` **303 rows**, **0 missing, 0 unlisted**; `SHA256SUMS.txt` **302 entries, 0 mismatches** (`.gitattributes` `eol=crlf` keeps package text bytes stable in checkout).
- **Notebook 03 in clean clone:** `python -X utf8 scripts\run_notebook_03.py` with a directory junction `data\processed` → local `G:\michack3-work\data\processed` (starter processed data are not tracked in Git; read-only use) → **exit 0, 108.2 s, 11 code cells, 11 output blocks, errors=0**; real outputs include cluster-aware reliability and immediate-abstain T-grid. (Running the harness rewrites the clone's notebook file only; the clone is a disposable verification copy and the push commit remains unchanged.)
- **Public repository check:** GitHub API `https://api.github.com/repos/dFRYXlab/METRIX` returned HTTP 200, `private=false`, `default_branch=main`; `git ls-remote` `refs/heads/main` = `668611d05abcde8b72bfeab94d94b5f6158d27c6`. Starter/organizer repository was never pushed.

### Final addendum
- This clean-clone evidence refers to code/package commit `668611d`. A final docs-only addendum commit updates this report section and `G:\michack-overview\STATUS-S01.md`; final `main` SHA is recorded in `STATUS-S01.md` and the final report. No frozen results, package bytes, source code, tests, notebook or rendered PDFs/PPTX were changed by the addendum.
