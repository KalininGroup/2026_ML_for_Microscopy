# Slides outline (6 + 2 backup)

Placeholders in [BRACKETS] are final numbers still to come from Swathi.

## 1. Problem
- HR-AFM df images show molecular skeletons, but atoms, side groups and out-of-plane groups are hard to read by eye.
- Goal: structure + connectivity with statistical confidence (Challenge 1.4).
- Data: Zahl's expert crops, exact references for known molecules, meteorite scans without ground truth.
- Figure: `fig_problem_example` (one df image + crop)
- Note: Experts read these by hand and disagree on weak groups. We want a ranked answer with an honest confidence.

## 2. Workflow
- Claude proposes candidates -> RDKit expands/filters them -> ppafm simulation decides.
- Claude never has the last word: physics ranking does, and the agent may abstain.
- Every API call goes through a budget ledger (cost guard).
- Figure: `fig_workflow_diagram` (to draw)
- Note: Claude is good at ideas, bad at geometry. The simulator scores each candidate against the measured image.

## 3. Physics works
- Oracle (true structure in pool, physics only): ranked 1st in 2/3 known molecules, 2nd in 1/3.
- Closed-set physics is therefore strong; the weak link is candidate generation.
- The 2nd-place case is TOAT-Cl-2Br lost to TOAT.
- Figure: `oracle_rank_table`
- Note: n = 3 is tiny, so this shows feasibility only, not an accuracy. See the oracle run for CIs.

## 4. Test result vs baselines
- Top-1 on test: 8/30 = 27% (95% CI 12%-46%) vs size-only baseline 0/30 (library of 186); closed-set physics-only 23/30 (58%-90%); shuffle chance 34%.
- Per molecule: H2Pc 8/15, TOAT 0/7, TOAT-Cl-2Br 0/8; TOAT is the failure case (TOAT-Cl-2Br wrongly ranked as TOAT).
- Exact refs = InChIKey match; expert refs = carbon core only.
- Figure: `top1_vs_baselines.png` + `per_molecule.png`
- Note: Test split was never used for tuning. Overall 27% is not above the 35% chance of the 3-molecule shuffle. Report CIs, not just point values.

## 5. Honest confidence
- TOAT: mean confidence 0.984 and 0/7 correct -> overconfidence is real; test AUROC 0.585 (confidence) / 0.58 (physics margin); Platt scaling cuts test ECE 0.599 -> 0.251.
- Meteorites: no ground truth, agent is cautious (6/15 abstained, low confidence).
- Confidence should be read together with evidence labels (core / side / hetero).
- Figure: `calibration.png` (+ `fig_reliability_test.png`)
- Note: A confidence number is only useful if low confidence predicts errors. We show where it does not.

## 6. Meteorites
- 15 scans: 6 abstained, 3 failed parse, 6 answered; median confidence 0.10.
- Plausibility vs Fig. 10 (Frye-Jones 2026): 6 plausible, 0 implausible, 6 can't tell (of 12; Muhammed's verdicts). No identification claimed; scan-to-panel mapping unknown.
- 3 scans returned an identical SMILES (generator prior). Next: ask Zahl for CDXMLs, map scans to panels.
- Figure: `results/final/charts/meteorite_outcomes.png`
- Note: These are hypotheses, not answers. The honest result is that the agent knows when it does not know.

## Backup A. Cost & caching
- Cost per molecule: average $0.033, maximum $0.053; total benchmark cost not in the result files (TO ADD from the cost ledger); prompt-cache hit rate 95%.
- Budget ledger stops runs before the cap.
- Figure: `results/final/charts/cost.png`
- Note: Prompt caching of the system prompt and tools drives the saving. Dry-run before every paid run.

## Backup B. Limitations & future work
- Small benchmark (30 exact + 4 expert test cases, 3 molecules); expert refs are Zahl's carbon cores, not truth.
- Side groups slightly out of plane remain hard; candidate generation is the bottleneck.
- Future: model-compound imaging, per-site side-group table, more calibration data, force-volume Z maps.
- Figure: none
- Note: Be explicit about what the data can and cannot support.
