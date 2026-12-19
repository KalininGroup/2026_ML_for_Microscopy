# Submission data: every result, source and open item

One page to build the write-up, the video and the form from. Numbers are copied from the files named in the "Source" column, as of 18 Dec. **PENDING** means the number does not exist yet. Nothing here is invented: if a cell says PENDING, run the thing, don't estimate.

Checklist of actions: [TODO.md](../TODO.md). Form values: section 8.

## 1. Status in one look

| Item | Status |
|---|---|
| B0 on hub V100 (split_v2, 3 seeds) | done |
| B0 on Colab A100 (3 seeds) | done, committed (`results/colab_a100/`) |
| B0 on Colab L4 (3 seeds) | done |
| Agent runs v1.2 (5 runs, 20 tries) | done, analysed |
| Harness v3.0.0 code and tests | done on branch, draft PR #57 |
| **B2 v3 run** | **PENDING** (the GPU comparison run was left for Andrei) |
| **B3 v3 run** | **PENDING** |
| Speed table on the platform used | **PENDING** (`results/split_v2/speed_table.json`; commands in `docs/harness-v3.md` §2.5) |
| Final test scoring (7 test images, one time) | **PENDING** (`scripts/final_test.py`, `scripts/make_results.py`) |
| Extra seeds for the best configuration | **OPEN team decision** |
| Which single LLM B2 uses, which models B3 may pick | **OPEN** in CLAUDE.md. The code defaults are B2 `claude-opus-5-5`, B3 models in `src/mh3/agent/models.py`. Confirm. |
| Team told about the 12-call research phase | **OPEN** (CLAUDE.md lists it as agreed by Andrei; the team must be told before the comparison) |
| Summary, video, form | not done. Two summary drafts: `docs/summary/summary-draft.md` (fuller, merged from `docs/t14-summary-draft`, numbers from the 17 Dec L4 runs) and `docs/handin-summary.md` (A100 plan). Video script `docs/video-script.md`. |
| B0 robustness (noise, contrast, brightness, blur, magnification) | done, merged (section 2b) |
| Team logo reference | merged (`docs/logo/`) |

## 2. B0 baseline (no agent): full data

U-Net, resnet34, ce+dice, martensite weight 1, flips, crop 512, lr 0.0003, 8 min of training, seeds 0 to 2, the same 20 validation images (split_v2). Mean ± sample std over 3 seeds.

### 2.1 Per seed (martensite IoU)

| Platform | seed 0 | seed 1 | seed 2 | mean ± std | epochs in 8 min |
|---|---|---|---|---|---|
| hub V100 | 0.8028 | 0.8027 | 0.8044 | 0.8033 ± 0.0010 | about 265 |
| Colab A100 | 0.8116 | 0.8093 | 0.8032 | 0.8080 ± 0.0043 | 372, 374, 371 |
| Colab L4 | 0.7949 | 0.8067 | 0.7996 | 0.8004 (range 0.012) | about 185 |

The A100 driver log prints "sd 0.0035". That is the population std. The summary file uses the sample std (0.0043). Use 0.0043 and say "sample std, 3 seeds". The hub epochs and L4 epochs are from `docs/analysis/v1.2-analysis.md`.

### 2.2 All metrics

| Metric | hub V100 | Colab A100 |
|---|---|---|
| martensite IoU | 0.8033 ± 0.0010 | 0.8080 ± 0.0043 |
| ferrite IoU | 0.9164 ± 0.0005 | 0.9183 ± 0.0018 |
| mIoU | 0.8598 ± 0.0008 | 0.8631 ± 0.0031 |
| martensite precision | 0.8917 ± 0.0017 | 0.8929 ± 0.0016 |
| martensite recall | 0.8902 ± 0.0013 | 0.8947 ± 0.0041 |
| ferrite precision | 0.9560 ± 0.0005 | 0.9578 ± 0.0016 |
| ferrite recall | 0.9567 ± 0.0008 | 0.9570 ± 0.0006 |
| martensite fraction error, signed (pp) | −0.048 ± 0.092 | +0.056 ± 0.105 |
| martensite fraction error, mean abs (pp) | 1.412 ± 0.202 | 1.432 ± 0.062 |
| error rate within 2 px of a boundary | 0.2879 ± 0.0020 | 0.2850 ± 0.0003 |
| error rate elsewhere (interior) | 0.0258 ± 0.0001 | 0.0245 ± 0.0017 |
| share of all errors in the boundary band | 0.644 ± 0.001 | 0.654 ± 0.016 |
| small martensite regions (< 200 px), total | 213 | 213 |
| small regions missed | 85.7 ± 0.6 | 78.0 ± 9.2 |
| false martensite regions | 164.7 ± 6.4 | 177.0 ± 27.8 |
| GPU seconds per run | 480.6 | not recorded (the summary shows 0) |

Sources: `results/split_v2/b0_summary.json`, `results/colab_a100/b0_summary.json`, per-seed rows in `results/colab_a100/b0_rows.jsonl` and `results/split_v2/logbook/B0.jsonl`. Run ids: hub `B0-20261216-234517-aac645`, `-235327-66bffa`, `B0-20261217-000136-51717b`; A100 `B0-20261218-000015-7b1c3e`, `-000843-6aec09`, `-001655-1e8c1b`.

### 2.3 Hardest and easiest fields (A100, martensite IoU, mean of 3 seeds)

| Field | IoU | predicted martensite fraction | true fraction |
|---|---|---|---|
| 85 | 0.643 | 0.314 | 0.302 |
| 76 | 0.731 | 0.170 | 0.175 |
| 99 | 0.760 | 0.181 | 0.171 |
| 46 | 0.777 | 0.217 | 0.226 |
| 20 | 0.780 | 0.213 | 0.213 |
| 15 | 0.861 | 0.234 | 0.219 |
| 74 | 0.907 | 0.437 | 0.424 |

Mean true martensite fraction over the 20 fields: 0.286. Field 85 has the worst IoU although its area fraction is close (0.314 vs 0.302): the pixels are wrong in places, the total is not. That is the point for the physics story: IoU and phase fraction measure different things. Per-image numbers for the other 13 fields are in `b0_rows.jsonl`.

### 2.4 What B0 tells us

- **Platforms differ.** A100 B0 is +0.0047 above the hub B0 (0.8080 vs 0.8033), and its seed std is 4× larger. An agent judged against the wrong platform's B0 gets that difference for free. Compare each agent only with its own platform's B0.
- **B0 noise sets the bar.** The keep rule is +0.005 martensite IoU. The A100 B0 std is 0.0043, so a +0.005 gain is about one seed std there. One seed per agent try cannot separate a real gain from noise.
- **Errors are mostly boundary errors:** about 64 to 65% of all wrong pixels lie within 2 px of a phase boundary, where the error rate is 0.285 against 0.025 elsewhere. Small martensite islands are missed (78 to 86 of 213) and false ones appear (165 to 177).
- **Fraction error is small and unbiased:** signed error is within ±0.1 pp, mean absolute 1.4 pp. The headline number metallurgists care about (martensite area fraction) is already good.
- **Paper baseline (different split, not comparable):** nnU-Net Dice 95.8% ferrite, 90.3% martensite (Medghalchi et al. 2024). Martensite predicted as ferrite: 12 to 20% of martensite pixels.
- **Weights:** GitHub Release `b0-split-v2-seed0` (B0 only). Agent-track weights are PENDING (`scripts/package_weights.py`).

## 2b. Robustness of B0 (Daniel, `feat/t12-robustness`, merged)

B0 seed 0 (`b0-split-v2-seed0`), 20 validation fields, simulated microscope changes. Martensite IoU, then signed martensite fraction error in pp (negative = martensite missed). Clean: 0.803, −0.1 pp.

| Change | Levels → martensite IoU (fraction error pp) |
|---|---|
| Shot noise (electrons per pixel, fewer = noisier) | 200: 0.736 (−2.9) · 50: 0.402 (−15.9) · 20: 0.110 (−25.0) · 10: 0.047 (−26.7) · 5: 0.023 (−27.2) |
| Contrast factor | 0.5: 0.778 (−1.3) · 0.7: 0.794 (−0.4) · 1.4: 0.806 (−0.4) · 2.0: 0.789 (−0.7) |
| Brightness offset (grey levels) | −60: 0.771 (−1.7) · −30: 0.795 (−0.8) · +30: 0.804 (+0.3) · +60: 0.797 (+0.9) |
| Defocus blur (sigma, px) | 1: 0.804 (+0.3) · 2: 0.789 (+0.2) · 3: 0.732 (−2.3) · 4: 0.569 (−9.3) |
| Magnification (scale factor) | 0.5: 0.752 (+1.9) · 0.75: 0.796 (+0.9) · 1.33: 0.779 (−1.6) · 2.0: 0.723 (−4.5) |

Reading: **noise is where B0 breaks.** Below about 200 electrons per pixel the model stops seeing martensite and the fraction error becomes a large one-sided underestimate. Contrast and brightness changes within ±30% cost little. Blur above 2 px and scale changes of 1.33× or more hurt clearly. Files: `results/split_v2/robustness_b0.json`, `figures/robustness_b0.png`, `figures/robustness_examples_b0.png`, script `scripts/robustness.py`, test `tests/test_robustness.py` (needs torch; not run on the build laptop).

## 3. Agent runs v1.2 (done; the evidence for why v3 exists)

20 tries over 5 runs: 5 keeps. Keep rule: +0.005 martensite IoU and fraction error at most 0.5 pp worse. Source and full table: `docs/analysis/v1.2-analysis.md`, `docs/review-17-dec/colab-results.md`.

| Run | Hardware | Tries kept | Best martensite IoU | LLM cost (USD) |
|---|---|---|---|---|
| hub-B2 | V100 | 1 of 4 (focal+dice, +0.0095) | 0.8128 | 2.03 |
| hub-B3 | V100 | 0 of 4 | 0.8055 | 1.07 |
| colab-B2-r1 | L4 | 2 of 4 (scale aug, lr 0.001) | 0.8242 (kept: 0.8233) | 1.75 |
| colab-B3 | L4 | 1 of 4 (U-Net++) | 0.8192 (kept: 0.8148) | 1.37 |
| colab-B2-r2 | L4 | 2 of 4 | 0.8275 | 2.33 |

Findings to quote (all single seeds):
- **focal+dice and lr 0.001 do not mix**: IoU fell about 0.02 in 2 of the 3 runs that combined them, 10× the hub noise band.
- **U-Net++ halves the epochs** in the fixed 8 minutes (148 vs 265 on V100, 83 vs 185 on L4).
- **Colab keeps are weak evidence**: the +0.005 threshold is about one L4 seed std (L4 range 0.012).
- frac MAE decided none of the 20 tries.
- 6 of 12 Colab tries cited a verified literature passage; several passages spoke against the agent's own change.
- Corrected counts (18 Dec): the next-question was followed in 9 of 15 transitions; 20 of 29 queries contain "dual-phase steel". Use the corrected analysis, not older drafts.

**Dry run on the validation images (not a test result)**, L4 Colab, v1.2: `results/colab_l4/dryrun_val_results.md`

| Measure | B0 | B2 | B3 |
|---|---|---|---|
| IoU martensite | 0.7949 | 0.8233 | 0.8148 |
| mIoU | 0.8538 | 0.8738 | 0.8681 |
| fraction error, mean abs (pp) | 1.61 | 1.52 | 1.14 |
| tries / kept | 3 / 0 | 4 / 2 | 4 / 1 |
| LLM calls | 0 | 43 | 54 |
| LLM cost (USD) | 0.00 | 1.75 | 1.37 |

Label this "validation, one seed, B0 = seed 0 (the lowest)". Do not present it as the final result.

## 4. v3 results to fill (PENDING)

Run on the **same platform as the B0 you compare with** (the A100 B0 if the A100 is used). Commands: `docs/harness-v3.md` §2.3. Gate check: `python scripts/check_track.py --track B2 --results-dir <dir>`.

| Track | Platform | martensite IoU | mIoU | fraction error (pp) | tries kept | GPU min | LLM calls | tokens in / out | LLM $ | wall time |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 | | | | | n/a | | 0 | 0 | 0 | |
| B2 v3 | | | | | | | | | | |
| B3 v3 | | | | | | | | | | |

Also needed from the v3 runs (after the run, from the logbook):
- distinct setting combinations tried; do B2 and B3 converge to the same config?
- keep rate of literature-inspired ideas vs the agent's own reasoning (the judges' question: did the research help?);
- predicted vs actual gain per try;
- ideas outside the settings menu (logged by v3), as evidence for what the menu limit costs;
- cost per step (research phase, card drafts, images, model choices);
- model choices by the B3 main agent and the reason logged;
- crash or resume events (a crash mid-try refills the literature budget: note it if it happens).

Output locations: `docs/harness-v3.md` §5 ("What it writes and where (for the hand-in)").

## 5. What the system is (for the write-up)

- Challenge 1.21, Heeju Ahn (SKKU): agent-guided model design for phase segmentation in multiphase steels. Data: DP800 benchmark, 170 SEM image and mask pairs, split 143 / 20 / 7 (train, validation, internal test). Labels: ferrite, martensite, ignore (255).
- Tracks: B0 baseline, B2 single-LLM agent, B3 task-dependent LLM selection. **No B1** (no time): a stated limitation.
- Budget: 4 tries per track, 8 min training per try, one setting menu (`SEARCH_SPACE` in `src/mh3/config.py`), literature only through Nick's tool.
- Harness v3.0.0: loop v2, one session per track with memory, researcher / analyst / critic as sub-agent tools, a research phase before try 1 (12 calls), 2–3 cards per try with the critic choosing one, error maps shown to the analyst, epochs and training curve visible, B0 reference from the run's own platform. Details: `docs/harness-v3.md`, `docs/superpowers/reports/2026-12-18-harness-v3-report.md`.
- Terms to use: framework (LangChain), harness, configuration, agent, environment, run (CLAUDE.md "Terms for the agentic system").
- Resource use to report (the proposal requires it): LLM calls, tokens, USD, GPU minutes, researcher effort.

## 6. Limitations to state (do not hide these)

- No B1 track.
- Agents change only a fixed settings menu; the proposal says the architecture "is not restricted".
- Single run per agent track, seed 0 only. Differences inside the B0 seed range are not evidence.
- The validation set is a reconstruction of the official split (the paper has 131/33/7; official is 143/20/7). The prepared 170-pair subset was not public.
- Platforms differ (hub V100, Colab L4, Colab A100): compare only within one.
- The v3 research phase has 12 literature calls on top of 4 per try; B2 and B3 get the same.
- Literature quotes are checked for exact wording, not for relevance to steel.
- Open risks from the harness report §7: a dead network slows the research phase; the sub-agent prompts name the track (one token differs between B2 and B3); a crash mid-try refills the literature budget.
- Hand-in summary draft also lists: analyst images are produced inside Colab on the A100 setup (confirm with the person who built it).

## 7. Disclosures and attributions (the integrity agreement requires them)

- **Work before the hackathon start (Tue 15 Dec 17:00 Vienna):** list anything done earlier. I don't know of any. Confirm with the team.
- **Data:** Zenodo record 11224127, CC BY 4.0. Paper: Medghalchi et al. 2024, Materials & Design.
- **Code and models:** PyTorch, segmentation-models-pytorch (U-Net, U-Net++, resnet34), LangChain, Anthropic Claude models, the literature tool by Nick (`src/mh3/literature`), OpenAlex and Springer open access (literature sources). Check `requirements.txt` for the full list.
- **Skills and methods:** `docs/agent-skill-sources.md` and `docs/t7-method/notes/SOURCES.md`.
- **Hackathon resources used:** Claude API credits (if used), TU Wien JupyterHub V100, Google Colab. Valency MCP: only if used.
- **AI tools used to write code:** say it plainly (Claude Code built much of the v3 harness).

## 8. Form values

| Field | Value |
|---|---|
| Title | Agent-Guided Model Design for Phase Segmentation in Multiphase Steels |
| Problem number | **1.21** (the form's example text says 1.17) |
| Tags | SEM/TEM/STEM, AI agents, Claude API credits; Student team if it applies; Valency MCP only if used |
| Keywords | segmentation, SEM, multiphase steel, martensite, AI agents, LLM agents, phase fraction |
| Repo | https://github.com/andreisticlaru/microscopy-hackathon-3 (decide the branch first, see TODO) |
| Video, write-up | PENDING |
| Team size | 4: David, Andrei, Nick, Daniel |
| Per member | full name, email, affiliation, role, participation site: **PENDING, ask each person** |
| Participation site | TU Wien (Vienna) if everyone was at the local node, else Online |

Description (max 500 characters; fill the last sentence from section 4):
> Challenge 1.21: can LLM agents improve a phase-segmentation model for dual-phase steel SEM images? Each agent changes one training setting per try (4 tries, 8 min each), using literature search, a critic and error-map analysis. We compare a no-agent baseline (B0, martensite IoU [A100: 0.808]), a single-LLM agent (B2) and a model-per-role agent (B3) on accuracy, phase-fraction error and LLM cost. Result: [B2 and B3 martensite IoU, kept tries, cost].

## 9. Documents and figures to produce

| Deliverable | Spec | Start from | Status |
|---|---|---|---|
| Write-up | 2 pages max, Google Doc, "Anyone with the link can view" | `docs/summary/summary-draft.md` (team names, sections 1 to 4 written), `docs/handin-summary.md`, this file | draft with `___` |
| Video | 2 to 3 minutes, YouTube public or unlisted | `docs/video-script.md` | draft with a gap for results |
| Form | Tally; links must be public | section 8 | not started |
| Local presentation | Thu 17 Dec, 10-minute slot, 2–3 min talk (TISS grade only) | video script | check if done |

Figures (must be made by code into `figures/`, not by hand):
- results table B0 / B2 / B3 (`scripts/make_results.py`);
- cost vs quality plot and error maps (`results/colab_l4/figures/` has the v1.2 dry-run versions);
- one card and one error map for the video (mock screens in `figures/mocks/`);
- speed table (U-Net vs U-Net++, encoders) after `scripts/speed_table.py`.

## 10. Agent outputs: what is on GitHub and what is not

All paths are on branch `feat/t5-t7-harness-v1-3`, which is pushed.

| Run | Logbook (cards, critique, decision, cost) | Literature calls and quotes | Event trace | Training runs |
|---|---|---|---|---|
| hub-B2, hub-B3 (V100, v1.2.1) | tracked: `harness/registry/runs/hub-*/logbook.jsonl` | tracked: `.../literature/` | tracked: `events.jsonl`, `trace_raw.txt` | tracked: `.../train_runs/` |
| colab-B2-r1, colab-B3, colab-B2-r2 (L4, v1.2.0) | tracked: `harness/registry/runs/colab-*/logbook.jsonl` | tracked: `.../literature/` | **none** (the Colab run kept no trace) | tracked: `.../train_runs/` |
| Same Colab runs, raw folders | tracked: `results/colab_l4/`, `results/colab_l4_b2_run2/` (logbook, literature, runs, figures, dry-run table) | | | |
| B0 hub | tracked: `results/split_v2/` | | | |
| B0 A100 | tracked: `results/colab_a100/` (`b0_rows.jsonl`, `b0_summary.json`, `b0_driver.log`) | | | tracked: `results/colab_a100/runs/` (config, scores, train log, meta; weights, predictions and error maps gitignored) |
| **v3 B2 and B3** | **do not exist yet** | | | |

- **The agent's actual cards** (hypothesis, predicted size, falsifier, evidence, own reasoning), the critic's objections, the decision and reason, the cost per call, and the analyst's reading are all fields of each logbook row. Field list: `docs/harness-v3.md` §5. v3 rows add `card_set` (all 2 to 3 cards), `review`, `outside_menu`, `model_choices`, `llm_by_step`.
- **Not on GitHub for any run, by design:** model weights (`weights.pt`), prediction images (`pred_val/`) and error maps (`error_maps_val/`) are gitignored or were left out. The write-up and video need error maps, so generate them for the final runs and commit the few you show into `figures/`.
- **Untracked and unexplained:** `results/literature/B2.jsonl` and `B2_evidence.jsonl` (written 17 Dec 07:29, a B2 search with an arXiv 429 fallback). I don't know which run they belong to. Check that before committing; the registry already holds the literature records of the five v1.2 runs.
- **v3 outputs go to `MH3_RESULTS`, which must be outside the repo** (`docs/harness-v3.md` §2.2). After the run, copy the logbooks, memory, literature records, traces and run folders (without `weights.pt`) into the repo, or record them with `python harness/build.py --register v3.0.0` and then commit. Otherwise the v3 evidence exists only on the hub.
- **Passage texts** stay in `~/.cache/mh3_literature/` on purpose (machine-local). The quotes in the logbook are enough.

## 11. Where everything is

| What | Path |
|---|---|
| Harness guide, run commands, outputs | `docs/harness-v3.md` |
| Build report and open risks | `docs/superpowers/reports/2026-12-18-harness-v3-report.md` |
| v1.2 analysis (corrected) | `docs/analysis/v1.2-analysis.md` |
| Colab results 17 Dec | `docs/review-17-dec/colab-results.md`, `results/colab_l4/` |
| Leakage review, issues found | `docs/review-17-dec/leakage-review.md`, `issues-found.md` |
| Registry of versions that ran | `harness/registry/` |
| Official rules and judging | `docs/submission-and-judging.md`, `docs/plan-1.21.md` §2 |
| Challenge proposal (the spec) | `topic/github/proposal.md` |
