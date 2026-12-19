# Project report: what we built, what the agent runs showed, what we changed and why

Challenge 1.21, *Agent-Guided Model Design and Optimization for Phase Segmentation in Multiphase Steels* (Heeju Ahn, SKKU). Team Group 6, TU Wien node: Andrei Sticlaru, David-Alexandru Donosa, Nichita Sorin Sacolic, Daniel Petriceanu. Microscopy Hackathon 3, 15–18 Dec 2026.

This page is the one place that tells the whole story. Every number is copied from a file in this repo (named next to it); details live in the linked documents. State: **18 Dec, early morning**. The harness v3 runs and the one-time test scoring are **not done yet** (section 9).

## 1. In one paragraph

We built a pipeline that segments ferrite and martensite in SEM images of DP800 dual-phase steel and reports the martensite area fraction. We then built LLM agents that try to improve the segmentation model by changing its training settings, four tries of eight minutes each, with a literature tool, a critic and an analyst. We compared a fixed baseline (B0) with a single-LLM agent (B2) and an agent that uses a different model per role (B3). We ran 20 agent tries in 5 runs, then took the runs apart try by try. The agents found real but small gains, all from the same handful of ideas. A fresh copy of the same model, given the same information, made the same choices in 5 of 8 tries. So the harness needed different **information** and **rules**, not more runs. That analysis produced harness v1.3 and then v3.0.0, which are documented below with the reason for each change.

## 2. The task and the rules we set

**Task (from the proposal):** produce phase maps and phase-area fractions, and compare B0 (common baseline), B1 (researcher-led), B2 (single-LLM agent) and B3 (task-dependent LLM selection) on accuracy, phase-fraction error, researcher effort, run time and LLM resource use. Data: the DP800 benchmark, 170 SEM image and mask pairs, 512 × 512, labels ferrite, martensite and ignore. Split 143 train / 20 validation / 7 internal test. Source: Zenodo record 11224127 (CC BY 4.0), paper Medghalchi et al. 2024.

**Team decisions (17 Dec, recorded in `CLAUDE.md`):**

| Decision | Why |
|---|---|
| Tracks B0, B2, B3. **No B1** | No time for a researcher-led track. Stated as a limitation, because R6 asks for it |
| Agents change only the settings menu (`SEARCH_SPACE` in `src/mh3/config.py`) | Every try is comparable and can't break the trainer. Limitation: the proposal says the architecture "is not restricted" |
| 4 tries per track, 8 min of training per try (as B0) | The same budget for every track. A crash or a run over 15 min counts as a try |
| Keep rule (`keep_change()`): +0.005 martensite IoU, and the fraction error no more than 0.5 pp worse | The threshold is 2.5× the B0 seed noise on the V100 (±0.002) |
| Literature only through our own tool, at most 4 calls per try, the same for every track | Fairness between tracks (R9). The dataset paper is hidden from the tool (no leak) |
| Data split `split_v2` | Overlapping fields kept on the same side (section 3) |
| LangChain for every LLM call. One GPU job at a time | One framework, so traces and costs are comparable |

## 3. What we built, and who built it

| Part | What it does | Where | Who |
|---|---|---|---|
| Data and split (T1) | Rebuilds the 170 pairs from Zenodo. **Leakage audit:** 10 field pairs overlap in the image, and 2 of them crossed train/validation. `split_v2` keeps every pair together. B0 moved from 0.800 to 0.803 | `scripts/standin_data/`, `data/splits/split_v2.json` | Andrei |
| Metrics (T2) | Per-phase IoU, precision and recall; signed and absolute fraction error; error rate near boundaries and in the interior; missed and false small regions; error maps | `src/mh3/metrics.py` | Andrei |
| Trainer, settings menu, runner (T3) | U-Net (resnet34) with a fixed 8-minute budget; the menu the agents may change | `src/mh3/config.py`, `train.py`, `runner.py` | Daniel |
| B0 baseline (T4) | 3 seeds on the V100, every T2 score logged and summarised | `results/split_v2/` | Daniel |
| Agent loop (T5) | Main agent writes a hypothesis card, a critic reviews it, the GPU trains, a judge in code applies the keep rule, an analyst explains the result | `src/mh3/agent/` | Andrei, David |
| Literature tool (T6) | OpenAlex and arXiv search, full-text reads, quotes checked word for word, budget per try, dataset paper hidden | `src/mh3/literature/` | Nick |
| Briefing and skills (T7) | What every role reads: the task, the rules, how to reason; a library of method skills | `docs/briefing/`, `docs/t7-method/`, `src/mh3/agent/skills/` | Daniel (briefing), Nick (skills) |
| B3 model choice (T8) | Which model each role uses, with an escalation ladder | `src/mh3/agent/models.py` | Andrei |
| Hub setup (T11) | One script: PyTorch for the hub GPU, packages, data, a GPU smoke test | `scripts/setup_hub.sh` | Daniel |
| Final test and results (T12) | One-time scoring on the 7 test images, results table and figures | `scripts/final_test.py`, `scripts/make_results.py` | David |
| Robustness (T12) | B0 under simulated microscope changes (section 5.3) | `scripts/robustness.py` | Daniel |
| Weights and demo (T13) | Prediction script, weights packaging, demo notebook, GitHub Release `b0-split-v2-seed0` | `scripts/predict.py`, `scripts/package_weights.py`, `notebooks/` | Daniel |
| Colab backup and remote GPU | The agent runs on a laptop while training runs on a Colab GPU | `notebooks/mh3_colab.ipynb`, `src/mh3/remote.py` | David, Andrei |
| Registry and dashboard | Every agent version and run that ran: configs, full prompts, skills, logbooks, traces | `harness/` | Andrei |
| Analysis of the v1.2 runs, harness v1.3 and v3.0.0 | Sections 6 to 8 | `docs/analysis/`, `docs/harness-v3.md` | Andrei, Nick |
| Summary, video, presentation | Drafts and the local presentation on 17 Dec | `docs/summary/`, `docs/handin-summary.md`, `docs/video-script.md` | David (deck), Nick (summary), Daniel (presented) |

## 4. Timeline

| When | What happened |
|---|---|
| Tue 15 Dec | Openings. We picked challenge 1.21 and set up the repo, `CLAUDE.md` and the git workflow (`dev` + one branch per task + squash-merged PRs) |
| Wed 16 Dec | Team plan with tasks T1–T14 on the project board. Trainer and settings menu (T3); data rebuilt from Zenodo; first B0 on the V100 |
| Thu 17 Dec, night | Leakage audit and `split_v2` (T1); metrics (T2); B0 rescored with every metric (T4); literature tool (T6); briefing (T7); weights release and demo (T13); team decisions; MIT licence |
| Thu 17 Dec, day | Agent fixes (#47, #50) after a review of our own agent (section 7). Colab L4 runs: 3 agent runs. **Official hub V100 runs at commit `3923a17` (v1.2.1): hub-B2 and hub-B3**. B0 measured on a T4 too (0.805, the same as the V100). Local presentation at 17:40 |
| Thu 17 Dec, evening | Hub storage outage (~19:30). Robustness study of B0. Final test script, review notes and the Colab results merged |
| Fri 18 Dec, night | Remote Colab GPU and the run registry merged. Analysis of all 20 v1.2 tries with a blind replay. Harness v1.3, then v3.0.0 (draft PR #57). B0 on a Colab A100 (0.808 ± 0.004). Hand-in drafts |

## 5. Results

### 5.1 B0, the baseline (no agent)

U-Net, resnet34, CE + Dice, flips, crop 512, lr 0.0003, 8 minutes, seeds 0–2, the same 20 validation fields. Source: `docs/submission-data.md` §2.

| Platform | Seed 0 | Seed 1 | Seed 2 | Martensite IoU, mean ± sd | Epochs in 8 min |
|---|---|---|---|---|---|
| Hub V100 | 0.8028 | 0.8027 | 0.8044 | **0.8033 ± 0.0010** | about 265 |
| Colab A100 | 0.8116 | 0.8093 | 0.8032 | 0.8080 ± 0.0043 | about 372 |
| Colab L4 | 0.7949 | 0.8067 | 0.7996 | 0.8004 (range 0.012) | about 185 |
| Hub T4 (check) | 0.804 | 0.805 | 0.807 | 0.805 | n/a |

On the V100: ferrite IoU 0.916, mean IoU 0.860, **martensite fraction error 1.41 pp mean absolute, −0.05 pp signed** (no bias). 64% of all wrong pixels lie within 2 px of a phase boundary, where the error rate is 0.288 against 0.026 elsewhere. 86 of 213 small martensite islands are missed.

**What it means physically:** the number metallurgists use, the martensite area fraction, is already good to about 1.4 pp. The remaining IoU loss is mostly at phase boundaries, where the label itself is uncertain at the SEM resolution. IoU and fraction measure different things. Field 85 has the worst IoU (0.64) but its fraction is close (31.4% vs 30.2%).

**Each platform needs its own B0.** The A100 B0 is 0.005 above the V100 B0, as much as the whole keep threshold. An agent judged against another platform's B0 would get that for free.

### 5.2 The agent runs (harness v1.2, 20 tries)

Sources: `docs/analysis/v1.2-analysis.md` §1, `harness/registry/runs/`.

| Run | GPU | Kept | Best martensite IoU | LLM cost |
|---|---|---|---|---|
| **hub-B2** (Opus for every role) | V100 | focal+dice loss (+0.0095 vs B0) | **0.8128** | $2.03 |
| **hub-B3** (Opus main, Sonnet researcher and critic, Haiku analyst) | V100 | nothing: 4 gains of +0.0005 to +0.0022, each under +0.005 | 0.8055 (B0 stays) | $1.07 |
| colab-B2-r1 | L4 | flips+brightness+scale, then lr 0.001 | 0.8233 | $1.75 |
| colab-B3 | L4 | U-Net++ | 0.8148 | $1.37 |
| colab-B2-r2 | L4 | flips+brightness+scale, then lr 0.001 | 0.8275 | $2.33 |

The hub runs are the official comparison: same platform as their B0, with low seed noise. On the hub, **B2 beat B0 by about 0.01 IoU** (5× the noise band) **and B3 kept nothing**. The Colab gains look larger, but the L4 B0 itself varies by 0.012, so they are inside its noise.

### 5.3 Robustness of B0 (where it breaks)

B0 seed 0 on the 20 validation fields, with simulated microscope changes. Source: `results/split_v2/robustness_b0.json`, `figures/robustness_b0.png`.

| Change | Effect on martensite IoU (clean 0.803) |
|---|---|
| Contrast ×0.5 to ×2, brightness ±60 grey levels | Small: 0.771–0.806 |
| Defocus blur σ = 2 / 3 / 4 px | 0.789 / 0.732 / 0.569 |
| Magnification ×0.5 / ×2 | 0.752 / 0.723 |
| **Shot noise, 200 / 50 / 20 electrons per pixel** | **0.736 / 0.402 / 0.110**; fraction error −16 pp at 50 e⁻/px |

**Noise is where B0 breaks.** The model recognises martensite by its fine surface texture, and noise wipes that out first, so under noise it calls almost everything ferrite (a one-sided fraction error). Contrast and brightness, the settings an operator changes most, barely matter.

## 6. What the agent runs showed

Andrei read every try's trace, logbook and literature record (`docs/analysis/v1.2-analysis.md`). He then replayed the 8 hub tries with fresh copies of the same model, each given only what the agent saw (the "blind arm"). The findings:

1. **Every try changed exactly one setting (20 of 20).** The propose skill asked for one setting, and the critic treated more as an attribution problem. That is good science, but with 4 tries and a threshold 2.5× the noise, small real gains can never add up. hub-B3 is the example: four real +0.002 effects, all reverted, so the track ended at B0.
2. **All runs circled the same 5 ideas**: U-Net++, focal+dice, lr 0.001, scale augmentation, martensite weight 2. The encoder, postprocessing and lr 1e-4 were never tried. Both hub tracks opened with U-Net++, and both Colab B2 runs opened with scale augmentation.
3. **The choice was made before the research.** In all 8 hub tries, the chosen setting appears in the main agent's thinking before the first literature call. The literature then confirmed it or was ignored. In hub-B2 try 1, the one usable passage spoke against U-Net++, and the agent chose it anyway.
4. **The blind replay reproduced the agent in 5 of 8 tries**, down to the metric and the predicted size. So the choices are what this model does with this prompt, not bad luck, and a better decision needs different input to the agent, not another run.
5. **Training time was invisible.** U-Net++ trained only 148 epochs against B0's 265 in the same 8 minutes (83 vs 185 on the L4). Every U-Net++ card named "fewer epochs" as a risk, but no role saw the number. crop 256 was a candidate in 3 hub tries and never chosen, because the agent couldn't tell how many steps it would buy.
6. **An interaction nobody could predict:** focal+dice and lr 0.001 each helped alone, but together IoU fell by about 0.02 (hub-B2 try 3, colab-B2-r2 try 4). That is 10× the hub noise band, and only a combined try could reveal it.
7. **Some tries could not have been kept even if right.** hub-B2 try 4 predicted +0.004, under the +0.005 threshold, and the critic passed it. hub-B3 try 4: the critic refused the only combination proposed in all 20 tries (U-Net++ + lr 0.001), and the agent then ran a change it wrote it didn't expect to beat B0.
8. **The card's metric and the keep rule disagreed.** Cards could be "confirmed" on recall or boundary error while the keep rule judged IoU, so a confirmed try was reverted (hub-B3 tries 2 and 4).
9. **The analyst steered the next try.** Its "next question" named a setting in 15 of 15 transitions, and the next try used it in 9 of 15. In B3 that analyst was Haiku, the cheapest model.
10. **The research asked the wrong questions.** 20 of 29 queries contained "dual-phase steel". Domain papers don't compare training settings, so 35 reads touched only 15 papers, and 4 of them carried most reads. Method questions without the domain words (for example "budgeted training learning rate fixed time budget") find directly relevant work in one call. The tool's semantic search also hit rate limits (HTTP 429) and silently fell back to keywords.
11. **Colab verdicts used the hub noise band** (0.002) although the L4 B0 varies by 0.012, so every "confirmed" on Colab was inside noise.
12. **The fraction error decided none of the 20 tries.** IoU alone decided.

## 7. Problems we found in our own agent on 17 Dec, and fixed

Before the official runs, David reviewed the agent's dry runs (`docs/review-17-dec/issues-found.md`):

| Problem | Effect | Fix |
|---|---|---|
| The revise round forgot the evidence: after "revise", the agent restarted with only the critic's complaints | In 5 of 5 cases the resubmitted card lost its citations | Evidence kept through the revise round (#50) |
| The instructions asked only for supporting passages | **0 of 4 tries cited a paper** | Passages for and against; after the fix, 6 of 12 Colab tries cited a verified passage |
| Quotes scored against a setting the try didn't change; old citations rescored | Wrong evidence scores | Only quotes about the changed setting, only the card that ran |
| Rejected cards lost; no record of what each role said | Couldn't explain the behaviour | All rejected cards kept; one trace file per run |
| The literature tool ran out of OpenAlex credits without stopping the run | A run with no full-text reads | Budget check (`python -m mh3.literature budget`); fallback to arXiv |
| Four small hints in what the agent reads (a Zenodo record number, reference scores, class balance, error locations) | Possible nudges | Leakage review (`docs/review-17-dec/leakage-review.md`); the dataset paper stays hidden |

## 8. What we changed, why, and where

### 8.1 Versions

| Version | Commit | What it is |
|---|---|---|
| v1.2.0 | `27d829f` | Loop v1 with the 17 Dec fixes. The Colab L4 runs |
| v1.2.1 | `3923a17` | v1.2.0 plus two logging fixes. **The official hub V100 runs** |
| v1.3 | `9adde92` | Skills, briefing and state text only (section 8.2) |
| v3.0.0 | draft PR #57 | A new loop and new information for the agent (section 8.3). **Not run on a GPU yet** |

Leakage rule for every change: agent-facing text never names a setting value as good or bad and never carries a result the agent didn't produce itself. The focal × lr interaction, for example, is not told to the agent.

### 8.2 Harness v1.3 (`docs/harness-v1.3.md`)

| Change | Why (finding) |
|---|---|
| Propose skill: one setting **or** several, each with its own reason; no repeat of a reverted change without a new reason; look at the whole menu | Findings 1, 2 |
| Critic: several changes are fine if each has a reason; send back a try whose predicted gain can't pass the threshold | Findings 1, 7 |
| State text shows the keep threshold, the settings never tried, and the **epochs of every try**; the briefing gives B0's epochs | Findings 2, 5 |
| Analyst compares epochs with the reference before blaming a setting | Finding 5 |

### 8.3 Harness v3.0.0 (`docs/harness-v3.md`, `docs/analysis/proposed-changes.md`)

| Change | Why (finding) | Where |
|---|---|---|
| **Loop v2:** one main agent per track with memory; researcher, analyst and critic as sub-agent tools; context cleared between tries | Agent restarted from scratch each try, repeated queries (findings 3, 10) | `src/mh3/agent/loop_v2.py`, `memory.py` |
| **Research phase before try 1** (12 literature calls, the same for B2 and B3), and the research brief kept for the whole track | The agent never studied the topic before choosing (finding 3); the 4 calls per try stay | Task 6 of the v3 plan |
| Research skill separates **method questions** (searched without domain words) from **error and physics questions**; questions come from observed errors, not from a setting | Finding 10 | `skills/research.md` |
| Literature tool: results sections ranked first, retry after HTTP 429, and a notice when the search falls back | Finding 10 | `src/mh3/literature/` |
| **Epochs, training curve and expected epochs** shown before each try; the briefing says what each menu option does | Findings 2, 5; 4 of 8 blind cards asked what an option does | `loop_v2.py`, `briefing.md` |
| The analyst sees the **worst fields' error maps** and per-field image facts, and asks about the error, not a setting | Findings 9; the mechanisms rested on priors | Task 8 |
| **2–3 cards per try, the critic picks one**; one revise round, then the critic must pick | Findings 2, 4 (one idea per try meant the default idea) | Task 10 |
| Cards predict **martensite IoU gain**, name possible interactions, cite every passage; ideas outside the menu are logged | Findings 6, 7, 8 | `card.py` (`CardV3`) |
| **B0 reference and noise band from the run's own platform** (a run without a GPU is refused) | Finding 11; the platform differences in section 5.1 | Task 2 |
| B3: the main agent chooses each sub-agent's model from its call history | B3's routing never touched the choosing role (finding 3) | `models.py`, `skills/model-choice.md` |
| Cost logged per step; version registered | The proposal asks for LLM resource use | `harness/registry/` |

Verification: 314 tests pass on the final code (110 before this work). The v3 build report, with every deviation from the plan and the open risks, is `docs/superpowers/reports/2026-12-18-harness-v3-report.md`.

**Needs a team word:** the 12-call research phase goes beyond the "4 calls per try" decision. It is the same for B2 and B3, so the comparison stays fair (R9).

## 9. Where the harness can still improve

**Measured, not yet acted on (outside the team rules, for the team to decide):**
- **Confirmation seeds.** A kept change should get 1–2 extra seeds before it becomes the reference. The B2 +0.0095 rests on one seed.
- **Keep threshold from the platform's noise.** +0.005 is 2.5× the V100 band but about one A100 or L4 seed sd. Set it from the platform's B0 band, or run everything on one GPU.
- **A "rerun" try:** let the agent spend a try on a new seed of the current best (2 blind cards asked for it).
- **A code-chosen opening for try 1**, the same for the B2/B3 pair: identical first prompts gave identical first tries (finding 2).
- **Bundled menu options:** `flips+brightness+scale` can't test scale alone; a `flips+scale` option would.
- **A wider action space.** The proposal allows any architecture, and the agents logged ideas outside the menu. v3 records them as evidence of what the menu limit costs.
- **Noise robustness.** The physics points at training with simulated shot noise (section 5.3), which the menu doesn't offer today.

**Open risks in v3** (build report §7): a dead network slows the research phase; sub-agent prompts name the track (one token differs between B2 and B3); a crash mid-try refills the literature budget. Quotes are checked for exact wording, not for relevance: a second model graded 20 quotes as 10 relevant, 2 weak and 8 stretched.

**Observability:** our own tracer (`src/mh3/agent/trace.py` → `events.jsonl`) covered only the hub runs; the Colab runs have no trace. A standard tool (Arize Phoenix locally, or Langfuse) behind an off-by-default switch would trace every run the same way without changing the agent (backlog item 10, `docs/backlog/harness-components.md`).

## 10. Limitations

- No B1 track, so no researcher-led comparison.
- The agents change only a fixed settings menu.
- One run per agent track, one seed per try. Differences inside the B0 seed range are not evidence.
- The validation split is our reconstruction (the official prepared subset was not public).
- Three GPU platforms give different B0 values. Compare only within a platform.
- v3 has not run on a GPU yet. Its effect is a prediction until it does.

## 11. Still pending for the hand-in

- B2 and B3 runs with v3 on the same platform as their B0, and the speed table (`docs/harness-v3.md` §2).
- **The one-time test scoring on the 7 test images** (`scripts/final_test.py`, then `scripts/make_results.py`). Until then, every number here is on the validation set.
- Weights of the best agent configuration as a GitHub Release (`scripts/package_weights.py`).
- Summary, video and form: drafts in `docs/summary/summary-draft.md`, `docs/handin-summary.md`, `docs/video-script.md`; every value in `docs/submission-data.md`.

## 12. Where everything is

| What | Path |
|---|---|
| Every result and open item, for the write-up | `docs/submission-data.md` |
| Analysis of the 20 v1.2 tries, blind replay, research | `docs/analysis/v1.2-analysis.md`, `docs/analysis/replay/` |
| Proposed changes and the final v3 decision list | `docs/analysis/proposed-changes.md` |
| Harness v1.3 / v3.0.0 | `docs/harness-v1.3.md`, `docs/harness-v3.md` |
| v3 build report, deviations, open risks | `docs/superpowers/reports/2026-12-18-harness-v3-report.md` |
| Our agent review of 17 Dec, leakage review, Colab results | `docs/review-17-dec/` |
| Run registry and dashboard | `harness/registry/`, `harness/index.html` |
| B0 results, robustness | `results/split_v2/`, `results/colab_a100/`, `figures/` |
| Plan, official rules, judging | `docs/plan-1.21.md`, `docs/submission-and-judging.md` |
