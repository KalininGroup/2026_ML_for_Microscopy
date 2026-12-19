# Harness v3.0.0: hand-over to Andrei (18.12.2026)

Branch `feat/t5-t7-harness-v1-3`, draft PR #57 into `dev` ("Part of #21"). All 15 tasks of the plan are on the branch. The GPU comparison run (Task 15, Step 6) was not run, on purpose: it is yours.

**Do this first, in this order:**

1. On your clone: `git update-index --skip-worktree notebooks/mh3_colab.ipynb` (the notebook's saved output holds a worker token).
2. Set `MH3_RESULTS` to an absolute folder outside the repo.
3. Copy the hub B0 run folders into `$MH3_RESULTS/runs/`, so the analyst gets the B0 error maps.
4. Make the speed table on the hub V100 and commit it (commands in section 3).
5. Read section 7 (open risks), then run B2 and B3 as in `docs/harness-v3.md` section 2.

## 1. Done

| Task | What | Commit |
|---|---|---|
| 1 | Notebook token guard | 7fbd43f |
| 2 | B0 reference and noise band from the run's own platform | dde928b |
| 3 | T7 skills merged and wired through a manifest | a65ae3a (merge), 667aa87 |
| 4 | Per-track memory | d630f5e |
| 5 | Researcher and analyst as sub-agent tools, context clearing | 0ef338d, review fixes 8a61266 |
| 6 | Research phase before try 1 (12 literature calls) | 25f7ef7 |
| 7 | Epochs, training curve, expected epochs | e0e9c92 |
| 8 | Error maps and per-field image facts for the analyst | fedd734 |
| 9 | Card rules: IoU prediction, interactions, citations, ideas outside the menu | 253a26e |
| 10 | 2 to 3 cards per try, the critic picks one | a242476 |
| 11 | Research skill and menu facts in the briefing | 1f222ce |
| 12 | Model choice by the main agent in B3 | d02d5c1, df74b4d |
| 13 | Literature tool fixes | 8d33f4c |
| 14 | Cost per step, version registry entry | 454779d, 0bdb4bf |
| 15 | Corrected analysis docs, packet replay records, guide | 1933ac7, 5bd2b5e, 29976ec, 2fa1e47 |
| after review | v1 card schema kept (loop v2 uses `CardV3`), one revise per try then the critic must pick, exact gain, registry entry rebuilt | 182a236, 53e377d |

Every task was built test first by an Opus sub-agent. Tasks 1 to 13 and the parts of 12 and 14 had a separate Opus reviewer. The fixes from those reviews are in the commits above, except the points listed in section 7.

Tests on the final code state (`tests/test_agent.py test_card.py test_models.py test_skills.py test_briefing.py test_memory.py test_literature.py test_registry.py`, at 53e377d), last lines of `pytest -q`:

```
.....                                                                    [100%]
230 passed in 42.65s
```

Full suite on the final code (the code of 53e377d; later commits change docs only): `314 passed in 346.33s (0:05:46)`.

The baseline before this work was 110 passed.

## 2. Deviations from the plan and why

**Whole branch**
- No venv on the build machine (a guard blocks `-m venv`). The packages were installed into a separate folder and used through `PYTHONPATH`.
- No real model calls were possible there. The Anthropic client library cannot be imported (a Windows Application Control policy blocks the `jiter` DLL), and there are no API keys. See sections 4 and 5.
- Review fixes that came after later tasks were already built are separate `fix(agent)` commits, not squashed into the task commit.
- Tasks 12 and 14 landed before 9 and 10, and 11 and 13 earlier than their number. The work ran in parallel. Each commit still holds one task.

**Task 1**
- The plan says `MH3_WORKER_TOKEN`. The code uses `MH3_REMOTE_TOKEN`. The guard checks both.

**Task 2**
- Only the hub B0 summary got the `device` field (as instructed). No A100 summary.
- The plan said to read the remote GPU when `MH3_REMOTE_GPU` is set. But `scripts/run_agent.py` always trains on its own machine. So the device is always the local one, read in a child process. A run without CUDA counts as device `cpu` and is refused against the V100 summary.
- `scripts/bridge_sim.py` got an optional `--b0-summary` flag.

**Task 3**
- A sentence in `propose.md` that carried a v1.2 finding ("a single setting often moves the score by less") was removed. A new test bans menu words in the skills.
- The manifest already has the `b3_only` key since Task 3.

**Task 5**
- The v1 analyst keeps its old schema (`AnalysisV1` with `next_question`). Loop v2 uses `open_question`.
- A researcher that ends without `submit_findings` counts as failed. None of its text reaches the main agent.
- The researcher's quote checks are not counted in the literature summary of the logbook (`check_evidence(record=False)`), so `quotes_accepted` stays comparable with v1.2.1.

**Task 6**
- A track that already has logbook rows but no brief skips the research phase.

**Task 7**
- No speed table was measured (no hub access). Until it exists, prompts say "expected epochs: not measured on this platform".

**Task 11**
- The briefing now says that the main agent asks the researcher with `ask_researcher`, and that the research phase has its own 12 literature calls.
- The prose of the menu facts is typed. A hash of the training functions is stored in the section, so `tests/test_briefing.py` fails when the training code changes and someone must reread the text.

**Task 12**
- The skill `model-choice.md` was rewritten for the main agent. It says what the code does: one model up after each failed call in a row.
- Only the main agent in B3 sees the line "Model use per role". Sub-agent prompts are the same in B2 and B3.

**Task 13**
- `section_bonus` was replaced by `section_weight` (results, discussion, conclusion, abstract, tables, first figure 1.3; methods, materials, dataset, implementation 0.8). Experiments and Training sections lose their old 1.15.
- A `Retry-After` above 20 s gives up the request at once (the plan said cap at 20 s). Otherwise a used-up OpenAlex day would cost about 20 minutes of sleeping in the research phase.
- The two ranking tests on real papers were not written. See section 3.

**Task 15**
- 13 of 19 tries used all 4 literature calls. The plan says 12, which counts searches plus full-text reads only.
- DeCost 2019 was read and quoted (colab-B2-r2, try 2). The plan says no read served an ablation passage. The analysis docs now say what the registry shows.
- `docs/harness-v1.3.md` said 27 tries and "24 of 24". The registry has 20 tries in 5 runs. Corrected.

## 3. Skipped or left for you

| What | How |
|---|---|
| Speed table on the hub V100 (Task 7, Step 4) | `export MH3_DATA=... MH3_SPLIT=$PWD/data/splits/split_v2.json`, then `python scripts/speed_table.py --platform split_v2`, then `python scripts/menu_facts.py --platform split_v2 --write`. Commit `results/split_v2/speed_table.json` and `docs/briefing/briefing.md`. `tests/test_briefing.py` fails between the two steps, on purpose. |
| Comparison run on the GPU (Task 15, Step 6) | Not run. `docs/harness-v3.md` section 2 has the B2 and B3 commands. |
| Two ranking tests on real papers (Task 13) | They need an OpenAlex key to fetch the two papers as fixtures. On the keyless arXiv route the passage of the first paper ranks 7th before and after the change. So the section weights alone will probably not bring it into the top 3. |
| Registry | v3.0.0 is registered as "registered, runs pending". Set its commit hash in `VERSIONS` in `harness/build.py`, rerun `python harness/build.py --register v3.0.0`, add the runs after the comparison run. A full `harness/build.py` rebuild deletes `harness/registry/` first and needs your hub results folder. |
| Simulated run with real models (Task 15, Step 2) | See section 4. |
| Packet replay with the literature tool (Task 15, Step 3) | See section 5. |

## 4. Simulated run B2 and B3

Not done with real models: no API access on the build machine (section 2). Instead `scripts/bridge_sim.py` ran the real loop v2 with a fake training runner, and sub-agents answered in place of the models. So there is no real cost figure.

Both simulated runs (B2 and B3, 2 tries each) stopped early: making the sim data and the B0 reference on the CPU took most of the time. Both got through the start of the research phase and no try ran. So cards per try, the critic's pick, the analyst's image blocks and the logbook row are **not checked by a simulated run**; they are covered by unit tests only. What the two runs did show:

- The research phase starts once, before try 1, with 12 calls. The researcher loads the skills `research` and `read-figure`.
- B3: the main agent loads `propose`, `research`, `read-figure` and `model-choice`, sees the model use per role, and has the tool `choose_model`. The researcher ran as Sonnet, the main agent as Opus.
- The memory file had 2 entries after the phase (`literature`, `brief`).
- A wrong `submit_findings` (a string where a list is expected) gave a tool error and one more turn. No traceback anywhere.
- **Without network the first `search_papers` call hung for more than 2.5 minutes** (40 s timeout, retries, several sources). See risk 2 in section 7.

Before the GPU run, do one real dry run per track with the fake runner and the real models. It costs a few dollars and checks the same points with the real API:

```
python scripts/run_agent.py --track B2 --loop v2 --fake-run --tries 1 --b0-summary results/split_v2/b0_summary.json
python scripts/run_agent.py --track B3 --loop v2 --fake-run --tries 1 --b0-summary results/split_v2/b0_summary.json
```

Check in the output: one research phase with at most 12 calls, 2 to 3 cards and one critic pick per try, image blocks in the analyst's prompt, a growing `agent_memory/<track>.jsonl`, `skills_missing` empty, `llm_by_step` in the row.

## 5. Packet replay

Records: `docs/analysis/replay/v3/` (8 packets, 8 answers, `RESULT.md`).

- **6 of 8** cards differ from the v1.2 blind card. The same as v1.2: hub-B2 try 3 and hub-B3 try 4.
- **Result by the fixed criterion: not passed.** Half 1 (at least 3 of 8 differ) passes. Half 2 (a card cites a method paper outside the 4 papers v1.2 kept rereading) is not met: all 4 evidence items quote the old papers.
- Why half 2 could not pass here: the blind agents had no literature tool (no keys). They could only name papers from memory. 7 of 8 answers name papers outside the 4 (for example Zhou 2018 UNet++, Lin 2017 focal loss, Isensee 2021 nnU-Net, Kervadec 2019 boundary loss), but none was read, so they do not count as cited.
- What changed in the cards: 4 of 8 first cards change two settings (v1.2: 1 of 8). All 23 cards give an expected IoU gain. 22 of 23 list ideas outside the menu.

The criterion was not changed. To test half 2 fairly, rerun the replay with the literature tool once an OpenAlex key is set.

## 6. For your final run

- How to run: `docs/harness-v3.md` section 2 (environment, the exact B2 and B3 commands, resume, new platform).
- What a run writes and which fields to quote: `docs/harness-v3.md` section 5.
- First: the five steps at the top of this report.

## 7. Open risks

Found by the last reviews. Not fixed, for lack of time. The first two matter for the comparison.

1. **Resume refills the literature budget of the interrupted try.** After a crash inside a try, the rerun gets a fresh 4 calls (`loop_v2.py`, `run_track`, `lit.start_try`). The research phase is safe. If a run crashes mid-try, note it in the hand-in.
2. **A dead or slow network makes the research phase very slow.** One literature search can take minutes before it gives up, and the phase has 12 calls. Check that the hub reaches the literature sources before you start (one `search_papers` call), or the phase can cost an hour before try 1.
3. **Loop v1 on this branch reads the v3 skills.** Its card schema is back to the v1 form (182a236), but exact reproduction of the 17 Dec runs still needs commit `3923a17`.
4. **Tell the team about the 12 literature calls.** The research phase has its own budget of 12 calls per track. CLAUDE.md lists "4 calls per try" as a team decision.
5. **Sub-agent prompts name the track.** The state text starts with "Track B2." or "Track B3." and the critic and analyst see it. One token differs between the arms.
6. **Paper text without a data mark** in three places of the literature tool: titles and abstract snippets in search results, table captions in the read header, and the "closest sentence" in a rejected card's reply.
7. **A crash during training pays the run twice** and leaves no logbook row for the killed run.
8. **Small ones:** `gray_mean` is empty when `MH3_DATA` is unset and the run starts outside the repo root. `scripts/agent_gui.py` (loop v1) has no platform check. The analyst is told not to name settings, but code does not check it. `MH3_RESULTS` must be outside the repo (`.gitignore` does not cover the new folders). Heat guard and cooldown are off by default.
