# Harness v3.0.0: how to run it, what it writes, how to change it

**Status:** built on `feat/t5-t7-harness-v1-3`, 18 Dec. Not run on the GPU yet. This page is for Andrei (runs on the hub V100 and hands in) and the team. Plan: [docs/superpowers/plans/2026-12-18-harness-v3.md](superpowers/plans/2026-12-18-harness-v3.md).

Words used here: the **harness** is our code around the LLMs (loop, roles, judge, logbook). A **track** is one agent condition (B2 or B3). A **try** is one training run of a track. A **role** is one LLM job (main agent, researcher, analyst, critic). A **card** is the agent's written proposal for one try (changes, hypothesis, expected gain, evidence). `<R>` means your results folder, the value of `MH3_RESULTS`.

## 1. Which harness to use

**Use v3.0.0.** It is loop v2: `--loop v2`, code in `src/mh3/agent/loop_v2.py`.

**v1.x** (`src/mh3/agent/loop.py`, `--loop v1`) is kept only to reproduce the 17 Dec hub runs (v1.2.1). On this branch the v1 loop reads the v3 skill texts, so it is no longer v1.2.1. An exact reproduction needs commit `3923a17` (branch `run/final-17-dec`); the prompts of those runs are stored in `harness/registry/versions/v1.2.1/prompts/`.

What changed from v1.2.1, one line per decision letter (the plan's "Decisions"; the same list will be in `harness/changes-v3.0.0.json` once the registry part of Task 14 lands):

| Letter | Change | Main file |
|---|---|---|
| A0 | The T7 skills are merged and wired through a manifest that code checks before every run | `src/mh3/agent/skills/manifest.json` |
| A1 | Loop v2 is the base: one main agent session per track, a memory file per track, old paper text cleared from the main session | `src/mh3/agent/loop_v2.py`, `src/mh3/agent/memory.py` |
| A2 | Researcher, analyst and critic are sub-agents the main agent calls through tools | `src/mh3/agent/loop_v2.py` |
| A3 | On-demand skills are pushed by code when their trigger holds after a run | `src/mh3/agent/skills_wiring.py` |
| B1 | The B0 reference and noise band come from a B0 summary of the run's own GPU; another GPU is refused | `scripts/run_agent.py` |
| B2 | The comparison run keeps the v1.2 conditions: hub V100, seed 0, 4 tries, 8 minutes per try | `scripts/run_agent.py` |
| B3 | B2 and B3 get identical changes; only the model per role differs | `src/mh3/agent/models.py` |
| C1 | Every run shows its epochs and training curve; before a run code states the expected epochs in 8 minutes | `src/mh3/agent/training_facts.py`, `scripts/speed_table.py` |
| C2 | The analyst sees the error maps of the worst fields (run and B0) as images, plus per-field image facts | `src/mh3/agent/field_facts.py` |
| C3 | The briefing states what each menu option does (generated from code, no effect named) | `scripts/menu_facts.py`, `docs/briefing/briefing.md` |
| C4 | The state shows each run's predicted IoU gain next to its actual gain | `src/mh3/agent/loop_v2.py` |
| C5 | The exact keep rule, as numbers, is in the state and in the critic's prompt | `src/mh3/agent/card.py`, `src/mh3/agent/skills/critic.md` |
| D1 | A research phase before try 1 with its own 12 literature calls writes a brief to memory | `src/mh3/agent/loop_v2.py`, `src/mh3/literature/session.py` |
| D2 | The research skill asks method questions and error questions, starts broad, reads tables | `src/mh3/agent/skills/research.md` |
| D3 | Literature notes go to memory, so queries and papers are not repeated | `src/mh3/agent/memory.py` |
| D4 | Research questions start from observed errors (`ask_researcher` has a kind: method or error) | `src/mh3/agent/loop_v2.py` |
| D5 | Literature tool fixes: results sections ranked first, retry after HTTP 429, keyword fallback announced, lost table marks noted, arXiv at full weight | `src/mh3/literature/passages.py`, `net.py`, `session.py`, `settings.py` |
| E1 | The main agent drafts 2 to 3 cards per try; code checks each; the critic picks one to run | `src/mh3/agent/card.py` |
| E2 | A card may change several settings when each has a reason; code asks for an interactions note | `src/mh3/agent/card.py` |
| E3 | Every card predicts its martensite IoU gain; a card below the keep threshold goes back without a run | `src/mh3/agent/card.py` |
| E4 | The analyst reports errors, not settings (`open_question` names no setting) | `src/mh3/agent/card.py`, `src/mh3/agent/skills/analyse.md` |
| E5 | Code rejects a card that uses a passage id it does not cite in its evidence | `src/mh3/agent/card.py` |
| E6 | Ideas outside the menu are logged on the card, in the logbook row and in memory | `src/mh3/agent/card.py`, `src/mh3/agent/memory.py` |
| F1 | In B3 the main agent chooses the researcher, analyst and critic model (`choose_model`) | `src/mh3/agent/models.py` |
| G1 | Tests for every change; the full suite passes before any GPU run | `tests/` |
| G2 | Verified without the GPU: simulated run of both tracks, replay of the 8 v1.2 packets | `docs/analysis/replay/v3/` |
| G3 | LLM cost of every try is logged per step | `src/mh3/agent/models.py` |
| G4 | v3.0.0 is recorded in the version registry before its first run (status: registered, runs pending) | `harness/build.py`, `harness/registry/versions/v3.0.0/` |
| H1 | The Colab notebook with the worker token cannot be staged; a test checks the committed notebook | `tests/test_repo_hygiene.py` |
| H3 | Corrections to the v1.2 docs and analysis | `docs/analysis/v1.2-analysis.md`, `docs/harness-v1.3.md` |

There is no H2 in the plan.

## 2. How to run it

### 2.1 Before the first run (once per clone)

1. Set up the hub with `bash scripts/setup_hub.sh` (see [README.md](../README.md)). It builds the data in `~/mh3data`.
2. Keys: put `ANTHROPIC_API_KEY`, `OPENALEX_API_KEY` and `SPRINGER_OPENACCESS_KEY` in `~/.mh3.env` (one `KEY=value` per line). `MH3_ENV_FILE` points at it. The code reads the file and never prints a key. **Never commit a key**, and never put the file inside the repo.
3. Run `git update-index --skip-worktree notebooks/mh3_colab.ipynb` (per clone; see section 7).
4. Check that `results/split_v2/speed_table.json` exists. If not, make it first (section 2.5).
5. Copy the three hub B0 run folders (`B0-20261216-234517-aac645`, `B0-20261216-235327-66bffa`, `B0-20261217-000136-51717b`, listed in `results/split_v2/b0_summary.json` under `run_ids`) from the hub results folder where B0 was trained into `$MH3_RESULTS/runs/`. The analyst reads B0's error maps from `<R>/runs/<first B0 run id>/error_maps_val/`. Without them it sees only the run's own maps, and its prompt says the B0 maps are missing. The copies in the repo have no error maps.

### 2.2 Environment variables

| Variable | Value on the hub | Why |
|---|---|---|
| `MH3_ENV_FILE` | `~/.mh3.env` | API keys |
| `MH3_DATA` | `~/mh3data` | data root (`processed/images`, `processed/masks`) |
| `MH3_SPLIT` | `$PWD/data/splits/split_v2.json` | the split; the test split is never read by the agent |
| `MH3_RESULTS` | an absolute path outside the repo, e.g. `~/results-v3` | see below |

**Set `MH3_RESULTS` to an absolute path outside the repo.** Two reasons. (1) Without it, the defaults disagree: the training runner writes to `<repo>/results`, while the logbook, memory, literature records and traces go to `results` relative to the folder you start from. (2) `.gitignore` covers only `results/runs/*/weights.pt`, `pred_val/` and `error_maps_val/`. Logbooks, traces, literature records, `agent_memory/` and weights in a sub-folder such as `results/split_v2/runs/` are not ignored and could be committed by mistake.

### 2.3 The commands (hub V100, from the repo root)

```bash
cd ~/microscopy-hackathon-3
export MH3_ENV_FILE=~/.mh3.env MH3_DATA=~/mh3data MH3_SPLIT=$PWD/data/splits/split_v2.json MH3_RESULTS=~/results-v3

# B2 (one model for every role)
python scripts/run_agent.py --track B2 --loop v2 --b0-summary results/split_v2/b0_summary.json \
    --tries 4 --lit-calls 4 --b2-model claude-opus-5-5 --cooldown 0 --max-gpu-c 0

# B3 (a model per role), after B2 has finished: one GPU job at a time
python scripts/run_agent.py --track B3 --loop v2 --b0-summary results/split_v2/b0_summary.json \
    --tries 4 --lit-calls 4 --cooldown 0 --max-gpu-c 0
```

To run both in the background with one log file:

```bash
nohup sh -c 'python scripts/run_agent.py --track B2 --loop v2 --b0-summary results/split_v2/b0_summary.json --tries 4 --lit-calls 4 --b2-model claude-opus-5-5 --cooldown 0 --max-gpu-c 0; python scripts/run_agent.py --track B3 --loop v2 --b0-summary results/split_v2/b0_summary.json --tries 4 --lit-calls 4 --cooldown 0 --max-gpu-c 0' > ~/agents-v3.log 2>&1 &
```

Then check each track: `python scripts/check_track.py --track B2 --results-dir ~/results-v3` (same for B3). It exits with 1 when a gate fails.

What the flags mean (`python scripts/run_agent.py --help`):

| Flag | Value | Meaning |
|---|---|---|
| `--track` | `B2` or `B3` | which track |
| `--loop` | `v2` | v3.0.0; `v2` is also the default, written out so the log shows it |
| `--b0-summary` | `results/split_v2/b0_summary.json` | required. The B0 summary of the GPU this run trains on. Its mean is the reference, its std the noise band. The speed table is read from the same folder |
| `--tries` | `4` | team decision; also the default |
| `--lit-calls` | `4` | literature calls per try (team decision; also the default). The research phase has its own 12 |
| `--b2-model` | `claude-opus-5-5` | the single B2 model (also the default). B3 has no model flag: its models are fixed in `src/mh3/agent/models.py` |
| `--cooldown` | `0` | seconds of pause between two training runs; 0 = off (default) |
| `--max-gpu-c` | `0` | heat guard: GPU temperature limit in °C; 0 = off (default) |
| `--results-dir` | not set | overrides `MH3_RESULTS`; leave it out and set `MH3_RESULTS` |
| `--fake-run` | not set | fake scores, no GPU; needs `--results-dir` (a dry run of the LLM side) |
| `--no-literature`, `--skills-dir` | not set | literature off; another skills folder |

There is **no seed flag**: the loop trains every try with seed 0 (`loop_v2.py`). The 8 minutes of training are `budget_s` 480 in `src/mh3/config.py`; a run over 900 s (`timeout_s` in `src/mh3/runner.py`) fails and counts as a try.

**Cooldown and heat guard.** With `--cooldown S`, the loop waits until S seconds have passed since the last run ended. With `--max-gpu-c L`, the loop waits before a run until the GPU is below L °C, and pauses the training process while the GPU is at L or above. A pause uses up the 8-minute budget, so it changes the compute conditions. The 17 Dec v1.2.1 runs had neither, so both are 0 above to keep the conditions the same (R9: "same ... compute conditions"). Both only work in loop v2.

**Remote worker.** `scripts/run_agent.py` always trains on the local GPU of the machine it runs on. It never uses the remote worker (`MH3_REMOTE_GPU`). Only `scripts/agent_gui.py` uses the remote worker, and it runs loop v1 only.

**Platform check.** Before the first try, `run_agent.py` reads the local GPU name and compares it with the summary's `device`. A different GPU stops the run with "B0 summary is from <a>, this run trains on <b>: make a B0 on this platform first". A summary without `device` prints "B0 summary has no device: platform not checked" and goes on.

### 2.4 Resume after a crash

Run **the same command again**, with the same `MH3_RESULTS`. The loop continues with the next try.

What is kept:
- **Logbook rows.** A row is written only after its training returns. So a crash in the middle of a try repeats that try. Its run folder stays in `<R>/runs/` without a row, and the LLM cost of the crashed try is in no row.
- **The memory file** `<R>/agent_memory/<track>.jsonl` (notes, analyses, decisions). It goes into the new main agent session.
- **The research phase is not repeated** when memory has a brief. A crash inside the phase gives the rerun only the phase calls that are left.

The limit: the passage texts the researcher read are cached per machine in `~/.cache/mh3_literature/served/<track>.jsonl` (folder set by `MH3_LITERATURE_CACHE`). Code checks every quote of a card against this cache. **Resume on the same machine**; on another machine the agent cannot cite passages read before the crash.

### 2.5 A new platform: B0 summary and speed table

Every GPU needs its own B0 summary and speed table, because training speed and the B0 score depend on the GPU. `<platform>` is a folder name under `results/`. The hub V100 uses `split_v2` (both files already sit in `results/split_v2/` once the speed table is made).

**B0 summary** (3 runs of about 10 minutes each):

```bash
export MH3_DATA=~/mh3data MH3_SPLIT=$PWD/data/splits/split_v2.json MH3_RESULTS=~/results-<platform>
python scripts/run_experiment.py --track B0 --seed 0
python scripts/run_experiment.py --track B0 --seed 1
python scripts/run_experiment.py --track B0 --seed 2
python scripts/summarize_track.py --track B0 --out results/<platform>/b0_summary.json
```

Without `--out`, the summary goes to `$MH3_RESULTS/b0_summary.json`. The summary records the GPU as `device`; the platform check refuses an agent run whose GPU differs from it.

**Speed table** (epochs each architecture, encoder and crop reach in 8 minutes; 18 combinations of 60 s each, about 25 to 30 minutes):

```bash
export MH3_DATA=~/mh3data MH3_SPLIT=$PWD/data/splits/split_v2.json
python scripts/speed_table.py --platform split_v2          # writes results/split_v2/speed_table.json
python scripts/menu_facts.py --platform split_v2 --write   # rewrites "What each option does" in docs/briefing/briefing.md
git add results/split_v2/speed_table.json docs/briefing/briefing.md
git commit -m "chore(agent): measure the speed table on the hub V100"
```

At the end, `speed_table.py` prints the `menu_facts.py` command to run next. `speed_table.py --dry-run` lists the combinations and trains nothing; `--only` remeasures single combinations. **`tests/test_briefing.py` fails after the speed table is made until `menu_facts.py --write` is rerun.** This is on purpose: the briefing must state the epochs of the table the agent will use. Without a speed table the agent is told "expected epochs: not measured on this platform" and the run goes on.

## 3. How it works

1. **Start.** Code checks the platform and the skill manifest, reads the logbook and the memory file.
2. **Research phase** (once per track, before try 1). The researcher gets a fixed question and its own budget of 12 literature calls. It writes a brief (claims with passage ids, open questions, failed calls) to memory.
3. **Per try**, inside one main agent session that lasts the whole track:
   1. The main agent reads the state (best configuration, scores, runs so far, epochs and curves, keep rule, memory). It may call `ask_researcher` (4 literature calls per try) and `inspect_errors`.
   2. The main agent proposes 2 to 3 cards with `run_experiment`.
   3. Code checks every card: only menu settings, not run before, quotes verbatim from served passages, expected gain at or above the keep threshold, interactions note when several settings change, every passage id cited. A failing card is dropped; when none is left, the call is rejected and no run is used. Code also states the expected epochs in 8 minutes.
   4. The critic ranks the remaining cards and picks one (`go`), or sends them back once (`revise`). A failed critic is never an approval: no run.
   5. Training: 8 minutes on the local GPU, seed 0. Code scores it, applies the keep rule, gives the verdict on the prediction and writes the logbook row and a `decision` to memory.
   6. The main agent calls `analyse_run`. The analyst reads the scores, the per-field facts and the error maps of the worst fields as images, and returns observations, candidate causes and an open question that names no setting.
4. **End.** After 4 tries, or when the main agent calls `finish`.

Which role does what:

| Role | Step | Tools |
|---|---|---|
| main | plans, proposes cards, decides | `ask_researcher`, `run_experiment`, `analyse_run`, `show_state`, `inspect_errors`, `finish`; in B3 also `choose_model` |
| researcher | research phase, literature questions | `search_papers`, `read_paper` (Nick's tool), submits findings |
| critic | checks the cards' method, picks one | submits a review |
| analyst | reads a finished run's errors | submits an analysis |

**Models** (`src/mh3/agent/models.py`):

| Role | B2 | B3 (start) | Effort |
|---|---|---|---|
| main | `claude-opus-5-5` | `claude-opus-5-5` | medium |
| researcher | `claude-opus-5-5` | `claude-sonnet-5-5` | low |
| critic | `claude-opus-5-5` | `claude-sonnet-5-5` | low |
| analyst | `claude-opus-5-5` | `claude-haiku-5-5` | low |

How B3 changes models:
- **Code:** after a failed call of a role (model error, no answer, call limit), the next call of that role uses the next model up the ladder Haiku, Sonnet, Opus. A success resets the role to its start model.
- **Main agent:** it can call `choose_model(role, model, reason)` for the researcher, analyst or critic. It decides from each role's call history (calls, errors, tokens, seconds, cost, rejected cards, calls used of the limit), never from scores. The main agent keeps its own model for the whole track. Every choice is logged with its reason in `model_choices`.
- B2 has no `choose_model` tool and no model-choice skill.

## 4. Where is what

| Component | File |
|---|---|
| Loop v3 (v2 loop) | `src/mh3/agent/loop_v2.py` (`AgentLoopV2`; limits `MAIN_CALLS`, `SUB_CALLS`, `RESEARCH_PHASE_CALLS`) |
| Loop v1 (17 Dec only) | `src/mh3/agent/loop.py` (also holds `TRIES`, `b0_device`, `check_platform`, `noise_band`) |
| Start script | `scripts/run_agent.py` |
| Roles and sub-agent tools | `src/mh3/agent/loop_v2.py` (`_tools`, `_research`, `_analyse`, `_critique`, `research_phase`) |
| Card, checks, critic review | `src/mh3/agent/card.py` (`HypothesisCard` for loop v1, `CardV3` for loop v2, `CardSet`, `CardReview`, `card_rule_problems`, `keep_rule_line`) |
| Keep rule and verdict | `src/mh3/config.py` (`keep_change`, `KEEP_MIN_IOU_GAIN`, `KEEP_MAX_FRAC_MAE_WORSE_PP`); `verdict` in `src/mh3/agent/card.py` |
| Memory | `src/mh3/agent/memory.py` (`TrackMemory`) |
| Skills | `src/mh3/agent/skills/*.md`, `manifest.json`, `README.md`; wiring `src/mh3/agent/skills_wiring.py` |
| Briefing and menu facts | `docs/briefing/briefing.md`, `scripts/menu_facts.py` |
| Training facts | `src/mh3/agent/training_facts.py`, `scripts/speed_table.py`, `results/<platform>/speed_table.json` |
| Field facts and error maps | `src/mh3/agent/field_facts.py`; maps written by `src/mh3/runner.py` |
| Router, model choice, cost meter | `src/mh3/agent/models.py` (`Router`, `UsageMeter`, `B3_DEFAULTS`, `PRICES`, `LADDER`, `EFFORT`) |
| Literature tool | `src/mh3/literature/` (`session.py`, `passages.py`, `net.py`, `settings.py`, `sources.py`) |
| Trace | `src/mh3/agent/trace.py` |
| Version registry | `harness/build.py` (`--register VERSION`), `harness/registry/`, `harness/registry/versions/v3.0.0/`, `harness/changes-v3.0.0.json` (the list of changes, one entry per decision letter) |

**Skills per role** (`src/mh3/agent/skills/manifest.json`):

| Role | Always loaded |
|---|---|
| main | `propose`, `research`, `read-figure`; in B3 also `model-choice` |
| researcher | `research`, `read-figure` |
| analyst | `analyse`, `read-error-map` |
| critic | `critic` |

| On demand | Pushed by code with the run result when |
|---|---|
| `read-error-map` | the last run finished with status ok |
| `failed-run` | the last run failed |
| `stuck` | the last two runs with a verdict were both refuted or inconclusive, and more than one run is left |
| `last-try` | exactly one run is left |

## 5. What it writes and where (for the hand-in)

| Path | What | One per |
|---|---|---|
| `<R>/logbook/<track>.jsonl` | logbook rows | try |
| `<R>/agent_memory/<track>.jsonl` | memory: `literature`, `brief`, `analysis`, `critique`, `decision`, `out_of_menu` | entry; B2 and B3 never share |
| `<R>/agent_traces/<track>-<YYYYmmdd-HHMMSS>.txt` | raw trace, one line per event (`HH:MM:SS kind {json}`) | start of `run_agent.py` (a resume makes a new file) |
| `<R>/literature/<track>.jsonl` | every literature call (query, why, results, paper, credits, seconds); research phase rows have `try` 0 and `phase` `research` | call |
| `<R>/literature/<track>_evidence.jsonl` | accepted and rejected quotes, outcomes | item |
| `<R>/runs/<run_id>/` | one training run, see below | run |
| `~/.cache/mh3_literature/served/<track>.jsonl` | passage texts (machine-local, not for the repo) | passage |

**Important logbook fields:** `try`, `seed`, `run_id`, `status`, `val` (validation scores), `gpu_seconds`, `wall_seconds`, `change`, `config`, `card`, `hypothesis`, `sources`, `citations`, `critique`, `rejected_cards`, `decision` and `decision_reason`, `verdict`, `outcomes`, `epochs`, `curve`, `expected_epochs`, `errors`, `per_image`, `analyses`, `literature` (calls and quotes of the try), `llm` (cost block), `model_choices`, `skills_used`, `skills_missing`, `human_minutes` (always 0 in agent rows), `loop` (`v2`), `llm_by_step`, `card_set` (all 2 to 3 cards of the try), `chosen` (index of the card that ran), `review` (the critic's `choice`, `verdict`, `issues`, `ranking_reason`), `outside_menu`, `actual_iou_gain` (the card's own prediction is `card.expected_iou_gain`).

**Run folder** `<R>/runs/<run_id>/`: `weights.pt`, `pred_val/<id>.png` (predictions), `error_maps_val/<id>.png`, `train.log`, `train_meta.json` (epochs, seconds, device, peak memory), `scores_val.json`, `config.json`, `job.json`, `result.json`.

**Cost:** `llm` = `calls, errors, tokens_in, tokens_out, seconds, cost_usd, models, per_call[]` (each call: role, model, seconds, tokens, cache reads, cost). `llm_by_step` splits the same per step: `research_phase`, `propose`, `research`, `critic`, `analyse`, `choose_model`. The research phase cost is in try 1's row. USD is an upper bound: cache reads are priced at the full input rate.

**Event trace:** besides the LangChain events (`llm_start`, `llm_end`, `tool_start`, `tool_end`, `token`, `reasoning`, `train`), the loop writes `track_start`, `platform`, `step`, `brief`, `findings`, `agent_start`, `skill`, `skill_missing`, `prompt`, `agent_end`, `agent_failed`, `check`, `card`, `critique`, `try_start`, `train_start`, `train_end`, `cooldown`, `verdict`, `analysis`, `try_end`, `track_end`. `harness/build.py` turns the raw trace into `events.jsonl` in the registry.

**Results tables and figures** (after both tracks, with B0, B2 and B3 in the same `MH3_RESULTS`):

```bash
export MH3_RESULTS=~/results-v3 MH3_DATA=~/mh3data MH3_SPLIT=$PWD/data/splits/split_v2.json
python scripts/final_test.py --dry-val --device cuda        # rehearsal on validation: dryrun_val_<track>.json, dryrun_val_pred/
python scripts/make_results.py --dry-val --figures figures  # dryrun_val_results.md, figures/dryrun_val_cost_quality.png, figures/dryrun_val_error_maps.png
python scripts/final_test.py --device cuda                  # the real test scoring, ONCE per track
python scripts/make_results.py --figures figures            # <R>/results.md, figures/cost_quality.png, figures/error_maps.png
```

- `final_test.py` takes the best kept try of each track (B0, B2, B3 by default; `--track` to choose). The real mode writes each track to `<R>/test_exposure.jsonl` before scoring and refuses a second run without `--force` (recorded as forced). Rehearse with `--dry-val` first. The default device is `cpu`.
- `make_results.py` writes the table to `<R>/results.md` and the figures to `--figures` (default `figures/`, a tracked folder). The error-map figure needs the data and the prediction images on the same machine.
- `check_track.py --track <B2|B3> --results-dir <R>` prints the per-try numbers and checks the gates.
- `summarize_track.py --track <track>` gives mean and std over the rows with status ok.
- `harness/build.py --register v3.0.0` records the version in the registry from the working tree. It rewrites only `harness/registry/versions/v3.0.0/` and the v3.0.0 entries in `index.json` and `bundle.js`; see section 7.

**Which field to quote** (proposal section 5):

| Quantity | Field | Summed by |
|---|---|---|
| Accuracy: per-phase IoU, mean IoU, precision, recall | test: `final_test_<track>.json` `scores.iou_martensite`, `iou_ferrite`, `miou`, `precision_*`, `recall_*`; per try: row `val.*` | `make_results.py` |
| Small regions, false regions, boundary errors | row `val.small_regions_missed`, `false_regions`, `boundary_err_rate` | `summarize_track.py` only |
| Fraction error (pp) | `val.frac_err_pp` (martensite, signed), `val.frac_mae_pp` (martensite, mean absolute), `frac_err_pp_ferrite`, `frac_mae_pp_ferrite`; per image `per_image` | `make_results.py` |
| Researcher effort | row `human_minutes` (0 in agent rows by code); setup effort has no field | no script |
| Training time | row `gpu_seconds` (training and prediction) | `make_results.py` (GPU minutes) |
| Total run time | row `wall_seconds` (whole try with LLM calls) | no script |
| LLM calls, tokens, cost | row `llm.calls`, `llm.tokens_in`, `llm.tokens_out`, `llm.cost_usd` | `make_results.py`, `check_track.py` |
| Latency, retries | row `llm.seconds`, `llm.errors`; card retries in `rejected_cards` and `critique` | no script |
| Model and reason | row `llm.models`, `model_choices` | `check_track.py` checks one is logged |

For "no script" quantities, sum the fields from the logbook yourself and say so in the report.

## 6. How to change the configuration without breaking anything

**Add or edit a skill.**
1. Write or edit `src/mh3/agent/skills/<name>.md`: short plain sentences, no dashes as punctuation.
2. Name it in `manifest.json`: under `always` for a role, under `on_demand` with a trigger (`run_ok`, `run_failed`, `two_without_gain`, `one_run_left`), or in `b3_only`. A skill file that no entry names, or an entry without a file, stops the loop before the first try.
3. Run `pytest tests/test_skills.py`. It checks the manifest against the files and that no skill names a menu value.

**Change a limit.** Edit the constant, then run the full test suite (`pytest -q`).

| Limit | Where |
|---|---|
| Tries per track | `TRIES` in `src/mh3/agent/loop.py`, or `--tries` |
| Literature calls per try | `calls_per_try` in `src/mh3/literature/settings.py`, or `--lit-calls` |
| Research phase calls | `RESEARCH_PHASE_CALLS` in `src/mh3/agent/loop_v2.py` |
| Model calls per role | `MAIN_CALLS`, `SUB_CALLS` in `src/mh3/agent/loop_v2.py` |
| Context clearing | `MAIN_MIDDLEWARE` (60000 tokens) in `src/mh3/agent/loop_v2.py` |
| Keep rule | `KEEP_MIN_IOU_GAIN`, `KEEP_MAX_FRAC_MAE_WORSE_PP` in `src/mh3/config.py` |
| Training time | `budget_s` in `B0_CONFIG`, `src/mh3/config.py` |
| Models, effort, prices | `B2_MODEL`, `B3_DEFAULTS`, `EFFORT`, `PRICES`, `LADDER` in `src/mh3/agent/models.py` |

Tries, training time, literature calls per try and the keep rule are team decisions (CLAUDE.md "Our project"): change them only with the team.

**Regenerate the menu facts** after a change to the training code or a new speed table: `python scripts/menu_facts.py --platform split_v2 --write`, then `pytest tests/test_briefing.py`.

**Which version step** (repo CLAUDE.md):

| Change | Step |
|---|---|
| Loop steps, roles, who talks to whom, judge logic, a new kind of memory; a new tool the loop must change for; a new judge rule | **major** (v3 to v4) |
| Skills, prompts, briefing, tool descriptions, budgets, thresholds, models per role; a tool that only joins a role's tool list | **minor** (v3.0 to v3.1) |
| Logging, fixes that change no decision | **patch** (v3.0.0 to v3.0.1) |
| A bigger settings menu, another GPU or data | environment: recorded, not a version |

A version that runs on the real data gets an entry in `VERSIONS` in `harness/build.py`. Once the registry part of Task 14 lands, `python harness/build.py --register <version>` records it without the hub folder.

**The leakage rule for any text the agent reads** (briefing, skills, prompts, tool descriptions, menu facts): it never calls a setting value good or bad, and it never contains a result the agent did not produce itself. State what an option does, never its effect on the score. B2 and B3 read the same texts.

## 7. Known limits

Left for Andrei:
- **Speed table on the hub** (section 2.5), then `menu_facts.py --write` and the commit. Until then the agent is told the epochs are not measured.
- **The comparison run on the GPU** (plan Task 15 Step 6): hub V100, seed 0, 4 tries, 8 minutes, B2 then B3, with the commands of section 2.3. Only with the team's go.
- **Two ranking tests of the literature tool** on real papers (plan Task 13) need an OpenAlex key and were not written.
- **Registry:** v3.0.0 is registered with the status "registered, runs pending". Set the commit hash of v3.0.0 in `VERSIONS` in `harness/build.py` (now `None`, built from the working tree) to the commit the hub checks out, rerun `python harness/build.py --register v3.0.0`, and add the runs to `RUNS` after the comparison run. Note: a full `python harness/build.py --hub <folder>` deletes and rebuilds `harness/registry/`.
- **Packet replay** (plan Task 15 Step 3, `docs/analysis/replay/v3/RESULT.md`): 6 of 8 cards differ from the v1.2 blind cards, so that half of the criterion is met. The literature half (a card cites a method paper outside the 4 old papers) is not met, because the blind agents had no literature tool. Rerun the replay with the literature tool once an OpenAlex key is there.
- **On each clone:** `git update-index --skip-worktree notebooks/mh3_colab.ipynb`. Undo with `--no-skip-worktree`.

Open risks:
- `scripts/agent_gui.py` (loop v1, remote worker) has **no platform check**. Use `run_agent.py` for real runs.
- The analyst is told not to name settings, but **code does not check** its answer.
- **Heat guard and cooldown are off by default.** Turning them on changes the compute conditions.
- **`.gitignore` does not cover** `results/agent_memory`, `results/agent_traces`, `results/literature`, `results/logbook` or weights under a sub-folder. Keep `MH3_RESULTS` outside the repo.
- **The 12-call research phase differs from the team decision "4 calls per try"** in CLAUDE.md. Andrei agreed on 18 Dec, but the team must be told before the comparison run.
- **Loop v1 keeps its own schemas.** `loop.py` uses `AnalysisV1` and the v1 card, so v1 behaves as it did. Loop v2 has its own card class, `CardV3`, in `src/mh3/agent/card.py`.
- A crash in the middle of a try leaves a run folder without a logbook row, and its LLM cost is in no row.
- No script sums `human_minutes`, `wall_seconds`, `llm.seconds` or `llm.errors`; setup effort has no field.
