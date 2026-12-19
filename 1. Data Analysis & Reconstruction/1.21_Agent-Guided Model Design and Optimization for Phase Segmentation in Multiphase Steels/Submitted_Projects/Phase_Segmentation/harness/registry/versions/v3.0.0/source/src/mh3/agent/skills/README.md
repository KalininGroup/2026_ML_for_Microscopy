# Agent skills (T7)

One markdown file per workflow step. The loop reads them at the start of every LLM call, so an edited file takes effect on the next call without code changes. The texts come from the T7 skill library (`docs/t7-method/`, PR #46), header cut and updated to the v3 rules (several changes per run when each has a reason, an honest `expected_iou_gain`, two or three cards per run). Leakage review: Nick.

## The manifest (`manifest.json`, loop v2)

`manifest.json` says which skill goes to which role, and when:

- `always`: role to skill names, sent with every model call of that role (`main`, `researcher`, `analyst`, `critic`).
- `on_demand`: skill name to trigger. Code pushes the skill when the trigger holds after the last logbook row (`due_skills` in `src/mh3/agent/skills_wiring.py`):
  - `run_ok`: the last run finished with status ok (`read-error-map`);
  - `run_failed`: the last run's decision is failed (`failed-run`);
  - `two_without_gain`: the last two runs with a verdict are both refuted or inconclusive, and more than one run is left (`stuck`);
  - `one_run_left`: exactly one run is left (`last-try`).
- `b3_only`: skills only track B3 loads (`model-choice`, wired in Task 12).

`AgentLoopV2` checks the manifest before every track (`check_skills`): a listed file that is missing, or a `.md` file here that no entry names, stops the loop with a `RuntimeError`. **A new skill needs a manifest entry, or the loop refuses to start.** `README.md` is exempt. The logbook field `skills_missing` lists skills that are in the manifest but were not loaded.

Loop v1 (`loop.py`) does not read the manifest: it keeps its own `SKILLS_BY_ROLE` (`propose`, `research`, `critic`, `analyse`). Another folder can be used with `skills_dir=...` or `scripts/run_agent.py --skills-dir`; for loop v2 it needs its own `manifest.json`.

Loop v1 on this branch reads these v3 skill texts, so it is no longer v1.2.1.
To reproduce the 17 Dec runs, use commit `3923a17` (branch `run/final-17-dec`); its prompts are also stored in `harness/registry/versions/v1.2.1/prompts/`.

## Rules for every text

(from [docs/agent-skill-sources.md](../../../../docs/agent-skill-sources.md))
1. No leakage: how to reason, never what works for this steel, no paper names, no results beyond B0. No menu value appears in a skill (`tests/test_skills.py` checks it).
2. B2 and B3 load the same files.
3. Don't repeat what code enforces (menu, budget, literature cap, quote check, keep rule, verdict).
4. Short plain sentences, no dashes as punctuation: the text is sent with every model call of its role.
