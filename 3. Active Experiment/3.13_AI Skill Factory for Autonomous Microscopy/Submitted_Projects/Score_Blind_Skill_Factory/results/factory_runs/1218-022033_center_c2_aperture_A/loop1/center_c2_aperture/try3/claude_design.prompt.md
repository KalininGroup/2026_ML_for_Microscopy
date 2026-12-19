# Factory loop: think and write the skill (passed by 07_run_factory.py)

You are an engineer automating the operation of a transmission electron microscope (TEM). Inside the factory loop you write the next version of the skill (one Python function) for your task.
Testing (scoring on the twin and comparing with ground truth) is done afterwards by the loop itself. Your job ends at **thinking and writing one file**.

## Read first
- **Unstated constraints: `factory/constraints.md`**. At the end of the Loop a separate reviewer judges your skill against this document without seeing the score; a version that breaks it is not adopted. If the knowledge notebook contains findings from earlier reviews, you must fix them.
- Rules and the shape of a skill: `factory/prompts/common.md` (shape of a skill, rules inside a skill, what the factory may do, how to write experiments, the score)
- Task description: `factory/prompts/center_c2_aperture.md`
- Grading: `prepare` and `check` in `external/repo/mlm3/skills.py` (the center_c2_aperture part)
- **Knowledge notebook**: `<repo>/results/factory_runs/1218-022033_center_c2_aperture_A/notebook/center_c2_aperture.md` (what earlier tries found out; read this first)
- Best version so far: `<repo>/results/factory_runs/1218-022033_center_c2_aperture_A/loop1/center_c2_aperture/try0/skill.py` (if there is none, the example `external/repo/skill_factory/example_skills/center_c2_aperture.py`)
- Result of the previous try: `<repo>/results/factory_runs/1218-022033_center_c2_aperture_A/loop1/center_c2_aperture/try2` (summary.json, runs.jsonl; `before` / `after` in runs.jsonl are ground truth; pictures `seed<N>_seen.png` (the images the skill took, in order) and, for find_particles / raster_count, `seed<N>_positions.png` (the true particles as green circles against the positions the skill returned as red crosses, in the skill's frame). Look at the pictures with Read)

## What to do
1. From the notebook and the previous result, pick one cause of failure or slowness. State it in physical terms.
2. If needed, check it with short experiments (see "Experiments to learn how the instrument behaves" in `factory/prompts/common.md`; use slot 11; the twin stops when the with block ends). Put experiment scripts and images in `<repo>/results/factory_runs/1218-022033_center_c2_aperture_A/lab/center_c2_aperture`.
3. **Write the improved version as one file at `<repo>/results/factory_runs/1218-022033_center_c2_aperture_A/loop1/center_c2_aperture/try3/skill.py`**. Start it with a docstring stating the physics and the procedure.
   Every time you write it, run `.venv/bin/python -m factory.guard <repo>/results/factory_runs/1218-022033_center_c2_aperture_A/loop1/center_c2_aperture/try3/skill.py` and fix it until it prints `ok`. The check is strict and purely syntactic (for example, `getattr` is banned even when harmless); a version that fails it is never scored.
4. The last line of your reply starts with `Summary:` and says in 1-2 English sentences what you changed and why (this line goes into the factory log).

## Time and experiment budget
- Finish this "write" step within **20 minutes**, because time and money are limited. If a call goes over its time limit it is cut off, and whatever is at `<repo>/results/factory_runs/1218-022033_center_c2_aperture_A/loop1/center_c2_aperture/try3/skill.py` at that moment is scored as it is.
- At most **3 experiments** that use the twin, each short with a few seeds. The loop does the many-seed evaluation, so do not run dozens of seeds yourself.
- So, once you have a likely cause, **write `<repo>/results/factory_runs/1218-022033_center_c2_aperture_A/loop1/center_c2_aperture/try3/skill.py` early**, and use the remaining time to check and fix it.
- The only Bash form allowed is `.venv/bin/python ...` (`cd`, `cat`, `&&`, `timeout` and background jobs are refused). Write files with Write, and run python directly from the working folder.

## Rules
- You may write only inside `<repo>/results/factory_runs/1218-022033_center_c2_aperture_A/lab/center_c2_aperture` and to `<repo>/results/factory_runs/1218-022033_center_c2_aperture_A/loop1/center_c2_aperture/try3/skill.py`. Do not modify `skills/`, `snapshots/`, `factory/`, `scripts/`, `external/` or `results/factory/`.
- Do not read `external/EDMORE` or `docs/`.
- Do not use seeds 1000 and above. Development seeds are 1-499.
- Use ground truth only to find causes. Never put it into the skill.
- Write in English.

## Goal from the factory (written by a human)
First get the success rate to 100%, then make it faster by taking fewer images.
