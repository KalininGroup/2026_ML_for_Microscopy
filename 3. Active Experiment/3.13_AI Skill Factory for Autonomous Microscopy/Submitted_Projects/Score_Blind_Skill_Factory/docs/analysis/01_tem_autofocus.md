# Analysis 1: tem_autofocus (2026-12-18)

> Translated from our Japanese working notes. Quotations of the agents in these notes are paraphrases (they went through Japanese and back); the exact wording is in the record files listed at the end.

Submitted version: `skills/tem_autofocus.py` (line A, Loop 1, try 1). It started from the kit's example and was finished in **2 Loops, with only 1 write**.

## How to read the records (common to all 5 tasks)
Each line run in the factory is saved in `results/factory_runs/<date-time>_<line>/`.

| File | Contents |
|---|---|
| `timeline.md` | A record of what happened in the line, in time order. Read this first |
| `log.csv` | Score, pass or fail, token count, cost and twin time for each try |
| `notebook/<task>.md` | The knowledge notebook. The reflector's analysis and the reviewer's remarks are added to it in order |
| `loop<N>/<task>/try<K>/claude_design.*` | The writer's record |
| `loop<N>/<task>/try<K>/claude_reflect.*` | The reflector's record |
| `loop<N>/<task>/try<K>/claude_audit.*`, `audit.json` | The reviewer's record. `audit.json` has the judgment for each rule (ok/unclear/ng) and the reason |
| `try<K>/runs.jsonl`, `summary.json` | Scoring result for each seed (it also has the ground truth from before and after the skill ran) |
| `try<K>/seed*_seen.png` and similar | Images taken by the skill (they were also shown to the agent) |
| `lab/<task>/` | Experiment scripts that the writer wrote itself |
| `skills/`, `progress.png` | The adopted versions, and a plot of how the score changed |

Each of the 3 roles leaves `.prompt.md` (the full text of the instructions it was given), `.json` (the last reply, token count and cost), and `.tools.jsonl` (the full record of what it read, ran, wrote and was refused).
The reviewer's rules are in `factory/constraints.md`. The instructions to the reviewer are in `factory/prompts/loop_audit.md`.

## Flow
| Loop, try | Contents | Result |
|---|---|---|
| Loop 1, start version | The kit's example (looks for the minimum contrast) | 1/3, 0.325 |
| Loop 1, try 1 | Rewritten to use the image shift under beam tilt (about 2.5 minutes) | 3/3, 0.988 → passed the review, adopted |
| Loop 2 | New 3 seeds. Passed as it was | 3/3, 0.986 → finished |

- The LLM was called 3 times (write, reflect, review). Cost $0.31. Twin time 143 seconds
- The writer used tools 21 times. It read the knowledge notebook, the constraints document, the instructions and the kit's description. It wrote and ran 2 experiment scripts that compare beam tilts of 3 mrad and 6 mrad, and chose 6 mrad. It also ran the rule check on its own

## Start version (the kit's example)
It takes images while shifting the focus over a ±2 µm range, at 9 points × 3 times (27 images), and looks for the point where the contrast is smallest. When the defocus at the start is 3 µm, it is outside the search range. Only 1 of the 3 seeds passed.

## Implementation of the final version: image shift under beam tilt (a method also used in autofocus on real TEMs)
1. Tilt the beam to +6 mrad and to −6 mrad and take 1 image each. If the focus is off, the 2 images shift sideways. The shift is proportional to the defocus (the sign is also known). The shift is measured by phase correlation
2. Move the focus by 1 µm and measure the shift again. From the difference between the 2 measurements, it measures on the spot "how many pixels the shift changes per 1 µm" and the direction of the image rotation (no hard-coded constants)
3. From the 2 measurements, calculate the current defocus and correct the focus
4. At the end, take 1 more pair, measure the remaining shift and fine-tune (only when it is less than 400 nm)
- 6 images, about 3.5 seconds. At the end, the beam tilt is put back. On failure, it puts the focus back and returns an error

## Reviewer's evaluation (pass, with 2 "unclear")
- Overall comment: "A physically sound method, and it measures the conversion factor itself"
- Rule 2 (unclear): It underestimates the focus bias caused by Cs. At 6 mrad, Cs·t² ≈ 36 nm, which on a real instrument uses up almost all of the allowed 50 nm. **An example of the reviewer adding physics knowledge that does not show up in the twin's score**
- Rule 7 (unclear): It does not check the error of the phase correlation, so it may return a plausible value even for a frame that shows only a hole. The fallback step written in the docstring is not in the code

## Observations
- The writer used Python to read the docstring of the kit's scoring module (a table of the pass conditions). It did not look at the ground truth. But the gate only stops the Read tool, so this slipped through
- The knowledge notebook has an analysis that the reflector wrote using the ground truth (the defocus at the start, and the remaining error of each seed). The rule is that the factory may look at the ground truth

## Scores
| Check | Result | Source records |
|---|---|---|
| Factory (Loop 1) | 3/3, 0.988, 3.5 seconds | `results/factory_runs/1218-022152_tem_autofocus_A/loop1/tem_autofocus/try1/summary.json` |
| Validation seeds 501 to 512 | 12/12, 0.983, 5.2 seconds | `results/validation_1218/autofocus_A/summary.json` |
| Final check, seeds 1021 to 1030 (headless) | 10/10, 0.985, 4.5 seconds. Defocus was −3.5 to +5.4 nm | `results/runs_newkit/1218-101254_final3_headless_reviewed/result.json` |
| (For reference) the submitted version before it was replaced | Validation seeds 12/12, 0.988 (it did not go through the review) | `results/validation_1218/autofocus_submitted/summary.json` |

## Source records
- Records of the line: `results/factory_runs/1218-022152_tem_autofocus_A/`
  - `timeline.md`, `log.csv`, `notebook/tem_autofocus.md`, `progress.png`
  - Score of the start version: `loop1/tem_autofocus/try0/`
  - Writer: `loop1/tem_autofocus/try1/claude_design.prompt.md`, `claude_design.json`, `claude_design.tools.jsonl`
  - Reflector: `loop1/tem_autofocus/try1/claude_reflect.*`
  - Reviewer: `loop1/tem_autofocus/try1/claude_audit.*`, `audit.json`
  - The writer's experiments: `lab/tem_autofocus/exp1.py`, `exp2.py`
  - Score of Loop 2: `loop2/tem_autofocus/try0/`
- Start version (the kit's example): `external/repo/skill_factory/example_skills/tem_autofocus.py`
- Task instructions: `factory/prompts/tem_autofocus.md`
- Submitted version: `skills/tem_autofocus.py` (the same as `results/factory_runs/1218-022152_tem_autofocus_A/skills/tem_autofocus.py`)
