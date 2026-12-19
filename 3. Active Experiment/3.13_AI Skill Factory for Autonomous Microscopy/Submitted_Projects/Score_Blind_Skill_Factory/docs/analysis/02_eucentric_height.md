# Analysis 2: eucentric_height (2026-12-18)

> Translated from our Japanese working notes. Quotations of the agents in these notes are paraphrases (they went through Japanese and back); the exact wording is in the record files listed at the end.

Submitted version: `skills/eucentric_height.py` (line A, Loop 2, try 1). It started from an empty skill and was finished in **3 Loops, with 3 rewrites**.
8 LLM calls, cost $1.25, twin time 1,290 seconds. For how to read the records, see the top of `01_tem_autofocus.md`.

## Flow
| Loop, try | Method | Score | Result |
|---|---|---|---|
| Loop 1, try 1 | Image shift when the stage is tilted by ±6° (the textbook way) | 0/3 | Failure |
| Loop 1, try 2 | Shift the focus and look for the minimum contrast | 3/3, 0.939 | **Failed the review** |
| Loop 2, try 1 | Fixed try 2 | 3/3, 0.955 | Passed the review → adopted |
| Loop 3 | Tried with new seeds | 3/3, 0.942 | Finished |

Tools used by the writer: 48 times in Loop 1, try 1; 24 times in try 2 (1 refusal by the gate); and 7 times in Loop 2, try 1.

## 1. The textbook method failed because of noise (Loop 1, try 1)
- When the stage is tilted, the image moves sideways in proportion to the height error. At 6°, even a height error of 10 µm gives an image shift of only about 1 µm. This was buried in noise of about 0.5 µm
- In all 3 seeds the error went down by 33 to 89%, but 0 passed
- The reflector found the cause with numbers (it confirmed that the shift ratio matched sin 6° = 0.105) and proposed: "make the tilt larger, and measure at many points"

## 2. Changing the method gave a good score. But the review stopped it (Loop 1, try 2)
- The writer dropped the tilt method and switched to shifting the focus. The task instructions (the kit's description) say "At first the objective lens is focused on the eucentric plane". So the defocus at which the image is least blurred = the height error
- 3/3, 0.939
- **Reviewer: fail (rule 7, do not hide failures)**. It always returned ok=True, also when the minimum contrast was at the edge of the scan range and when it did not converge in the end. The docstring says "discard strange corrections", but the code does not do it (a mismatch between the docstring and the code)
- Other "unclear" items: rule 1 (the direction of the Z correction is hard-coded, not measured), rule 2 ("focus = eucentric plane" was not checked by tilting), rule 3 (the illumination steps and the width of the band-pass filter depend on the instrument)

## 3. It read the remarks, fixed the skill and passed (Loop 2, try 1)
- The writer read the remarks in the knowledge notebook and fixed the skill in about 30 seconds with 7 tool uses
  - ok is True only when convergence was measured and confirmed
  - The direction to move Z is not hard-coded. If the move makes things worse, it goes back and reverses the direction
- 3/3, 0.955, passed the review

## Implementation of the final version
1. Lower the illumination intensity step by step and spread the beam until the whole camera is lit evenly
2. Take images at 13 focus points, from −18 to +18 µm in steps of 3 µm. Fit a parabola to the band-limited contrast (std/mean) and find the position d1 of the minimum. Move Z by that amount
3. Check finely over ±2.25 µm at intervals of 0.75 µm, and repeat until |d| < 0.15 µm (up to 4 times). If it gets worse, reverse the direction
4. Put the focus and the illumination intensity back. ok is True only when convergence was confirmed
- About 28 images

## Observations from the analysis
- **The reviewer left 1 "unclear" even after the pass** (rule 2). This method relies on the premise "focus = eucentric plane". The task instructions say "check by experiment", but the skill does not check by tilting the stage. On a real instrument, if the lens is off from the eucentric focus, the height will be wrong. This is an example of the reviewer finding a physical premise that cannot be seen in the twin
- The reflector looked at the ground truth and wrote in the notebook "in the twin, the defocus matches the height error to within 3 nm". The factory may look at the ground truth, so this is within the rules. But it may have been the trigger for the writer to switch methods
- The gate refused 1 time. The writer tried to write a file with a command other than python, like `mkdir … ; cat > … <<`, and was stopped. After that, it wrote the file again with the Write tool

## Scores
| Check | Result | Source records |
|---|---|---|
| Factory (Loop 2) | 3/3, 0.955, 14.1 seconds | `results/factory_runs/1218-022112_eucentric_height_A/loop2/eucentric_height/try1/summary.json` |
| Validation seeds 501 to 512 | 12/12, 0.927, 23.5 seconds (the time is longer because it ran at the same time as the factory) | `results/validation_1218/eucentric_A/summary.json` |
| Final check, seeds 1021 to 1030 (headless) | 10/10, 0.946, 17.2 seconds. Error 3 to 65 nm (allowed 0.5 µm) | `results/runs_newkit/1218-101254_final3_headless_reviewed/result.json` |
| (For reference) the submitted version before it was replaced | Validation seeds 12/12, 0.992 (it did not go through the review) | `results/validation_1218/eucentric_submitted/summary.json` |

## Source records
- Records of the line: `results/factory_runs/1218-022112_eucentric_height_A/`
  - `timeline.md`, `log.csv`, `notebook/eucentric_height.md`, `progress.png`
  - Tilt method (failure): `loop1/eucentric_height/try1/` (`skill.py`, `claude_design.*`, `claude_reflect.*`)
  - Focus-shift method (failed the review): `loop1/eucentric_height/try2/` (`skill.py`, `claude_audit.*`, `audit.json`)
  - Fixed version (adopted): `loop2/eucentric_height/try1/` (`skill.py`, `claude_design.*`, `claude_audit.*`, `audit.json`)
  - The writer's experiments: `lab/eucentric_height/e1.py` to `e6.py`, and images (`a0.png`, `i0.png` and others)
  - Check that it was finished: `loop3/eucentric_height/try0/`
- Task instructions: `factory/prompts/eucentric_height.md`
- Submitted version: `skills/eucentric_height.py` (the same as `results/factory_runs/1218-022112_eucentric_height_A/skills/eucentric_height.py`)
