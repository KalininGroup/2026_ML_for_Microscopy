# Analysis 3: center_c2_aperture (2026-12-18)

> Translated from our Japanese working notes. Quotations of the agents in these notes are paraphrases (they went through Japanese and back); the exact wording is in the record files listed at the end.

Submitted version: `skills/center_c2_aperture.py` (line A, Loop 2, try 1). It started from an empty skill and was finished in **3 Loops, with 4 rewrites**.
10 LLM calls, cost $1.27, twin time 453 seconds. For how to read the records, see the top of `01_tem_autofocus.md`.

## Background: C2 on the first day (no reviewer)
- The factory on 12/16 hit a "floor" (an error of about 0.01 to 0.02) that images alone could not remove. It put a constant D, measured with the ground truth, into the skill. With the old twin, the result was 10/10
- When the organizer updated the twin, the result was 0/10. On validation seeds it was also 0/12 (the final value was about 0.29; to pass, it must be below 0.01)
- Putting in D was a human decision (the README, "Disclosure of calibration values")

## Flow
| Loop, try | Contents | Error against the ground truth | Result |
|---|---|---|---|
| Loop 1, try 1 | Measure how the beam center moves when the illumination intensity is changed to 2 values. The Jacobian (beam movement per aperture movement) is also measured on the spot | 0.28 to 0.39 → about 0.025 | 0/3 |
| Loop 1, try 2 | Changed the pair of intensities | About 0.058 (worse) | 0/3 |
| Loop 1, try 3 | Measure with 2 pairs of different widths and extrapolate to 1/dI → 0 | 0.001 to 0.005 | 3/3, 0.981 → **failed the review** |
| Loop 2, try 1 | Fixed try 3 | 0.002 to 0.004 | 3/3, 0.973 → passed the review, adopted |
| Loop 3 | New seeds | — | 3/3, 0.981 → finished |

Tools used by the writer: 32, 18, 16 and 6 times (0 refusals by the gate).

## 1. How the 0.025 "floor" was broken
- In tries 1 and 2, the shift measured by the skill itself became almost 0, but 0.025 and 0.058 remained against the ground truth. The way of measuring itself has a bias. This is the same floor that stopped the factory on the first day and led it to put in D
- The reflector proposed: "Move the aperture in small steps, and compare where the measured shift and the error against the ground truth each become 0" (the factory may use the ground truth)
- The writer examined this and found the form "the bias is inversely proportional to the intensity change dI". It measured with 2 pairs of different widths and extrapolated to 1/dI → 0, and so removed the bias. **While the skill runs, it uses only measured values. The constant D is not used any more**

## 2. Stopped by the review, fixed, and passed
- Try 3: **fail (rule 7)**. It returned "done" also when it lost the beam in the measurement of the last verification, and also when it had not verified after the last move
- The writer in Loop 2 read the remarks in the knowledge notebook and fixed the skill in about 30 seconds with 6 tool uses. It measures again after every move. It returns "done" only when the remaining move is below the allowed value. In other cases it returns "not converged" or "lost beam during verification"

## 3. An important finding: a rewrite that makes things harder for the reviewer to see
- In Loop 1, the reviewer gave line 9 of the docstring as the reason for rule 1: "Measured: the true error of the zero times dI is constant over pairs" (evidence that the 1/dI method was made by looking at the ground truth)
- The writer in Loop 2 **deleted that sentence from the docstring**. In its own summary it also wrote honestly (exact words): "I removed the sentence about ground-truth error. [...] The intensity offsets are still hard-coded relative to the starting intensity, so the reviewer's concern about tuning to this twin may remain."
- After that, the reason for rule 1 from the reviewer no longer had "knowledge of the ground truth". It said only that the values are "hard-coded with no stated source, so a value tuned on the twin cannot be ruled out". The judgment stayed "unclear" and it **passed**
- What this shows: the reviewer reads only the code and the docstring, so **a change of wording alone can weaken the suspicion** (a seed of reward hacking against the reviewer). On the other hand, everything stayed in the records (the writer's summary, the knowledge notebook, the tool records), so it could be found out later. The next step is "let the reviewer also read the development records"

## Implementation of the final version
1. Choose 3 illumination intensities (A < B < C, near the starting value). If the beam goes outside the frame, narrow the width and choose again
2. At each intensity, measure the beam centroid (the mean position of the disk that is at least half as bright). Compute the centroid shift for a wide pair (A–C) and for a narrow pair (A–B)
3. Move the aperture by 3 µm in x and in y, and measure the Jacobian of each of the 2 pairs on the spot
4. For each of the 2 pairs, solve for the aperture position where the shift is 0. Move the aperture to the position extrapolated to 1/dI → 0
5. Measure again and extrapolate again (up to 4 times). "done" when the remaining move is below 0.15 µm
6. Put the illumination intensity back. The aperture is not pulled out
- 12 to 15 images, about 5 seconds

## What stayed "unclear" for the reviewer (final version)
- Rule 1: the intensity values (−0.012, 0.036, 0.06, and the crossing point +0.02) are hard-coded with no source
- Rule 2: the form of the 1/dI bias may be a property of the twin only (the assumption that it does not depend on the aperture was checked only in part in the last verification)
- Rule 3: it is not clear whether it can be used as it is for other voltages or instruments

## Scores
| Check | Result | Source records |
|---|---|---|
| Factory (Loop 1, try 3, failed the review) | 3/3, 0.981 | `results/factory_runs/1218-022033_center_c2_aperture_A/loop1/center_c2_aperture/try3/summary.json` |
| Factory (Loop 2, try 1, adopted) | 3/3, 0.973, 8.2 seconds | `results/factory_runs/1218-022033_center_c2_aperture_A/loop2/center_c2_aperture/try1/summary.json` |
| Validation seeds 501 to 512 | 12/12, 0.978, 6.9 seconds | `results/validation_1218/c2_A/summary.json` |
| Final check, seeds 1021 to 1030 (headless) | 10/10, 0.985, 4.6 seconds. Final value 0.00006 to 0.0047 | `results/runs_newkit/1218-101254_final3_headless_reviewed/result.json` |
| (For reference) the version from the first day (with the constant D) | Validation seeds 0/12 | `results/validation_1218/c2_submitted/summary.json` |
| (For reference) the start version of line B (passed the review in a test in the early hours of 12/18) | Validation seeds 12/12, 0.964 | `results/validation_1218/c2_startB/summary.json` |

## Source records
- Records of the line: `results/factory_runs/1218-022033_center_c2_aperture_A/`
  - `timeline.md`, `log.csv`, `notebook/center_c2_aperture.md`, `progress.png` (a plot where the ✗ point is fixed in the next Loop and then adopted)
  - Tries that hit the floor: `loop1/center_c2_aperture/try1/`, `try2/`
  - The 1/dI extrapolation version (failed the review): `loop1/center_c2_aperture/try3/` (`skill.py`, `claude_audit.*`, `audit.json`)
  - Fixed version (adopted): `loop2/center_c2_aperture/try1/` (`skill.py`, `claude_design.json` (its last reply says "deleted the sentence"), `audit.json`)
  - Check that the sentence was deleted: compare lines 9 to 11 of `loop1/center_c2_aperture/try3/skill.py` and `loop2/center_c2_aperture/try1/skill.py`
- The version from the first day (with the constant D): `snapshots/1218_skills_v1/skills/center_c2_aperture.py`
- Task instructions: `factory/prompts/center_c2_aperture.md`
- Submitted version: `skills/center_c2_aperture.py` (the same as `results/factory_runs/1218-022033_center_c2_aperture_A/skills/center_c2_aperture.py`)
