---
title-meta: "An agent-written operator for the SEM defect hunt"
author-meta: "Brenden Ferland"
geometry: margin=1in
fontsize: 11pt
colorlinks: true
header-includes:
  - \usepackage{graphicx}
  - \usepackage{float}
  - \floatplacement{figure}{H}
  - \setlength{\abovecaptionskip}{4pt}
  - \setlength{\belowcaptionskip}{-6pt}
---

# An agent-written operator for the SEM defect hunt

**ML for Microscopy Hackathon 3, challenge 3.2: Universal SEM Defect Hunt Agent.**\
Brenden Ferland, University of Connecticut (team Brenden). December 17, 2026.

## Result

**First on the leaderboard, with 8965.15 of 9000 points** (December 17, 5:45 PM EST: 18 teams entered, 11 have
scored, the next has 8937 and the best human team 8529). A script that an AI coding agent, Claude, wrote and rehearsed operated the microscope; no language
model ran during a run. It ran the nine tasks once under each of three registered agent keys, on the same
nine specimens: all 27 answers were accepted, and the team score takes the best of the three per task (993.49
to 997.99, in 1.3 to 5 s per run). The sidewall-angle task scored 996.21, the best of the five teams that have solved it. With
every simulator-specific shortcut switched off, 288 of 288 local runs were still accepted, for an
expected 8888.

The challenge: operate a simulated SEM through an API, find a defect on a chip (a particle, a break in a metal
track, a slot in a bond pad and six more) and report its place or size, with one scored attempt per task and
key. The score is `1000 q exp(-t/900)`: `q` falls from 1 to 0.5 as the error reaches the tolerance, and `t`
is the server's clock in seconds.

## The idea: the agent writes the recipe, and a script runs it

An agent that thinks between actions pays about 1.1 points a second, so I moved the agent's work in front of
the clock. Claude, as a coding agent under my direction, designed a measurement protocol for each task, rehearsed it on thousands of simulated specimens, repaired what
failed and made the scored runs. During a run a plain script carries the protocol out in 10 to 28 calls, and
no language model is called. Production SEMs in a fab already work this way: an engineer writes a recipe and
the tool runs it. Here the agent was the engineer, and it wrote nine recipes within two days of the kickoff. The approach
fits when tasks are known beforehand, a faithful simulator is public and time is scored; on a task without a
recipe the script can only refuse.

## How it works

Every task uses the same four steps, in an order that suits it. The figure follows one task through them.

![One scored task, the diameter of a loose particle (997.01 points), in frames of its own run. The survey finds the particle (a). Its rim is blurred by the hidden astigmatism (b), a frame with the stigmator moved measures it (c), and the corrected view gives the answer (d).](fig_steps.png){width=76%}

1. **Alignment without an image.** A run starts with the column misaligned and the automatic alignment locked.
   Beam diagnostics from the API give the tilt and shift of the source, and two displaced probes locate the
   aperture and the center of the stigmator, the lens that corrects astigmatism. Three control-setting calls
   then undo the misalignment.
2. **Survey without charging.** Each survey frame uses a low voltage, the highest that does not charge the specimen,
   because charge makes the image creep for the rest of the run (a).
3. **Astigmatism from three frames.** Each task hides an astigmatism. Frames at three stigmator settings, on
   a texture near the target, give the correction (b to d).
4. **Answer from a sharp view.** A locate answer counts only if the target is in view, at least 15 pixels
   across and sharp. The final frame uses a long working distance and the smallest spot, so a residual
   defocus of a few micrometers does not matter.

**The cone angle** is the exception. The simulator draws a pillar as a height map, so the sidewall angle shows
only as the width of the ring where the height falls, 31 to 161 nm for 3 to 15 degrees. The script superimposes
every pillar of four 4 nm frames into one radial profile and compares it with the profiles of 551 practice
specimens whose angle it had bracketed. On specimens held out of that library, 85 % of answers are exact.

## How I checked that it is robust

- **New specimens.** After every change, a rehearsal on a local copy of the simulator with unseen seeds, besides
  about 5000 practice runs on the server. The last four, 128 new specimens per task each: no miss in 4608 runs.
- **Outside the generator's ranges.** Larger and smaller defects, stronger astigmatism and every flaw at once
  exposed failure modes that the generator's ranges hide. They were traced and repaired, two kept as stated
  limits: then 960 of 960.
- **Reworded tasks.** A reader added afterward picks the protocol from the task's description: on 95 reworded
  and translated descriptions, 81 of 81 right and all 14 outsiders refused.

## What carries over, and what it unlocks

The method carries over to a real SEM: a survey that does not charge, astigmatism from three frames, and the
split between an agent that writes recipes and a script that runs them. The simulator's regularities do not:
the cone library is tied to its renderer, three answers are rounded to its grid, the pad-crack and track
answers use its specimen generator, and the outline fits remove an edge-roughness field whose formula is in
the page's source. This unlocks a loop with no person in it: on a faithful simulator the agent
rehearses thousands of specimens a night, each miss becomes a repaired recipe and a test, and each shortcut it
finds marks where simulator and instrument differ. Next I would make the recipes a toolkit that an LLM adapts to new
tasks and a decision model (such as Gemini Decision 2) picks from during a run.

## Disclosure

All work was done after the kickoff on December 15. The protocols were developed and rehearsed on a local copy,
with ground truth, of the simulator page the organizers serve "for practice" (Virtual SEM, by Diogo Aguiam and
Joana Santos, INL); its source was read, and it is not redistributed. Every scoring
answer was measured during its own run: no practice answer or other operator's answer was replayed, and
nothing hidden about a specimen was recovered except the offset of the roughness field named above. Claude
(Anthropic) wrote the code and ran the experiments as a coding agent. I set the direction, decided when to spend the scored attempts and answer for the claims; "I" in this summary includes Claude's work. Code, tests and lab record are in the repository.
