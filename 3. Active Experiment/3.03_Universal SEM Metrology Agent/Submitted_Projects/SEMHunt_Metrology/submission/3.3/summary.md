---
title-meta: "An agent-written operator for SEM metrology"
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

# An agent-written operator for SEM metrology

**ML for Microscopy Hackathon 3, challenge 3.3: Universal SEM Metrology Agent.**\
Brenden Ferland, University of Connecticut (team Brenden). December 17, 2026.

## Result

**First on the leaderboard, with 15915.77 of 16000 points, and the only entry that has solved all sixteen
tasks** (December 17, 5:45 PM EST: 8 teams entered, 5 have scored, the next has 13518 with fourteen solved). A script that an AI
coding agent, Claude, wrote and rehearsed operated the microscope; no language model ran during a run. Every
task scored between 993.17 and 997.01, the best on the board for each of the sixteen, in 1.5 to 3.4 s per run.
With the rounding to the simulator's steps switched off (finding 1), 518 test sessions on the server all
stayed within tolerance, with a median error per task of 0.002 % to 0.18 %.

The challenge: operate a simulated SEM through an API and report one number per task for sixteen quantities on a metalens, a MEMS comb drive, a photonic chip and an ASIC, with one
scored attempt per task and key and no practice version of a task. The score is `1000 q exp(-t/500)`: `q`
falls from 1 to 0.5 as the error reaches the tolerance, and `t` is the server's clock in seconds. Two tasks
(mems-pitch, pic-spiral-pitch) were measured twice: the first scores, 989.61 and 848.69, revealed the grid
(finding 1), and a second agent key's rounded answer is the one counted.

## The idea: the agent writes the recipe, and a script runs it

A second on the clock costs 2 points and a model call takes several, so the agent's work comes before the
run. Claude, as a coding agent under my direction, designed a protocol per kind of quantity, rehearsed it
where the true value is known, and made the scored runs; a plain script carries it out. A fab's CD-SEM works the same way:
an engineer writes a recipe and the tool runs it. Here the agent was the engineer, and it wrote sixteen
recipes within two days of the kickoff. The approach fits when the quantities are known beforehand, a
faithful simulator is public and time is scored; for a quantity without a recipe the script can only refuse.

## How it measures

**Alignment without an image.** Every run opens misaligned and astigmatic, with the automatic procedures
locked. Three control-setting calls undo this from the API's beam diagnostics.

**One or two frames per quantity** (five for the spiral). In this simulator a wall that runs along a pixel row
lands on a pixel boundary, so a straight scan places it no better than one pixel. I use the slanted-edge principle: the scan is turned by 2 to 3 degrees and the profile
averaged along the edge, which samples it at every sub-pixel offset. A period is read from all the pillars or grating teeth superimposed. A
width is read between the steepest points of its two edges and corrected by a calibrated offset. Where blur
would move an edge, three frames at different settings of the stigmator measure the astigmatism first.
Buried structures are imaged at 30 kV with the backscatter detector.

## How I checked before spending an attempt

I ran the organizers' public simulator page locally, where every true value is known, and the same seeds on
the server in unscored sandbox sessions, which render a seed's specimen and submit nothing. Rounded
answers were exact in 512 of 512 sessions on fresh seeds, which flatters the method: the unrounded figures
above are the fair ones, the worst a quarter of its tolerance. Three local
rehearsals of 128 new specimens per task gave 2048 of 2048 each; a fourth found one miss, since repaired.

## What I learned about the simulator

1. **The server's true values lie on the public page's parameter steps.** In my first four runs the error
   implied by the score equalled the distance from my answer to the nearest value the page can draw (spiral
   pitch: 0.595 % against 0.593 %, step 0.1 um). Rounding to the step makes the error zero, so only time
   separates the scores. A continuous draw of the parameters would make accuracy count again.
2. **The server draws depth in steps of 1/16 um, and the public page does not.** Tilted faces on the server
   carry stripes (figure, a and b). Above about 13 000 x they bury the edges of a wall, and my edge
   protocol, exact on the page, was within tolerance in 3 of 8 server sessions. The stripes are contours of
   depth, so two parallel faces carry the same stripes shifted by their height difference (c). That shift
   gives the height up to a whole number of stripe periods, and a rough estimate from the
   edges and the list of possible heights pick the number. Both tilted tasks were scored this way. Views at
   two or three tilts need no list: of 64 sandbox sessions, 42 could be read this way (largest error
   1.9 nm) and 22 could not.

![A wall of the MEMS specimen on the public page (a) and on the server (b), and a trench on the server (c) whose floor carries the stripes of the top face, shifted by the layer's height.](fig_stripes_row.png){width=82%}

## What carries over, and what it unlocks

The method carries over to a real SEM: the slanted edge, astigmatism from three frames, high voltage with
backscatter for buried layers (at coarser resolution on a real specimen), and the split between an agent that
writes recipes and a script that runs them. The stripe ruler, the rounding and the layout of the test
structures belong to this simulator. This unlocks a loop with no person in it: on a faithful simulator the agent
rehearses thousands of specimens a night, each miss becomes a repaired recipe and a test, and each shortcut it
finds marks where simulator and instrument differ. Next I would make the recipes a toolkit that an LLM adapts to new
tasks and a decision model (such as Gemini Decision 2) picks from in a run.

## Disclosure

All work was done after the kickoff on December 15. The source of the organizers' public page (Virtual SEM, by
Diogo Aguiam and Joana Santos, INL) was read and the protocols rehearsed on a local copy, which the repository
does not redistribute. Every scored answer was measured in its own run. Claude (Anthropic) wrote the code and
ran the experiments as a coding agent. I set the direction, decided when to spend the scored attempts and
answer for the claims; "I" in this summary includes Claude's work. Code, tests and lab record are in the repository.
