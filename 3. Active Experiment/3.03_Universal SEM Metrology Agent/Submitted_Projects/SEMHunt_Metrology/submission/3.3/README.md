# Challenge 3.3: an agent-written operator for SEM metrology

Entry of team "Brenden" (Brenden Ferland, University of Connecticut) for problem 3.3, Universal SEM Metrology
Agent, of the ML for Microscopy Hackathon 3. This folder is the entry point for this challenge; the code is shared
with my entry for problem 3.2 and lives in the same repository.

**Result.** First on the [public leaderboard](https://virtual-sem-hackathon.bracara-photonics.com/leaderboard?competition=universal-sem-metrology), with 15915.77 of 16000 points, and the only entry that has
solved all sixteen tasks (December 17, 2026, 5:45 PM EST: 8 teams entered, 5 have scored, the next has 13518
with fourteen solved). It holds the best score on the board for each of the sixteen. Each key had one attempt per
quantity and there was no practice task ([screenshot of December 16](leaderboard-20261216-1801-teams.png)).

![The server stripes a tilted wall with contours of depth, and the shift between two faces' stripes is their height difference](demo_stripes.gif)

*From the video: the depth stripes the server draws on tilted faces, used here as a height ruler.*

| | |
|---|---|
| Two-page write-up | [summary.pdf](summary.pdf) ([source](summary.md)) |
| Video (under 3 minutes) | https://youtu.be/JWq19JPqIfg |
| Narration of the video | [narration.md](narration.md) |
| Code | [`src/semhunt/solvers/`](../../src/semhunt/solvers/): `metrology.py`, `um_lens.py`, `um_asic.py`, `um_tilt.py`; the reader of the task text is [`planner.py`](../../src/semhunt/planner.py) |
| Full description, scores per task, checks | [main README, section "Challenge 3.3"](../../README.md#challenge-33-metrology) |
| Lab record | [`HANDOFF.md`](../../HANDOFF.md), sections 9.41 to 9.45 for the scored runs |

## What controls the instrument

A script operates the Virtual SEM digital twin through its API: it reads the task's text, picks a rehearsed
protocol, aligns the column, sets voltage, detector, tilt and scan rotation, takes one or two frames (five for the spiral) and submits
the measurement, in 1.5 to 3.4 s. An AI agent wrote that script. Claude, working as a coding agent under my
direction, designed each measurement, rehearsed it on simulated specimens and in unscored sandbox sessions on the
server, and made the scored runs. During a run no language model is called.

A fab's CD-SEM works the same way: an engineer writes a recipe and the tool runs it. Here the agent was the
engineer, and it wrote sixteen recipes within two days of the kickoff.

What the protocols do that a careful operator would also do:

- Turn the scan by 2 to 3 degrees so that a straight edge crosses the pixel rows, and average along it (the
  slanted-edge principle). That gives an edge position much finer than a pixel from one frame.
- Image buried structures (the spiral, the bond pad under passivation) at 30 kV with the backscatter detector.
- Correct astigmatism from three frames before measuring.

## Findings about the twin

The write-up reports two things I found in the simulator while rehearsing. The largest: the server draws tilted
views with depth in steps of 1/16 um, which stripes every tilted face. The stripes are contours of depth, so the
shift between the stripes of two parallel faces is their height difference. I used that as a ruler for the two
height tasks and say so plainly: it measures the renderer and says nothing about a real specimen.

![The same wall on the public page and on the server, and the trench whose two faces carry shifted stripes](fig_stripes.png)

## Why this approach fits, and when it works best

A task scores `1000 q exp(-t/500)`: a second costs about 2 points, and there is one attempt. A language model
that decides each step would spend seconds per step. So the agent's work is moved in front of the clock, and the
timed part is a script.

This works best under the conditions of this challenge:

- **The quantities are known beforehand.** Sixteen, each with a protocol that could be rehearsed.
- **A faithful simulator is public.** With no practice task, every protocol was rehearsed on a local copy with the
  truth known. Three rehearsals of 128 unseen specimens per task gave 2048 of 2048 each; a fourth found one
  miss, since repaired. With the rounding to the
  simulator's steps switched off, 518 sandbox sessions on the server stayed within tolerance, the worst answer a
  quarter of its tolerance; those figures say how accurate the protocols are.
- **Time is scored and a miss cannot be retried.** The protocols check their own readings, and some refuse a
  specimen outside the range they were rehearsed on.

It works less well for a seventeenth quantity, or for a structure outside the sizes rehearsed: the reader refuses
a task it has no protocol for, and several protocols have a stated range (for example cladding heights of 0.75 to
2.75 um). An agent that looks at each frame and reasons is more general there, and under this score it spends
seconds, and so points, on every step it reasons about.

The next step I would take is in the main README under "Future work": the protocols as a toolkit that an LLM
adapts before a run, with a fast decision model picking among them during it.

## Run it

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[test]"
.venv/bin/python -m pytest -q
export SEMTWIN_API_KEY="$(cat /path/to/your/operator.key)"
.venv/bin/python -m semhunt.run lens-diameter --um --dry        # checks the task, the reader and the line; submits nothing
```

A real run is one attempt per operator (`--um --i-understand-one-attempt`). See the
[main README](../../README.md#run-it).

## Disclosure

All work was done after the kickoff on December 15, 2026. Claude (Anthropic) wrote the code and ran the
experiments as a coding agent under my direction. The organizers' public simulator page (Virtual SEM, by Diogo
Aguiam and Joana Santos, INL) was read and run locally to rehearse; it is not redistributed here. Every scored
answer was measured during its own run.
