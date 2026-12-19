# Challenge 3.2: an agent-written operator for the SEM defect hunt

Entry of team "Brenden" (Brenden Ferland, University of Connecticut) for problem 3.2, Universal SEM Defect Hunt
Agent, of the ML for Microscopy Hackathon 3. This folder is the entry point for this challenge; the code is shared
with my entry for problem 3.3 and lives in the same repository.

**Result.** First on the [public leaderboard](https://virtual-sem-hackathon.bracara-photonics.com/leaderboard), with 8965.15 of 9000 points (December 17, 2026, 5:45 PM EST:
18 teams entered, 11 have scored, the next has 8937 and the best human team 8529). Three agent operators each ran the nine scoring tasks once on
December 16 and all 27 answers were accepted ([screenshot](leaderboard-20261216-1012-teams.png)). The
sidewall-angle task scored 996.21, the best of the five teams that have solved it.

![One scored run: alignment from read-outs, three frames for the astigmatism, a survey, the answer](demo_run.gif)

*One scored run, as the video shows it: the frames are the run's own, untouched.*

| | |
|---|---|
| Two-page write-up | [summary.pdf](summary.pdf) ([source](summary.md)) |
| Video (under 3 minutes) | https://youtu.be/37Is3j3YeVQ |
| Narration of the video | [narration.md](narration.md) |
| Code | [`src/semhunt/`](../../src/semhunt/): the nine protocols are in [`solvers/`](../../src/semhunt/solvers/), the microscope handling in [`scope.py`](../../src/semhunt/scope.py) |
| Full description, scores per task, checks | [main README, section "Challenge 3.2"](../../README.md#challenge-32-defect-hunt) |
| Lab record | [`HANDOFF.md`](../../HANDOFF.md) |

## What controls the instrument

A script operates the Virtual SEM digital twin through its API: it sets the gun, lenses, stigmators, stage and
scan, reads the panel and the frames, and submits the answer. An AI agent wrote that script. Claude, working as a
coding agent under my direction, designed a measurement protocol for each task, rehearsed it on thousands of
simulated specimens, repaired what failed, and made the scored runs. During a run no language model is called.

Production SEMs in a fab already work this way: an engineer writes a recipe and the tool runs it. Here the agent
was the engineer, and it wrote nine recipes within two days of the kickoff.

![The four steps of a run](fig_steps.png)

1. Align the column from the panel read-outs, with three control writes and no image.
2. Survey at low magnification with settings that do not charge the specimen.
3. Correct the hidden astigmatism from three frames.
4. Measure at a pixel size the judge accepts and answer from that view.

A run takes 10 to 28 calls and 1.3 to 5 s of counted time.

## Why this approach fits, and when it works best

A task scores `1000 q exp(-t/900)`: about 1.1 points are lost for every second on the server's clock, and a
language model needs seconds to decide each step. An agent that reasons between actions would spend its score on
thinking. So the agent's work is moved in front of the clock, where time is free, and the timed part is a script.

This works best under the conditions of this challenge:

- **The tasks are known beforehand.** Nine kinds of defect, each with a protocol that could be rehearsed.
- **A faithful simulator is public.** Every protocol was rehearsed on a local copy with the truth known for each
  specimen, thousands of runs a night. The last four rehearsals, 128 unseen specimens per task each, had no miss
  in 4608 runs, and specimens drawn from outside the generator's ranges gave 960 of 960 after two repairs.
- **Time is scored.** Where speed matters, a rehearsed script is hard to beat.

It works less well when a task is new or a specimen is far from anything rehearsed. A fixed script can then only
refuse the task, or answer and record that a check did not pass. An agent that looks at each frame and
reasons is more general there, and under this score it spends seconds, and so points, on every step it reasons about.
The parts that would not carry over to a real SEM are listed in the write-up under "Limits".

The next step I would take is in the main README under "Future work": the protocols as a toolkit that an LLM
adapts before a run, with a fast decision model picking among them during it.

## Run it

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[test]"
.venv/bin/python -m pytest -q
export SEMTWIN_API_KEY="$(cat /path/to/your/operator.key)"
.venv/bin/python -m semhunt.run particle-find --practice -n 3   # practice runs: zero points
```

Scoring runs, the local test bed and the safety checks are described in the [main README](../../README.md#run-it).

## Disclosure

All work was done after the kickoff on December 15, 2026. Claude (Anthropic) wrote the code and ran the
experiments as a coding agent under my direction. The organizers' public simulator page (Virtual SEM, by Diogo
Aguiam and Joana Santos, INL) was read and run locally to rehearse; it is not redistributed here. Every scored
answer was measured during its own run.
