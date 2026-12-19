> **OLDER VERSION, kept for the record (16 Dec 2026): the first factory run.** Its `find_particles` and `raster_count` are the factory's own, before an AI coding agent changed them outside the factory. The submitted skills, the later versions and the full account are one folder up: [../README.md](../README.md). Scores below belong to this older version only (0.905 on seeds 1-3, 0.934 on 201-210); never quote them as results of the submitted skills (0.942 on seeds 701-705). The three other skills here are byte-identical to the submitted ones.

# 3.13 Skill factory (F1, 16 Dec)

`factory.py` gives Claude (`claude-opus-5-5`, through `claude -p`, no tools) the task text, the API notes and the results of its own experiments. Each step it either writes a measurement
("probe") or a skill. `bench.py` runs it on the simulated microscope and returns what happened; forbidden calls are refused. The best skill is kept. The finished skills in `skills/` are plain
Python using the vendor API and call no LLM. Every call, token count, probe and test is in `logs/*.jsonl`: 34 LLM calls, 648,960 input tokens as logged (cached input may not be included), 354,200 output tokens, 61 min of LLM time.
Starting points: `start/` (swarm P2's autofocus, Lovro's aperture skill); the other three skills were written from nothing.

Score: `python -m mlm3.skills skills --port P`. Per skill: share of passes / (1 + mean seconds / 300), averaged over five skills. Run on an Apple M5 laptop; a slower machine scores a little lower.

| skill | development seeds 101-104 | default seeds 1-3 | unseen seeds 201-210 | mean time |
|---|---|---|---|---|
| tem_autofocus | 4/4 | 3/3 | 10/10 | 5 s |
| eucentric_height | 4/4 | 3/3 | 10/10 | 3 s |
| center_c2_aperture | 4/4 | 3/3 | 10/10 | 2 s |
| find_particles | 4/4 | 3/3 | 9/10 | 17 s |
| raster_count | 4/4 | 2/3 | 9/10 | 17 s |
| **score** | | **0.905** | **0.934** | |

Organisers' example skills: 0.193. The default seeds and 201-210 were never used while building the skills.

**By hand:** the `"task"` label (and `"instrument"`) was added to three skills, because the scorer files a skill under it. No logic was changed.

**Weak points.** `raster_count` counts too many (about 8 % on average over 13 unseen cases); both failures are over-counts just past the limit. `find_particles` passed development only on its 14th step, misses
very thin needles by design, and its passes are often narrow (F1 score 0.62-0.95). Simulator only; nothing here was tried on a real microscope. The factory was moved between two computers once, repeating its probes.
