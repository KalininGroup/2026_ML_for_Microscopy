# 3.18 Reinforcement learning for atomic fabrication

> **In one sentence:** when the simulator's structure is known (the chances depend only on the kind of site and the exposure), 18 counts learned from the agent's own shots suffice to plan as well as the kit's planner: 94.2 % exact builds after 1536 shots (mean of 20 trainings) against its 94.3 %; the best possible is 95.1 %. The kit's Q learner (53 to 55 %) is not given this structure, so it is not a like-for-like rival. The open problem is a real beam, whose chances depend on position and drift.

| | |
|---|---|
| Status | Solved for small patterns (3-4 atoms), where our agent learns to equal the kit's planner, which knows the beam. No better than that planner on larger ones |
| Answer file | [`submission/fabrication.zip`](submission/fabrication.zip) (1 MB): the star target, the trained agent, its evaluation plan and recorded results. Extracted, `python fabrication_policy.py` replays all 1000 recorded attempts (the kit's own check, 6 min on CPU) and they are identical. It has no separate sparse-reward or exposure agent, which the starter notebook has, because our method is not its learner |
| Data | AtomFab Gym, the organisers' simulator; its beam probabilities are synthetic |
| Checked by a microscopist of the team | The agent assumes that the chances of the four outcomes (exchange, stray, damage, nothing) stay the same from shot to shot, for the same kind of site and exposure. On a real microscope this most likely breaks first because the outcome depends on where exactly the beam lands near the atom; chances that change during a session are possible but less likely |
| Please check first | How far from the aimed point does a real beam land, and how much does this change the chances? |

## The problem
A focused electron beam can make a silicon atom swap places with a neighbouring carbon atom. Repeating this, one can build small patterns, atom by atom. Each shot may also send the atom to the wrong neighbour or damage the lattice, which ends the attempt. The task: build a chosen pattern with few failures and little exposure (the electron dose spent, counted in the kit's exposure units: 1 to 3 per shot).

## What we did
1. **The best possible result** (`exact.py`). For a small pattern we compute the perfect strategy exactly, over every arrangement of the atoms and every remaining budget. Every agent is measured against it.
2. **The agent** (`learner.py`). It does not know the probabilities. It counts what each exposure did on ordinary and on sensitive sites (18 numbers in all), and plans with them. While learning, it plans with a random draw from what it believes, so that it also tries what it is unsure about.
3. **Our own target** (`submit.py`). A star of four silicon atoms. Its three arms close the way to the centre, so the order of the moves matters.

The usual route learns the value of every arrangement by trial. That needs many shots, which are expensive on a real microscope; learning a few probabilities and planning with them needs far fewer.

## Results
**The kit's three-atom pattern**, 2000 attempts with the same starts for all. Learning agents: mean of 20 trainings (lowest to highest):

| Controller | Shots to learn | Exact builds | Ended by damage | Mean exposure (units) |
|---|---|---|---|---|
| Best possible (knows the beam) | - | **0.951** | 0.049 | 6.1 |
| **Ours** | 1536 | **0.942** (0.915-0.951) | 0.057 | 6.7 |
| Ours | 48 | 0.905 (0.780-0.952) | 0.093 | 7.3 |
| Kit's Q learner, environment's reward | 1536 | 0.527 (0.346-0.652) | 0.222 | 11.2 |
| Kit's Q learner, notebook's reward | 1536 | 0.551 (0.374-0.641) | 0.205 | 11.0 |
| Kit's Q learner, environment's reward | 30 000 | 0.859 (0.623-0.913) | 0.090 | 8.2 |
| Kit's Q learner, notebook's reward | 30 000 | 0.866 (0.608-0.920) | 0.091 | 7.9 |
| Kit's planner (knows the beam) | - | 0.943 | 0.058 | 6.3 |
| Kit's greedy | - | 0.727 | 0.200 | 6.7 |

**The kit's learning agent depends strongly on the training**, so one or five trainings are not enough to judge it. After 30 000 shots most trainings reach about 0.89, but three of 20 with each reward stay between 0.61 and 0.76. The kit has two slightly different rewards, the one built into the environment and the one of the starter notebook; within this spread they do equally well. An earlier version of this page gave 0.896 for it, the mean of the first five trainings with the first reward; the same five with the second reward give 0.865. Our own value did not change (0.943 with five trainings).

**Our star**, everything in the kit's molecular dynamics environment, 200 attempts:

![A build and the comparison](result.png)
*Top: one build in four shots. Bottom: how the attempts end for each controller. Ours, the best possible and the kit's planner overlap within the error; the third training is weaker.*

- **Five failures in a hundred cannot be avoided** on the three-atom pattern: that is the beam's damage under perfect play.
- **Sixteen attempts cannot rank controllers.** On the kit's 16 attempts greedy looks best; on 2000 it is the worst of its three.
- **Which reward works?** Tested with the kit's Q learner on the three-atom pattern. Paying only for the finished build gives 0.15 after 1536 shots; paying each step towards the target gives 0.45; the notebook's seven-term reward 0.54 (five trainings each, so differences below about 0.1 mean little). An extra penalty for damage does not clearly help, because damage already ends the attempt.
- **Sparing the beam and building well do not conflict here:** the best strategy hardly changes when exposure is made expensive.

**Larger patterns** (`matched.py`, 1000 attempts): six atoms, ours 0.916 against 0.909 for the kit's planner; ten atoms, 0.901 for both. On small random patterns ours is slightly **worse** (0.826 against 0.836). No gain to claim.

## Why we believe it
- The reference is exact, not another heuristic: no agent can beat it except by chance: the highest single training is 0.952 against 0.951, inside the noise of 2000 attempts.
- All controllers are compared on the same starting positions, not those used in training.
- The numbers are in `results/`: every training (`trainings.json`), the rewards (`rewards.json`), and the recorded screen output for the kit's controllers and the larger patterns (`recorded_output.txt`).
- The agent saved for submission was fixed before its results were seen. Reloaded from the saved files, its 200 attempts replay identically.

## Limits and open doubts
- **The 94 % holds only in the simulator.** There the chances depend only on the kind of site and the exposure. On a real microscope the outcome most likely depends on where exactly the beam lands near the atom, says a microscopist of the team; our agent does not know this position. We did not test it.
- **Our agent is told more than the kit's Q learner:** which sites are sensitive, and which outcomes exist. Part of the gain comes from this knowledge.
- **The probabilities are synthetic and never change.** A real beam drifts and the lattice changes (possible but less likely to matter first, says the microscopist). What was learned yesterday may be wrong today. We did not test this: the first question is how the agent does if damage doubles after training.
- **1536 shots are not always enough.** The three trainings on the star gave 82.0, 84.0 and 74.5 %.
- **200 attempts leave ±5 %** on the star, so a ranking among the best three is not possible.
- **On some patterns there is nothing to win:** on the kit's second target all controllers reach 0.941.
- The three-atom scores come from the fast simulator; on 16 attempts per controller the two simulators gave identical results. The Q learner with 30 000 shots was trained in the fast one.

## How to run it
CPU. Clone the [kit](https://github.com/glorenz1/atomfab-gym), run `pip install ".[notebook,physics]"` in it, and create `outputs/3.18/` at the repository root. In this folder:

| Command | Gives | Time |
|---|---|---|
| `python small.py` | best possible and kit's controllers | 100 s |
| `python trainings.py` | learning agents of the table, 20 trainings | 40 min with 2 processes |
| `python learner.py` | learning curve, 48 to 1536 shots, five trainings | about 10 min |
| `python rewards.py` | comparison of rewards | not measured |
| `python gaps.py 40`, `large.py`, `price.py` | random and larger patterns | not measured |
| `python submit.py` | training and archive for the star | about 45 min |
| `python submit.py verify ../../outputs/3.18/fabrication` | replay of the saved agent | 2 min |
| `python figure.py` | the figure; needs `outputs/3.18/fabrication/`: run `submit.py` first, or extract `submission/fabrication.zip` there | 5 s |

Run for this page: `trainings.py` (its first five trainings repeat the earlier runs exactly), `small.py` (same numbers), `submit.py verify` (200 of 200 identical) and `figure.py`. `notebook.ipynb` shows a build, a failure and the comparisons.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- AtomFab Gym, G. Lorenz (MIT licence).
- The idea "learn what the beam does, then plan" is not new: [Schwarzer et al.](https://doi.org/10.1002/admi.202400998) did it with one atom on a **real** microscope. We add several atoms whose order matters, damage inside the plan, and an exact reference.
- Effect of the reward in simulated graphene: [Vasudevan et al. 2021](https://arxiv.org/abs/2104.11635).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
