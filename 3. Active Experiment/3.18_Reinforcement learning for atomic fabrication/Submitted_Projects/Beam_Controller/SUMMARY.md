# How close can a beam controller get? Planning, learning and the physical ceiling of Si-dopant fabrication in graphene

**Team:** Zero One · **Authors:** Neuhauser Roman, Kausel Christoph, Pak Vsevolod, Gogri Dhanish Nilesh · Microscopy Hackathon 3, challenge "Reinforcement learning for atomic fabrication"

**Abstract.** We build ten silicon-dopant structures in simulated graphene (AtomFab Gym, hybrid JAX-MD backend), from a 3-Si bent trimer to an 18-Si loop. Our controller is a graph-neural-network Double DQN distilled from a risk planner. On a fresh evaluation seed it completes 90.7 % of builds (greedy 74.5 %, dose_aware 86.9 %), and one checkpoint transfers to unseen targets. It does not beat the planner that taught it, and an exact dynamic programme shows why: on the trimer at most 95.1 % is achievable, and both are within a point of it.

## 1. Problem

A beam command selects a Si atom, one of its three carbon neighbours and a dose of 1 to 3 units. The outcome is an intended exchange, an unintended exchange, a miss, or damage, which ends the build as a failure. Damage has probability .008/.016/.035 per dose at ordinary sites (.01/.025/.06 on the two targets that use the gym's "stochastic" rate table) and .23/.32/.42 at "sensitive" sites. There is no wait or repair action, so 100 % is unreachable. We use ten targets with random starts, nine of them with protected and sensitive sites; five are our own designs (four_dimers, zigzag_wire, triple_ring, ring_chain, coronene_halo), up to an 18-site loop on a 7×6 sheet. Starts are 2 to 6 hops from the target.

## 2. Approach

**Risk planner.** The rate of every outcome is part of the observation. Value iteration gives the probability that a Si atom reaches each target site undamaged; atoms are matched to sites optimally and every command is scored by one-step lookahead.

**Our model (`ours_graph_q_survival`).** A message-passing GNN over the lattice (3 layers, about 21k parameters) scores each legal command. Weights are shared across sites, so one checkpoint runs on any sheet and target. It is trained as a Double DQN on a sparse completion reward with potential-based shaping, with a large-margin imitation term toward the planner and Q initialised to the planner's score.

## 3. Results on a fresh evaluation seed

Exact completion in %, 1024 paired episodes per target, mean of 3 training seeds, no retraining or tuning. One evaluation is accurate to about ±2 points. Accuracy (% of target sites filled), damage rate (%), exposure and commands are means over the ten targets.

| Controller | Mean of 10 targets | Trimer | Coronene halo | Accuracy | Damage rate | Exposure | Commands |
|---|---|---|---|---|---|---|---|
| random | 1.0 | 3.8 | 0.0 | 46.3 | 71.0 | 34.5 | 17.3 |
| greedy | 74.5 | 70.2 | 60.5 | 93.7 | 20.9 | 11.9 | 11.9 |
| dose_aware | 86.9 | 87.4 | 81.6 | 97.4 | 13.0 | 9.6 | 5.4 |
| planner (gym) | 90.8 | 94.4 | 85.6 | 97.8 | 9.1 | 10.2 | 5.6 |
| **ours** | **90.7** | 94.1 | 85.4 | 97.9 | 9.0 | 10.2 | 5.9 |
| risk planner (ours, no learning) | 90.8 | 94.2 | 86.0 | 97.9 | 8.9 | 10.0 | 5.8 |

Our model halves greedy's damage rate with half the commands and is 3.8 points above dose_aware at 5 % more exposure. Failures are damage events, plus about 2 % of builds on the coronene halo that end otherwise; budgets do not bind. It ties its teacher on every target. It does not minimise exposure: the reward has no exposure term, and it uses more exposure than dose_aware on all ten targets. Trained jointly on four targets, a single checkpoint reaches 91.1 % on them and 87.6 % zero-shot on four unseen ones (planner 89.4 %, dose_aware 84.2 %).

## 4. The physical ceiling and the exposure trade-off

The trimer can be solved exactly by dynamic programming over all 1771 Si configurations. The best achievable completion is 95.1 %. Maximising completion − price × exposure gives the exact frontier:

![Exact completion-exposure frontier on the bent trimer](runs/pareto/trimer.png)

It has two main operating points: a safe detour around the sensitive sites (95.1 % at 6.0 units) and the short route past them (89.9 % at 5.2 units). One exposure unit saved costs about 6 points of completion. The risk planner sits on the safe point, our model and the gym planner within noise of it, dose_aware near the cheap one; greedy (74.0 % at 6.7 units) is off the plot. Dose 2 is the efficient dose; dose 1 strays, dose 3 damages.

## 5. What the rewards do

Same GNN, 3 seeds; exact completion in %, trimer / hexagon (development seed).

| Reward | Risk-planner teacher | dose_aware teacher | No teacher |
|---|---|---|---|
| survival (ours) | 93.6 / 88.3 | 86.7 / 84.2 | 85.9 / 40.8 |
| survival + exposure price | 93.8 / 89.2 | 83.9 / 82.9 | 86.2 / 81.5 |
| shaped (dense) | 93.4 / 89.2 | 86.6 / 84.6 | 92.1 / 85.2 |
| sparse | 93.8 / 89.2 | 83.9 / 83.2 | 80.6 / 68.6 |

- With a good teacher the reward hardly matters; imitation dominates.
- Without a teacher the reward decides everything: the dense reward reaches 92.1 % on the trimer, the sparse one 80.6 %.
- A mediocre teacher can hurt: with the dense reward it is worse than none on the trimer (86.6 % against 92.1 %). With the sparser rewards it mostly still helps (hexagon, survival: 84.2 % against 40.8 %).
- Shaping without a cost per command gives no pressure to finish (hexagon: 41 % at 2.7 times the exposure); an exposure price repairs it.
- On our own, larger targets reinforcement learning alone is not enough. Without a teacher the dense reward reaches 64.8 % on four_dimers and 56.5 % on zigzag_wire, the survival reward 29.4 % and 27.2 %, with seeds between 0 % and 86 %; dose_aware reaches 88.3 % and 85.9 %. With the planner as teacher both rewards reach 91 % and 89 %.

## 6. Limitations

- The rate table is synthetic, not calibrated physics; damage is a terminal random draw.
- Learning adds no completions over the planner, only a model that transfers, and unevenly: 78.6 % on the coronene halo, below dose_aware (81.6 %).
- In 11 of the 30 per-target fits, including all seeds on triple_ring and ring_chain, checkpoint selection kept the starting network, which is the planner's score: there our model is the planner prior, not a trained network.
- The exact ceiling is computed for the trimers only.

**Reproducibility.** Code, executed notebook and result tables are in the repository (see README). Training: 4000 beam commands per target (scaled for large targets), seeds 17 to 19. Development evaluation: 256 paired episodes; final test: 1024 on an unused seed.
