# v13 plan: a model-free reinforcement-learning stop rule

Written before any v13 number. Post-hoc like v2–v12; CPU only, saved v5 runs.

## The decision problem as reinforcement learning

One episode is one region at one tolerance. State: the view set held (BSE low always) and
the pool's measurement on it. Actions: accept, abstain, or buy a missing view. Rewards (as
losses): λ · c per view bought (c in units of the region's BSE-low cost, λ = 0.01), 1 for an
accepted estimate outside the tolerance, 0.2 for abstaining. At most three views can be
bought, so the horizon is finite.

The v4/v5 stop rule (`decision_v4.dp_policy`) is already **model-based** RL: it learns a
reward model (the specimen-bias error model, p_good) and a transition model (how the seed
spread u changes when a view is added) from the training rows, then plans exactly with the
Bellman equation. v13 tests the **model-free** alternative: learn the action values directly
from the training episodes. Every training region has all 8 view sets measured, so every
action's outcome is observed and no simulator or importance weighting is needed.

## Candidates (pool of 25 = v5 runs; λ, losses and training rows unchanged)

| Candidate | Stop rule |
|---|---|
| **pool** (v5, reference) | model-based: error model + exact dynamic program |
| **pool-RL1** | fitted Q-iteration, state features log(tol / u) |
| **pool-RL2** | fitted Q-iteration, features log(tol / u) and the cross-view drift \|f(S) − f(BSE low)\| / tol |

Fitted Q-iteration (batch RL), on the fold's cross-specimen rows only:
- Accept critic: L2 logistic regression (C = 1) of "within tolerance" on the features, over
  every training region, view set and tolerance; Q(accept) = 1 − P(within). If the rows hold
  one class only, P is the Laplace-smoothed rate. Q(abstain) = 0.2.
- Continuation, backwards from the four-view set: for each step S → S + v, a ridge regression
  (α = 1) of the fitted value V(S + v) = min over actions at S + v, on the features at S;
  Q(buy v) = λ · c + that prediction. V(S) = min of the action values.
- Deployment: at each step take the lowest-valued action; views missing from a group (other
  microscopes) cannot be bought.

Hypothesis, stated now: the critic has no shared-specimen bias term (the v4 model's τ), so it
is expected to be overconfident on a new specimen; RL2 asks whether the cross-view drift
(the AsCast views disagree by 6–20 pp) carries the bias signal instead.

## Selection, tests, adoption (as v6–v12)

Selection: training-row loss (1 per wrong stop, 0.2 per abstention, three tolerances, fitted on
the other training specimen). The lowest wins; it must beat the pool by more than 0.2,
otherwise the pool stays. The pool must reproduce v5 (3 / 4 / 6 accepted, 0 wrong; other
microscopes 46 / 0, 29 / 1, 18 / 0).

Tests: held-out 12 regions, other-microscope test (crop variant, 125), 5 / 7.5 / 10 pp.
Replication: B and E seeds 5–9, nothing re-selected. The pick replaces the v5 pool only if it
makes no more wrong stops than the pool at every tolerance on the held-out regions, the other
microscopes and the replication, and accepts more held-out regions in total (main test).

Code: `combine_v13.py`; outputs in `results_v13/`.
