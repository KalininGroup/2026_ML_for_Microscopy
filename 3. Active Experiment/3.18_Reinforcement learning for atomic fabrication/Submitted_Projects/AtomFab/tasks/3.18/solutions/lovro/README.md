# 3.18 AtomFab: risk-aware expectimax planner for Si-in-graphene fabrication

**Result.** The planner reuses the rate table the observation already publishes and adds one learned quantity, the hybrid MD rejection rate.
* On the three presets small enough to solve exactly (dynamic programming over all configurations), it reaches the **provable optimum**.
* On the hybrid JAX MD backend, with 200 fresh paired trials, it builds the target
  * **190/200** times on the trimer, against 9/16 for the starter's shaped Q learner in its README;
  * **189/200** times on the six-site hexagon, where the starter's Q learner manages 1/500;
  * **176/200** times on our own fenced hexagon, against 166 for the built-in graph planner and 136 for greedy.

Submission archives (each verified by `python fabrication_policy.py` after a clean extraction):

| Archive | Target | Trials | Evaluation seed |
|---|---|---:|---|
| `submission/fabrication_fenced_hexagon_200.zip` | our design: hexagon fenced by damage-sensitive carbons, stochastic rates | 200 | 20261216 (fresh) |
| `submission/fabrication_hexagon_200.zip` | six-site hexagon preset | 200 | 20261216 (fresh) |
| `submission/fabrication_trimer_200.zip` | bent trimer preset | 200 | 20261216 (fresh) |
| `submission/fabrication_trimer_16_official_seed.zip` | bent trimer, the starter's own setting | 16 | 845319 |

The archives come from the unmodified starter notebook with only the EDIT cells changed. `make_notebook.py` writes
`submission_*.ipynb` from `ext/atomfab/src/hackathon/starter.ipynb`, and `executed_*.ipynb` are the executed copies.
Settings: hybrid backend, 1,536 training interactions, training seed 17, and the graph planner baseline switched on.
The shaped and sparse rewards give identical agents because the policy does not learn from the reward (see below).
The "policy" and "sparse" rows are therefore the same controller.

## Method (`risk_planner.py`)

The environment publishes `site_rates[site, dose] = (P intended exchange, P slip to another neighbour, P damage, P miss)`.
Damage ends the episode, a miss leaves the state unchanged, and a slip moves the silicon to a random free neighbour. Those
are exactly the simulator rules (`assembly.py`, `training_transitions.py`). So the problem is a known stochastic shortest-path problem.
The planner chooses the command minimising the expected cost-to-go:

```
Q(slot, dest, dose) = [ dose + w_a + F·p_term + p_ex·(1−p_md)·V(after exchange) + p_slip·(1−p_md)·E V(after slip) ] / (1 − p_miss)
p_term = p_damage + (p_ex + p_slip)·p_md        (failure: damage, or the hybrid MD check rejecting the swap)
V(config) = min-cost assignment of silicon atoms to target sites, where entering site s costs
            min_d (d + w_a + F·p_term(s, d)) / p_ex(s, d)     (expected exposure and risk per successful hop)
```

* `F = 80` exposure units is the price of a failed build, `w_a = 0.3` the price of a command. Both were tuned on separate tuning seeds (`sweep.py`).
  Larger F trades exposure for completion; the gain levels off above F ≈ 80.
* **Training** (`RiskPlanner.train`, on the hybrid env the notebook passes in) estimates the MD rejection probability
  `p_md`, binned by how many Si neighbours the moved atom will have, with ε-greedy exploration. In 1,536 hybrid steps the MD check
  rejected **0 of about 1,300** swaps, so the shrunk estimate is ≈ 0.1 %. The physics backend accepts every synthetic swap on these
  targets, and the model reduces to the published rate table.
* Sensitive sites (damage 23–42 % per attempt) are entered with the dose that minimises risk per successful hop.
  Paths route around them when a detour is cheaper than the risk.

**Optimality check (`exact_dp.py`, `optimum.py`).** For targets with ≤ 80,000 configurations, value iteration over every
configuration gives the policy that maximises P(exact build).

| Target | DP optimum (expected exact / 500) | Risk planner (sampled) | DP policy (sampled) |
|---|---:|---:|---:|
| trimer | 475.7 | 478 | 479 |
| periodic trimer | 478.5 | 478 | 478 |
| two islands | 473.7 | 473 | 473 |

The planner matches the optimum within sampling noise. On these three targets no controller can do meaningfully better.

## Results

**Hybrid JAX MD, official notebook harness, 200 paired trials, fresh evaluation seed 20261216.** Columns: exact builds,
mean accuracy, trials with damage, mean exposure, mean actions.

| Target | Controller | Exact | Accuracy | Damaged | Exposure | Actions |
|---|---|---:|---:|---:|---:|---:|
| trimer | **risk planner** | **190** | 97.8 % | 10 | 6.32 | 3.42 |
| | graph planner | 188 | 97.5 % | 12 | 6.42 | 3.00 |
| | dose-aware | 174 | 95.3 % | 26 | 5.20 | 2.49 |
| | learned exposure | 171 | 95.2 % | 29 | 5.82 | 2.12 |
| | greedy | 144 | 87.5 % | 40 | 6.55 | 6.55 |
| | random | 5 | 31.3 % | 122 | 19.66 | 10.05 |
| hexagon | **risk planner** | **189** | 97.9 % | 11 | 10.47 | 5.36 |
| | graph planner | 187 | 98.1 % | 13 | 10.72 | 5.23 |
| | dose-aware | 177 | 97.2 % | 23 | 10.08 | 4.97 |
| | learned exposure | 168 | 95.2 % | 32 | 11.66 | 3.92 |
| | greedy | 134 | 89.5 % | 51 | 13.04 | 13.04 |
| | random | 0 | 39.2 % | 125 | 35.85 | 18.11 |
| fenced hexagon (ours) | **risk planner** | **176** | 95.9 % | 24 | 8.62 | 8.45 |
| | graph planner | 166 | 96.1 % | 34 | 7.50 | 7.23 |
| | dose-aware | 150 | 95.1 % | 50 | 7.23 | 6.28 |
| | greedy | 136 | 91.2 % | 64 | 6.63 | 6.63 |
| | learned exposure | 118 | 88.5 % | 82 | 11.04 | 4.30 |
| | random | 0 | 52.2 % | 196 | 17.08 | 8.68 |

Official 16-trial trimer setting (seed 845319): risk planner 13/16, greedy 14/16, graph planner 13/16, learned exposure 12/16, and the starter's
shaped Q learner 9/16 (from its README). Sixteen trials cannot separate the top controllers; at 200 and 500 trials greedy falls far behind.

**Fast backend, 500 paired trials, fresh seed 20261216** (`evaluate.py`). Each cell gives exact builds · damaged trials · mean exposure.
This backend is the hybrid one without MD relaxation. No swap was ever rejected and the per-action random streams are paired, so in a
development check it reproduced a hybrid trimer run exactly (195/200 on both, seed 845319, before F was tuned).

| Target | Risk planner | Exact DP | Graph planner | Dose-aware | Greedy | Random |
|---|---|---|---|---|---|---|
| trimer | 478 · 22 · 6.07 | 479 · 20 · 6.20 | 470 · 30 · 6.30 | 442 · 58 · 5.41 | 362 · 98 · 6.72 | 19 · 305 · 19.95 |
| periodic trimer | 478 · 22 · 5.52 | 478 · 22 · 5.52 | 478 · 22 · 5.52 | 478 · 22 · 5.52 | 412 · 37 · 7.35 | 26 · 202 · 23.81 |
| hexagon | 457 · 43 · 11.03 | — | 454 · 46 · 11.08 | 425 · 75 · 10.41 | 347 · 118 · 13.33 | 0 · 306 · 34.99 |
| two islands | 473 · 27 · 5.22 | 473 · 27 · 5.22 | 473 · 27 · 5.22 | 473 · 27 · 5.22 | 473 · 27 · 5.22 | 3 · 222 · 27.02 |
| joined rings (10 Si) | 444 · 56 · 12.83 | — | 444 · 56 · 12.81 | 444 · 56 · 12.82 | 407 · 70 · 19.12 | 0 · 270 · 55.54 |
| fenced hexagon | **428** · 72 · 8.05 | — | 414 · 86 · 7.57 | 363 · 137 · 7.15 | 333 · 167 · 6.43 | 0 · 486 · 17.39 |

**The starter's learners on the same 500 trials** (`qlearn_compare.py`, shaped reward, notebook hyperparameters):

| Target | Shaped Q, 1,536 steps | Shaped Q, 20,000 steps | Learned exposure | Risk planner |
|---|---:|---:|---:|---:|
| trimer | 273 | 455 | 424 | **478** |
| hexagon | 1 | 3 | 382 | **457** |
| fenced hexagon | 0 | 0 | 262 | **428** |

The tabular Q learner keys on the exact silicon configuration. With six atoms the state space is far too large for it to
generalise, and 13× more training does not help. Planning on the published dynamics needs no state coverage.

## Failure analysis and limitations

* **Residual failures are damage events.** For the risk planner, failed exact builds equal damaged trials in every table above; it never runs out of budget. Greedy and random also fail on budget. On the small targets this is
  irreducible: the exact-DP optimum itself fails about 5 % of trimer and island starts. Some hops have to go through sensitive sites,
  where damage is 23–42 % per attempt, or through normal sites at 0.8–3.5 % per attempt.
* **Fenced hexagon (our target).** It is designed so that four of the six first-shell entry sites, and their outer neighbours, are
  damage-sensitive. The remaining 12 % failures are damage while crossing the fence. The optimum is unknown: the state space is too large for exact DP.
  One known approximation is that the assignment heuristic ignores atoms blocking each other's paths through the two safe gaps (36, 41). Adding blocking to the path costs
  (option `blocking=True`) *hurt* (154 vs 167/200), because it overestimates congestion that resolves itself. A 2-ply expectimax
  gave no gain either (254 vs 256/300 on tuning seeds).
* **The planner is model-based**: it trusts `site_rates`. In this simulator these are exact. On a real microscope they would have
  to be estimated online, for example with Beta posteriors per site and dose updated from observed outcomes. The same Q formula would then
  use posterior means. The hybrid MD check never rejected a swap here, so the learned `p_md` term had no effect on these targets.
* Synthetic exposure units have no conversion to beam dwell; this is a property of the Gym, not of the planner.

## Reproduce

```bash
cd t3.18 && source ../ext/atomfab/.venv/bin/activate     # Python 3.11 venv with -e "src[notebook,physics]"
python evaluate.py fenced_hexagon 500 fast 512 20261216  # fast paired comparison vs baselines (+ exact DP when small)
python optimum.py trimer 500 20261216                    # exact optimum over the same starts
python qlearn_compare.py trimer,hexagon,fenced_hexagon   # starter learners on the same trials
python make_notebook.py fenced_hexagon 200 20261216      # official notebook → submission_*.ipynb, then:
jupyter nbconvert --to notebook --execute submission_fenced_hexagon_200_20261216.ipynb --output executed.ipynb
```

The hybrid notebook runs take about 2–4 min each on the laptop CPU. The archives are written to `t3.18/runs/…/fabrication.zip`,
copied to `submission/`, and the run folders were moved to scratch afterwards.
