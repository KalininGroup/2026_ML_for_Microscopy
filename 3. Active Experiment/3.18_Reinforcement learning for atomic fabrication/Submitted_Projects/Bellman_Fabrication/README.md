# Solve it, don't learn it: Bellman-optimal control for atomic fabrication in AtomFab Gym

**Microscopy Hackathon 3, challenge 3.18: Reinforcement learning for atomic fabrication.**
Sakibul Islam Sazzad, University of Central Florida (solo, student team).

An electron beam moves silicon dopants through graphene one Si–C exchange at a time. Each beam
command is intended, unintended (the Si lands on another neighbour), a miss, or damage (the episode
fails), and the probabilities depend on the exposure (1–3 units) and on the struck site. Every
AtomFab observation already contains that rate table (`site_rates`). So the process is a fully known
Markov decision process, and the best policy can be **computed** instead of learned from samples.

This controller solves the finite-horizon Bellman equation by exact value iteration over every Si
configuration reachable within the look-ahead, at every decision, from the observation alone. It
maximizes P(exact completion) − λ_e·E[exposure] − λ_a·E[actions]. The same value function also
forecasts the episode's success probability before the first beam command.

## Results (hybrid JAX MD backend, the challenge's own `evaluate`, paired starts and random streams)

| Task | Controller | Exact completion [95% CI] | Damage | Exposure | Actions | Paired test vs ours (ours-only / theirs-only, p) |
|---|---|---|---:|---:|---:|---|
| trimer | **Bellman (ours)** | 0.930 [0.89, 0.96] | 0.070 | 5.55 | 2.91 | – |
|  | library graph planner | 0.935 [0.89, 0.96] | 0.065 | 6.05 | 2.75 | 2 / 3, p = 1 |
|  | dose-aware | 0.880 [0.83, 0.92] | 0.120 | 5.00 | 2.44 | 11 / 1, p = 0.0063 |
|  | greedy | 0.730 [0.66, 0.79] | 0.220 | 6.24 | 6.24 | 47 / 7, p = 2.3e-08 |
|  | random | 0.040 [0.02, 0.08] | 0.625 | 18.74 | 9.61 | 179 / 1, p = 2.4e-52 |
| periodic trimer | **Bellman (ours)** | 0.935 [0.89, 0.96] | 0.065 | 5.05 | 2.53 | – |
|  | library graph planner | 0.935 [0.89, 0.96] | 0.065 | 5.04 | 2.52 | 0 / 0, p = 1 |
|  | dose-aware | 0.935 [0.89, 0.96] | 0.065 | 5.04 | 2.52 | 0 / 0, p = 1 |
|  | greedy | 0.825 [0.77, 0.87] | 0.105 | 6.71 | 6.71 | 27 / 5, p = 0.00011 |
|  | random | 0.055 [0.03, 0.10] | 0.450 | 22.32 | 11.31 | 176 / 0, p = 2.1e-53 |
| islands | **Bellman (ours)** | 0.920 [0.87, 0.95] | 0.080 | 5.04 | 5.04 | – |
|  | library graph planner | 0.920 [0.87, 0.95] | 0.080 | 5.04 | 5.04 | 0 / 0, p = 1 |
|  | dose-aware | 0.920 [0.87, 0.95] | 0.080 | 5.04 | 5.04 | 0 / 0, p = 1 |
|  | greedy | 0.920 [0.87, 0.95] | 0.080 | 5.04 | 5.04 | 0 / 0, p = 1 |
|  | random | 0.015 [0.01, 0.04] | 0.525 | 24.40 | 12.44 | 181 / 0, p = 6.5e-55 |

200 paired episodes per task. Same starts and per-decision random streams for every controller (evaluation seed 845319).

- **Completion.** Exact value iteration reaches 0.93, 0.935 and 0.92 completion on the three tasks.
  It significantly beats greedy on both trimers (47 vs 7 and 27 vs 5 discordant episodes;
  p = 2e-8 and 1e-4) and dose-aware on the bent trimer (11 vs 1, p = 0.006). It ties the library's
  risk-weighted graph planner everywhere. The exact optimum and the best heuristic agree, so this
  table is effectively the **ceiling** any learned agent can reach on these tasks under this rate law.
  The starter's Q-learners reach 9/16 and 4/16 on the bent trimer.
- **Exposure.** On the bent trimer it uses 8% less exposure than the planner (5.55 vs 6.05 units)
  for the same completion. It takes slightly more actions, because it prefers 2-unit exposures
  where 3 units risk more damage. Pricing exposure higher (λ_e from 0 to 0.03) hardly changes the
  plan (5.55 to 5.58 units, figure 2): the optimum is already exposure-lean, since damage is what
  costs completions.
- **It knows its odds.** With λ = 0, the value function at the first decision is the controller's
  own forecast of P(success): 0.948 against 0.93 observed on the bent trimer. With small costs it
  forecasts 0.944 against 0.935 (periodic trimer) and 0.933 against 0.92 (islands, horizon-6 value
  plus the hop-distance terminal value). An operator can therefore judge a start before
  irradiating it (figure 3).
- **No training data.** There are no training samples, no reward shaping and no seeds to tune. The
  rate table is the model. Q-learning in the starter notebook needs 1,536 beam commands per fit and
  reaches 9/16 (shaped) and 4/16 (sparse) on the trimer (starter README, same evaluation seed).

## Method (`s01_evaluate.py`)

1. **State.** The set of Si sites, the actions left and the exposure left. Si atoms are
   indistinguishable for completion, as in the environment's check.
2. **Reachable states.** A breadth-first search from the current configuration finds every
   configuration reachable within the horizon H, where one Si moves one hop per command (only onto
   unprotected carbon).
3. **Value iteration.** For h = 1…H,
   V_h(S) = max over (Si i, neighbour j, exposure e) of
   [p_int·V_{h−1}(S with i→j) + Σ_k p_un/m·V_{h−1}(S with i→k) + p_miss·V_{h−1}(S) − λ_e·e − λ_a],
   with damage worth 0 and the target worth 1. Unintended landings are spread uniformly over the
   other free neighbours, exactly as the simulator samples them; when there are none, they count
   as a miss. The rates p are the observation's `site_rates[j, e−1]`, so sensitive sites are handled
   automatically.
4. **Act.** Take the first action of the optimal plan, then observe and re-solve.

Settings: H = 18 for the trimers (the whole action budget) and H = 6 for the two-island task, whose
4-Si state space is larger. When the horizon is shorter than the remaining budget, an unfinished
configuration is not worth 0, because it still has actions left. It gets r^d instead: the chance of
completing its d remaining hops before any damage, with retries. Without this terminal value, the
short horizon pushed the islands plan toward damaging high exposures (0.885 completion, below
greedy's 0.92, in a first run). With it, the plan uses 1-unit exposures and ties the baselines. λ_a = 0.001; λ_e = 0.002 unless stated. A decision takes about 1 s for
the trimer (about 1,800 states) and about 2 s for the islands (about 6,600 states) on one CPU core.

The only function in the code is `policy(obs)`, because the Gym evaluation API takes a callable.
Everything else is a flat script.

## Figures

- `figures/fig1_completion.png`: exact completion with 95% Wilson intervals, per task and controller.
- `figures/fig2_tradeoff.png`: completion against exposure on the bent trimer, for the baselines and
  our λ_e sweep.
- `figures/fig3_forecast.png`: the value function's forecast against observed completion.

## Run it

```bash
git clone https://github.com/glorenz1/atomfab-gym && pip install -e "atomfab-gym[notebook,physics]"
python s01_evaluate.py trimer 200                  # ours + random, greedy, dose_aware, planner
python s01_evaluate.py periodic_trimer 200
python s01_evaluate.py islands 200
for l in 0 0.01 0.03; do python s01_evaluate.py trimer 200 $l nobase; done   # exposure-price sweep
python s02_figures.py
```

`results/report_*.json` are the full reports from `evaluate`, with every episode, frame and metric.
`bellman_atomfab.ipynb` shows the tables and figures.

## Limits

- The controller is exactly optimal for the synthetic exchange law that the observation reports.
  The hybrid backend adds JAX MD relaxation and site checks on top of that law. If a real
  instrument's rates differ, they would have to be estimated first; the planner itself does not
  change.
- The islands task uses a shorter horizon (6) with an approximate terminal value.
- Exact enumeration grows with the number of Si atoms. Six or more dopants (the hexagon preset)
  would need a heuristic value or Monte Carlo tree search on top of the same model.

## Credit

AtomFab Gym is by Gregory Lorenz (MIT). The baselines, the evaluation and the hybrid backend are
the library's, used unchanged. My code is MIT.

All work was done during the official hackathon window (December 15–17, 2026).
