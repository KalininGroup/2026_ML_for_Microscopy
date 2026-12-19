# How to reproduce Travel Limits

[Overview](../README.md) · [Controller](../code/focus_first.py) · [Experiments](../results/focus/comparison.csv) · [Matched controls](../results/agreement/overall.csv)

## The operator's decision

A stigmator correction changes the shape and orientation of the beam. A sharp edge in one direction may come from the sample itself. Moving focus can change how that edge looks. Here the controller uses the change in directional contrast as a second opinion on a neural step.

1. Acquire the initial image. Move along focus in one-step increments while the weaker-direction Fourier score improves. Probe the opposite direction if needed. Keep enough requests to return to the best measured setting.
2. At the first local peak, use the measured focus bracket if both neighbours are available. For each of four resolutions, form the log energy ratios of horizontal to vertical gradients and the two diagonal gradients. Average each ratio across resolutions in log space. Subtract the minus-focus vector from the plus-focus vector.
3. Map this two-component difference into stigmator coordinates. The [training code](../code/angular.py) uses the singular value decomposition of a cross-moment matrix to fit an orthogonal transform. It can handle rotation and reflection. Each training volume has equal weight.
4. Predict the required offsets from two differences of 18 features, each relative to the measured peak. The [regressor](../code/learn.py) uses two tanh layers of 64 and 32 units. It learns all three offsets from recorded training brackets. The agreement rule uses only the two stigmator outputs. Clip each to ±2 and round. Take a nonzero initial step only if its sign matches the mapped optical cue. Evaluate the two proposals from the same bracket and execute permitted steps one axis at a time.
5. Search each stigmator locally, even when the initial jump was vetoed. Recheck focus. Repeat until stable or the return reserve prevents a further move. The common finishing logic can test a reversible correction, probe asymmetric focus loss, and return to the strongest measured multiscale score if affordable. These measured, charged steps are part of the controller.

For example, run `python -I -B explain.py`. At volume 14, seed 325, starting two focus steps off target, the network proposes −2 on X and +1 on Y after clipping. The cue vetoes X and permits Y. A later focus probe finds the expert setting on request 13. This is one successful example on the most difficult volume. The [interactive replay](../Replay.html) also shows where the method fails.

## Fair comparison

The evaluator knows the starting offset. The control routine observes the current image features, its own relative moves, measured history and remaining budget. A step changes focus, X or Y by one or two grid units. Each request counts, including the first image, repeated visits, intermediate moves, returns and attempted exits. An exit produces no usable image. STOP consumes no frame. A successful episode must end at the exact expert setting. Passing through it does not count.

The starting distribution is uniform over each volume's recorded settings, including the optimum. The 25,346 starts exhaust these grids. This is a reproducible surrogate for random offsets. No operator-start distribution was measured. Larger grids do not receive more weight in the main result. The public simulator extends a grid by two synthetic steps in each direction for this replay. A move farther out terminates the trial. A strict success disqualifies a trajectory that used any extrapolated frame, retaining all starts in the denominator. The agreement policy used at least one such frame in 20.68% of date-held-out runs. The strict score cannot predict how a hardware controller would respond to a different image.

The [earlier studies](earlier/Protocol.md) explored step limits. The [focus study](focus/Protocol.md) permits one- or two-step actions in every arm. The [comparison table](../results/focus/comparison.csv) reports these arms separately. An older shifted-window boundary diagnostic used a different support and is excluded from this table. The dataset edge has no physical meaning as an instrument travel limit.

## Robustness and uncertainty

| Test relative to the earlier controller | Result with agreement |
|---|---|
| Date held out, 25 requests | +3.74 points in exact stops. Leave out any one date from the comparison and the gain ranges from +2.19 to +5.12 points. |
| Equal weight per date instead of per volume | +4.96 points. The change on 8 October was −2.74 points. |
| Three training seeds separately | +4.57, +3.56 and +3.11 points. Exact scores were 84.33%, 84.28% and 84.10%. |
| Date and magnification both withheld | +4.68 points over 33 volumes. Seven volumes lack magnification metadata. |
| Single-axis grid travel | 27.06 to 24.90 units on average. Two-unit commands fell from 5.82 to 4.64 per run. Grid units differ between volumes. |

Nine of the 21 full date models hit the 480-epoch cap. Retaining only fits without that warning gives 84.08% versus 80.27%. The warning subset gives 84.38% versus 80.85%. Every date retains at least one seed in each subset. These are post hoc diagnostics, not grounds to discard a training run. See [training logs](earlier/training.csv) and [stability check](../stability.py).

For the [noise panel](../results/focus/noise_summary.csv), sample 16 starts per volume and seed 325. For each noisy condition, use two reproducible draws per start with fresh noise at each acquisition. The corresponding clean subset is smaller than the full benchmark. Gaussian noise at 2 and 8 gray levels gave 83.75% and 82.89% versus 77.34% and 78.20%. The Poisson perturbation gave 82.42% versus 77.11%. This synthetic test does not model charging, drift, hysteresis or the measured detector noise of a second SEM.

## What explains success and failure?

The earlier controller moves from a focus bracket around the start. The new controller finds a focus peak before predicting a stigmator jump. Several later decisions also differ. To isolate the approval rule, I compared four possible masks at the same pivot, allowing or skipping each of the two proposed jumps. The [matched protocol](agreement/Protocol.md) keeps the joint mask frequencies within each volume, training seed and pair of absolute step lengths. For each setting, average the possible outcomes using these measured frequencies. This estimates what random reassignment would achieve without changing the mix of proposed magnitudes. It is an offline comparison and cannot guide the live controller.

The matched average was 83.64%. Agreement reached 84.24%. Holding subsequent search directions fixed reduced the difference to about 0.37 points. Among 120,172 accepted nonzero steps, 18,742 increased their axis error. Reassignment would give about 21,971 adverse moves at the same average count. The evaluator used the target after replay to classify these steps. The policy never saw that target. See the [independent count](../results/agreement/independent.json).

Across 76,038 start and seed combinations, 7,533 failures of the earlier policy became successes and 4,375 successes became failures. Agreement missed 14,513 times. The evaluator classified 6,639 misses as strict local maxima on the six-neighbour search score, 277 as visits to the expert setting followed by departure, 392 as exits and 7,205 as other misses. These counts give more weight to larger grids. They do not have the same denominator as the 84.24% volume mean. Local peaks describe the endpoint. They do not prove why the controller failed. [Per-volume failures](../results/focus/failures.csv)

## Reproduction levels

The commands below assume Python 3.12 and the packages pinned in the root. Run them from the extracted root. Leave assertions enabled.

```sh
python -I -B explain.py
python -I -B reproduce.py --volume vol_24 --seed 326 --rule jump2
python -I -B reproduce.py --volume all --split dual --seed 325
python -I -B reproduce.py --volume all --split volume --cap 50
python -I -B refit.py vol_17
python -I -B control_test.py
python -B code/tests.py
```

* Replay compares exact command bytes, cost, extrapolated frames and outcomes against the stored logs. The 25-request date and volume splits include seeds 325, 326 and 327 for agreement, jump2 and combined. Use seed 325 for deterministic optical controls, the joint exclusion split and the 50-request date check.
* Refit rebuilds one date network and one separate experimental stopping classifier and verifies all orientation fits. Library and CPU differences can affect iterative training. The shipped arrays make inference independent of retraining.
* The matched test replays four masks and their fixed-direction counterparts, including duplicate outcomes where the proposed step was already zero. It checks 1,400,168 logical paths in a temporary directory. The smoke tests compare online decisions with archived-prefix logic on synthetic observations.
* The PPO scores use the challenge author's trained policies and the published five volume folds. The volume folds mix dates. The original evaluator recorded actions, including STOP. For [common accounting](efficiency/Protocol.md) I charged the initial frame and at most cap minus one movements. A trajectory without STOP times out unless it exited. Success agreed with the original evaluator. [Saved results](ppo/results.json) reproduce the supplied 25 and 50 targets. The bundle checks derived paths and excludes private checkpoints. It cannot retrain the author's agent.
* To rebuild raw features, use [this SEM-FASTGym revision](https://github.com/zzy-kevin/SEM-FASTGym/tree/95d5048c8623050ba747a8a16940952c23c87350) and [version 1.0 of the data](https://doi.org/10.5281/zenodo.25042491). Replace REPO and DATA with their local folders. DATA contains volumes.csv. The following regenerates a full feature grid and 448 stress paths. Omit `--full` for the central focus line only. Use `--volume all` for all 40.

```sh
python -I -B raw_check.py REPO DATA --volume vol_17 --full
```

Use [the external directions guide](external/README.md) to verify the feature on the separate DeepFocus dataset. Future validation needs specimen IDs, a new fenced-off session, measured operator starts and timing on an instrument. The present results do not establish specimen independence or stabilization time.
