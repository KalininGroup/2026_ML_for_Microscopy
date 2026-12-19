# Agent guidelines

## Planning phase

Keep all Python files empty, including notebooks, tests and package
initializers. Limit additions to Markdown, empty Python placeholders,
datasets and CSVs. Do not add executable examples, setup files, workflows,
generated outputs or environments. Begin implementation only when the
user explicitly requests it.

Check the working tree before editing. Preserve unrelated changes and
original data. Verify that every Python file is zero bytes before handoff.
No runtime checks are available during this phase.

## When implementation begins

Keep each method in its own module. Before changing any shared behavior,
identify its owner, existing callers and the reason an extension will not
suffice. Capture current behavior in a regression test, make the smallest
necessary change and check affected callers. Report remaining risks.

| Planned owner | Dependencies to check |
|---|---|
| contracts.py | Adapters, controllers and evaluator share action and observation definitions |
| adapters/ | Evaluator and notebooks rely on relative positions and delivered frames |
| evaluation.py | Controllers, reports and benchmarks depend on consistent accounting |
| data_tools/ | Training and evaluation depend on frozen splits and dataset identity |
| controllers/ | Preserve earlier baselines so comparisons remain reproducible |

## Evaluation rules

- Use focus Z, stigmator X, stigmator Y in that order. The default action set
  has STOP and single-axis moves of ±1 or ±2 grid increments.
- Give the policy images, episode-relative positions, past actions, and
  remaining budget. Keep expert centers, ground-truth offsets, file paths,
  specimen identifiers, future frames and simulator internals with the
  data or evaluator code.
- The initial image costs zero moves and counts as one image. Every move
  request costs one move, including a revisit or exit. Count only delivered
  frames as images. Record whether STOP came from the policy or the budget.
- Freeze starts and seeds before comparing controllers. Split by group
  before cropping, pairing or augmenting. Fit models, feature transforms
  and stopping thresholds on development groups. Use verified specimen
  IDs for unseen-specimen claims. Label acquisition-date and upstream
  volume holdouts according to their respective grouping.
- Record split, simulator revision, dataset digest, seed, boundary mode
  and motion budget with each run. Keep wrong stops and exits in results.
  Distinguish the native upstream acquisition budget when reproducing it.
- Keep raw images, weights, large caches and generated runs out of Git.
  Keep coding agents in the development workflow and numerical inference
  in the microscope control loop.
