# When an SEM sharpness score steers the search away from focus

[Explore results by date](Results.html) · [Protocol](SEM.md) · [All nine policies](sem/audit.csv) · [Per-volume scores and failures](sem/recheck.csv) · [Research sources](Sources.md)

A controller can reach the expert setting and then move away because it finds a sharper-looking neighbor. At the expert setting in four of the 40 SEM-FASTGym volumes, at least one adjacent position had more single-scale gradient energy. This happened in four of the six fields where gradient search had previously failed every sampled start. In the other two, the expert setting was a local maximum. A bad objective cannot explain every failure.

We changed the score used for the last local search. At each of four Gaussian pyramid levels, add the mean squared horizontal and vertical Sobel gradients, then take the natural logarithm. Average the four logs. It uses the same acquired image at each scale. This measure ranked the expert setting at the global maximum in **40 of 40 recorded volumes**. The original score did so in 34. This is a retrospective measurement on the observed grids. It is not proof of optimal physical focus.

## What changed when we isolated the score?

We started every controller from every recorded position, including the origin. A test date stayed out of the learned model's training set. Every start had a 50-image limit and hard travel limits. Each number in the percentage column gives every volume equal weight. The count column gives each starting point equal weight. Large grids contain more starts.

| Policy | Mean exact stops across volumes | Correct out of 25,346 | Mean images |
|---|---:|---:|---:|
| Original gradient search | 32.11% | 8,471 | 28.67 |
| Original hybrid | 61.57% | 16,531 | 28.99 |
| Multiscale search alone | 68.84% | 16,979 | 33.23 |
| Learned corrections then multiscale search | **80.82%** | **20,335** | **29.13** |

**A better score alone beat the old hybrid.** With that same score in both arms, adding the two learned corrections gained 11.97 percentage points across volumes. On 4,987 starts only the combined policy succeeded. On 1,631 starts only multiscale search succeeded. The combination improved 31 volumes, tied on four and regressed on five. It won six of seven date groups. On August 27, the exception, it scored 40.5% versus 62.2% for multiscale search without learning.

The new hybrid still missed 5,011 starts. Of those, 4,616 stopped after a sweep with no improvement and 395 reached the search's budget guard. A local search can stay at the right answer if it gets there and still fail to reach it from somewhere else. This is the next problem to solve.

## How strong is the result?

The original hybrid failed the comparison against the strongest new single method. The multiscale hybrid exceeded the stated five-point gain and date-count criteria. The rule about wrong stops adds no independent evidence when every hard-clamp episode ends at an explicit stop. We tested on previously examined volumes. The zeros and the need for a better objective were known before this extension. Label the result exploratory.

Nine methods used the same starts. Additional controls include parabolic moves rounded to the lattice, two-step then one-step search, two random jumps, probes without corrections, and correction sequences assigned to a different start by a seeded permutation. The last one is an offline negative control with access to another recorded start. It is not a deployable controller. The search arms share a cap, not a fixed number of images actually acquired. These are not the complete upstream tuned baselines. This run uses the hard clamp only. The earlier 32-start margin experiment is [separate](../control-study/README.md).

The training split uses the day recorded in [volumes.csv](../control-study/volumes.csv). The data card names ten specimens but gives no map of which volumes share a physical specimen. This leaves potential overlap. Volume counts, images, dates and starting points must not be interpreted as independent specimen counts. No hardware was tested.

## Checks and reproducibility

The fast evaluator reproduces both original 1,280-start trajectory sets, including commanded and observed moves. A separate path check covers the original gradient search for every one of the 343 and 1,331 starts in volumes 01 and 14. We then used the original SEM-FASTGym evaluator on raw images for **all 101,384 episodes** in the four main rows. Each outcome, final coordinate and image count agreed. The native run caches per-image features by exact pixel bytes. The fast simulation uses grid lookup for the environment. The policy receives paired image information and motion, never the offset label. The data include no microscope latency or hardware safety assessment.

Run `python -I -B audit_sem.py` in this folder with Python 3.12. This reads the compressed per-start tables and the native totals, then regenerates the score tables. The assertion of per-start equality runs in `official.py` during the native run. To repeat from source, create an empty analysis folder and copy the four Python scripts there. Set `TSROOT` to the absolute path of the Travel Limits checkout. Follow [the controller environment instructions](../control-study/README.md). Place the extracted [SEM-FASTGym V1.0 data](https://doi.org/10.5281/zenodo.25042491) in a sibling folder named `sem_fastgym_v1`. Run each file with `python -I -B` in order.

1. `all_grid.py` refits seven models and writes the nine policy traces as start, landing, final position, count and stop reason. It verifies the old sampled paths.
2. `simcheck.py` runs the two full-grid path comparisons.
3. `official.py` repeats the four main policies through the simulator. The replay will stop on any disagreement.
4. `audit_sem.py` recomputes the tables. Keep the original data and code checksums for comparison. [Local protocol record](SEM.lock.json).

Zhang et al. supplied the underlying SEM-FASTGym images and grid data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [simulator source](https://github.com/zzy-kevin/SEM-FASTGym/tree/95d5048c8623050ba747a8a16940952c23c87350) and [MIT notice](../benchmark/screen/evidence/upstream/LICENSE) accompany the project. This analysis derives new scores and simulated trajectories.
