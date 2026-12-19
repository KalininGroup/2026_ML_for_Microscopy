# A learned correction before local search

[Open the replay offline](Replay.html) · [Executed notebook](Control%20study.ipynb) · [Protocol](Protocol.md) · [Per-volume scores](controller-results/fields.csv) · [All starts](controller-results/episodes.csv)

The controller needs to stop at the reference focus and both stigmator settings within 50 images. A field can look sharp and still be one grid step off. The simulator scores the final stop. The initial image costs one acquisition, as does each probe, correction, return or blocked move.

**Use paired images to get close, then check the result locally.** Request images one focus step below and above the current setting. A 64-tree regressor compares directional image gradients at four scales and predicts a three-axis correction. Apply at most two corrections, then compare sharpness on either side of each axis. The control loop sees images, relative motion and the remaining budget. Training uses the allowed volumes' labelled offsets. The loop cannot read the test optimum, absolute position, file name, volume ID or magnification.

## Which starts changed?

Each cell below counts exact stops on the **same 1,280 starts**, 32 per volume. The margin permits synthetic images up to two steps beyond the sampled grid. A clamp keeps each axis inside the grid. The same 40 volumes occur under both splits. A date test keeps all volumes from one date out of training. A date is a proxy for acquisition conditions. The metadata cannot establish specimen separation.

| Controller | Volume folds, margin | Date groups, margin | Volume folds, clamp | Date groups, clamp |
|---|---:|---:|---:|---:|
| Local gradient search | 425 | 425 | 427 | 427 |
| Adapted Ong | 44 | 44 | 44 | 44 |
| Adapted MAPFoSt | 118 | 136 | 113 | 133 |
| Paired trees alone | 68 | 65 | 64 | 61 |
| Trees then local search | **880** | **819** | **869** | **798** |

On the volume split with the margin, both searches succeeded on 379 starts. Only the hybrid succeeded on 501. Only local search succeeded on 46. Neither succeeded on 354. The hybrid improved the total by 455 stops, or 35.5 percentage points. It used 26.89 images on average versus 29.30 for local search. In 647 runs it stopped correctly by image 25, versus 53 for search. These are counts from the 50-image traces. A separate 25-image policy could behave differently.

**The failure to inspect first** is August 27. In the replay choose **See August 27**. All five policies missed all 64 starts on volumes 16 and 17. With the date held out and the margin enabled, the hybrid made 58 wrong stops and left the allowed region six times. Both volumes have 10,000× magnification. This observation alone cannot identify the cause. The aggregate gain does not make the controller safe for autonomous use.

| Hybrid evaluation | Correct | Wrong stops | Area exits | Mean images | Net gain over search |
|---|---:|---:|---:|---:|---:|
| Volumes, margin | 880 | 390 | 10 | 26.89 | +35.5 pp |
| Dates, margin | 819 | 448 | 13 | 28.88 | +30.8 pp |
| Volumes, clamp | 869 | 411 | 0 | 27.48 | +34.5 pp |
| Dates, clamp | 798 | 482 | 0 | 29.29 | +29.0 pp |

The hybrid passed the recorded decision rule in each setting. It exceeded the strongest standalone method by at least five percentage points and made fewer wrong stops. It won all five volume folds and six of seven date groups with both motion rules. On the volume split with the margin, it improved 34 volumes and tied on six. The protocol asks about fold-level performance. Individual volumes can regress under clamping.

## What the simulation establishes

We used the supplied evaluator and volume folds with a fixed sample of starts. We added date holdouts and a second motion rule. The gradient policy has no fitted parameters, so its trajectories are reused for date comparisons. There are 23,040 stored trajectories, with repeated starts and fields. These are dependent observations. The project had already inspected earlier studies on this dataset.

The learned-only arm allows up to five corrections. The hybrid allows up to two before local search. The comparison tests complete policies. It does not isolate a single component or prove that the corrections beat every alternative initialization. MAPFoSt and Ong use our fixed lattice adaptations and 24 interior calibration pairs per training volume. The trees use all eligible training pairs. Test acquisition budgets match. Training budgets differ. There is no full upstream tuned comparison or trained DeepFocus baseline here. See [settings](Protocol.md), [training code](learn.py), [controls](controls.py) and [trajectory scorer](compare.py).

[Valency MCP searches](Searches.json) cover [DeepFocus](https://pubmed.ncbi.nlm.nih.gov/38296974/) and [sharpness assessment](https://pubmed.ncbi.nlm.nih.gov/21050212/). Paired focus probes have prior art. A useful next experiment would compare the hybrid with a matched random initialization and a tuned paired controller on independently identified specimens, then measure motion and time on hardware.

## A separate test of the original travel guard

We first reproduced all 1,536 archived trajectories for the unchanged policy, reversal and retry under clamping. The original actor saw all eight fields during training. It does not enter the held-out comparison above. We moved one wall at a time and kept the starts matched across wall distances within each face. Starts can recur under multiple faces. Each of the 12 settings has 1,696 cases, equally distributed across the eight fields.

| Steps from wall to reference | No guard | Reverse | Move on a different axis |
|---|---:|---:|---:|
| 0 | 41.4% | 63.1% | 64.3% |
| 1 | 65.4% | 84.8% | 76.0% |
| 2 | 68.0% | 84.7% | 77.6% |
| 4 | 68.4% | 84.8% | 77.8% |

Our prediction failed. Only two fields showed a larger gain from reversal at four steps than at zero. We required six. A sideways step slightly outscored reversal at zero. That does not establish equivalence. At four steps the gain from reversal came with more wrong stops, 6.1% versus 5.2%. [Plan](Wall-plan.md) · [Summary](wall-results/summary.csv) · [Faces](wall-results/fields.csv).

## Reproduce the comparisons

From this directory use Python 3.12 without optimization. These commands require only the standard library. They verify the recorded paths, counts, matched starts and partitions, then regenerate the summaries and replay. They do not reconstruct predictions from pixels.

```sh
python -I -B compare.py
python -I -B paired.py
python -I -B wall_check.py
python -I -B replay.py
```

For inference, get [SEM-FASTGym V1.0](https://doi.org/10.5281/zenodo.25042491). Point the environment variable `SEM_DATA` at the extracted directory containing `volumes.csv`. Use a full checkout. In a clean Python 3.12.12 environment install [the controller dependencies](requirements.txt). The benchmark uses the included training features and calibration arrays. It verifies their hashes and fits a new model for every split. Output directories must be new.

```sh
python -m pip install -r requirements.txt
python -I -B benchmark.py ../new-controls
python -I -B compare.py ../new-controls
```

To reconstruct those arrays too, use a separate copy of the checkout that omits the `features` and `fit` folders. Run `python -I -B optics.py` and `python -I -B controls.py` before the benchmark. The [input manifest](Lock.json) covers the arrays, training and evaluation programs, baseline code and metadata. Exact numeric hashes can depend on the platform. Keep originals for comparison.

For the wall experiment use a **separate** Python 3.12.12 environment and the pilot's [requirements](../benchmark/evidence/sem/requirements.txt). Use the same data directory. [Wall manifest](Wall-lock.json).

```sh
python -m pip install -r ../benchmark/evidence/sem/requirements.txt
python -I -B walls.py ../new-walls
python -I -B wall_check.py ../new-walls
```

Data, extracted features and trajectories derive from Zhang et al., SEM-FASTGym V1.0, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Upstream source and simulator](https://github.com/zzy-kevin/SEM-FASTGym/tree/95d5048c8623050ba747a8a16940952c23c87350) · [MIT notice](../benchmark/screen/evidence/upstream/LICENSE). A design critique before these runs prompted the paired controls and a check of start matching within each face. All results are from simulation.
