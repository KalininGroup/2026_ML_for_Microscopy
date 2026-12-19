# Do learned corrections earn their cost?

[Compare the seven budgets offline](Compare.html) · [Plan](Protocol.md) · [Frozen hashes](protocol.lock.json) · [Decision](results/decision.json) · [All methods](results/totals.csv) · [Paired changes](results/deltas.csv) · [By date](results/dates.csv)

At **25 images**, the hybrid reached the expert focus and both stigmator settings in **69.18%** of trials, compared with **64.93%** for the same search alone. We averaged success within each volume, then gave all 40 volumes equal weight. The **4.25 percentage point** gain fell short of five. Four dates improved where the plan required six. Removing 31 October changed the gain to **−0.95 points**. Both shuffled controls cleared the required contrast, but the overall decision was negative.

![Exact stops and paired change on each held-out date](budget.svg)

## What changes a decision?

On a new specimen I would test the unit-step hybrid against the selected search. If the limit is flexible, compare it with the tuned search at 30 images in this simulator. It reached 72.69%, the first tested search budget to meet or exceed the primary hybrid’s 69.18% at 25. It fell short of the secondary hybrid’s 79.07%. The 15-image result suggests testing short runs on new specimens. The sample of budgets cannot establish the fewest images needed. Each budget has its own search selection.

| Cap | Search | With learned corrections |
|---:|---:|---:|
| 10 | 5.84% | 11.68% |
| 15 | 18.77% | 47.91% |
| 20 | 36.03% | 58.13% |
| **25** | **64.93%** | **69.18%** |
| 30 | 72.69% | 79.05% |
| 40 | 74.38% | 81.11% |
| 50 | 74.43% | 81.12% |

The gain at 25 was **2.44 points smaller** than at 50. The equal-date estimate at 25 was +3.65 points, with a descriptive t interval of −11.99 to +19.28 and a two-sided sign-flip fraction of 0.5625 over 128 patterns. Seven acquisition dates may share specimens. These measures describe sensitivity to dates. Millions of simulated episodes do not create millions of independent samples.

### Accounting at 25

| Counts pooled across 25,346 starts | Search | Hybrid |
|---|---:|---:|
| Correct after completing the search | 9,293 | 10,320 |
| Correct when stopping to respect the budget | 6,794 | 7,513 |
| Wrong stop | 8,764 | 6,573 |
| Left the allowed area | 495 | 940 |
| Truncated | 0 | 0 |
| Mean image charges, equal volume weight | 22.64 | 23.30 |
| Within one step per axis, equal volume weight | 79.88% | 87.79% |

The hybrid rescued 5,364 starts and spoiled 3,618. For 4,162 starts at least two steps from each face, it lost **7.14 points**. On the other 21,184 it gained **6.40 points**. The pre-run starting position defines these groups. Conditioning instead on whether either controller visited the synthetic margin also changes the sign, but this depends on their actions. Neither comparison establishes a causal mechanism. When the search had to complete its sweep for success to count, the gain fell to 0.84 points. At least one policy encountered a synthetic frame on 21,621 starts, with +6.07 points there and −4.76 points on the remaining 3,725. These groups can differ in difficulty.

Under the distance-sensitive charge the primary gain stayed positive at 25 (+2.42 points). We reused the camera-selected schedules. The hybrid fell from 35.70% at 20 to 17.21% at 25 as the schedule changed. Treat this as a check of direction, since we did not tune for this other cost.

### A stronger baseline changes the conclusion

The training dates always selected four scales and steps of two then one at 25. A correction uses two offset focus images and a three-axis prediction from 64 extremely randomized trees. The controller can repeat this once. Both arms remember every sampled score and pay to move back. Each cap uses its own training-only choice from 12 searches. We assigned the same choice to both arms. We did not tune the search separately for the hybrid.

| Secondary pair at 25, fixed unit step | Search | Hybrid |
|---|---:|---:|
| Full resolution | 28.61% | 61.10% |
| Blur without decimation | 42.45% | 72.44% |
| Half resolution | 52.77% | 77.55% |
| Four scales | 59.23% | 79.07% |

The four-scale unit-step pair gained 19.85 points on average and improved six dates. The unit-step hybrid had the highest exact rate among image methods at every tested cap from 20 through 50. Its hybrid also outperformed the primary hybrid. Selecting this pair after inspecting the table would change the question. It is a candidate for a fresh test. The gap between blur and decimation also cautions against attributing all benefits to smoothing.

After inspecting the sweep we compared the fixed unit-step hybrid against the selected search at 25. This [exploratory contrast](results/posthoc.csv) gives **+14.14 points** (79.07% versus 64.93%), with 5,997 paired wins and 2,344 losses. The unit-step hybrid averaged 19.81 images and exited 262 times. Six dates improved. On 27 August it lost 26.82 points. This changes two parts of the controller at once. Rebuild the table with `python -I -B margin-study/posthoc.py`. The table was outside the original analysis plan.

The shuffled jump arms exited on 14,405 and 9,650 starts respectively. Passing these controls does not isolate the information in the images. Even the training-selected search can lose to a fixed schedule. At cap 20 the unit-step four-scale search achieved 41.03% against its 36.03%.

Two tuned upstream algorithms used the same training dates and 96 starts per training volume. At 25, hill climb reached 4.05% with charged camera moves and 9.60% under its query harness. Coordinate sweep reached 14.36% in both. Unlike the cached search, the adapter charges for repeat queries. The charged adapter moves to each requested setting and returns to the answer, without adding our budget guard. Hill climb ran out of budget on 22,275 starts with charges and 19,957 under the query harness. These are implementation-specific outcomes. We did not retrain the upstream five-fold RL agent or compare the full suite.

## A benchmark check that needs no pixels

The simulator reports whether a move lies outside the recorded cube. The target is its midpoint. This diagnostic knows possible widths 7, 9 and 11. Only this diagnostic reads the flag to choose actions. The image policies receive no boundary status, absolute coordinates, volume ID or magnification as decision inputs. They can still see synthetic pixels near an edge.

1. For each axis, move from the initial reference by increasing even offsets until the first outside reading. Test one step back. This gives the distance r to the positive face. The largest overshoot is two steps, permitted by the default margin.
2. On the first axis, probe one candidate width back from that face, starting with seven and increasing by two. The first outside reading identifies the width. This takes h − 2 probes for half-width h.
3. Subtract h from each face distance and move to that relative position. Stop.

For distances r₁, r₂, r₃ the total image count is **h + 6 + Σ floor(rᵢ / 2)**, including the initial image and final move. The maximum is 4h + 6. Only the far negative corner in each 11-wide cube needs 26. The two failures at cap 25 are in volumes 14 and 15. The first tested cap that covers every start is 30. This closed form was derived after scoring. [The independent count check](geometry.py) matches every one of the 177,422 flag runs. The [native simulator replay](results/native_interface.csv) confirms the 25-image outcome on all starts, with repeated renders memoized and every move charged.

For a new benchmark, withhold boundary metadata from policies, vary the expert position within the recorded range and evaluate on separate specimens. The counting rule has no demonstrated value for focusing a real microscope.

## Reproduce

From the repository root with Python 3.12 and NumPy 2.2.6, leave `SEM_WORK` unset. The scripts rebuild the tables, compare 720 sampled native outcomes, check the boundary calculation and regenerate the explorer. No download is needed.

```sh
python -I -B margin-study/analyze.py
python -I -B margin-study/geometry.py
python -I -B margin-study/explore.py
```

For a full replay use the [controller environment](../control-study/requirements.txt) and the [40 recorded volumes](https://doi.org/10.5281/zenodo.25042491). In PowerShell, from the repository root, set `SEM_DATA` to the extracted folder containing `volumes.csv`. Use a new work folder. Existing caches and episode files may be reused if present. Run with assertions enabled.

```powershell
$env:TRAVEL_ROOT = (Get-Location).Path
$env:SEM_DATA = 'D:\SEM-FASTGym-V1'
$env:SEM_WORK = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $env:SEM_WORK | Out-Null
foreach ($script in 'cache','gate','selection','experiment','native_check','interface_check','analyze','geometry') {
    python -I -B "margin-study/$script.py"
    if ($LASTEXITCODE) { throw $script }
    if ($script -eq 'native_check') {
        python -I -B margin-study/native_check.py match
        if ($LASTEXITCODE) { throw 'native match' }
    }
}
```

The [gate](results/gate.json) reproduced the full paths of both earlier policies on 1,280 starts each. New validation compared hashes and outcomes at six starts per volume for search, hybrid and the flag diagnostic at 25. We corrected a validation assertion that originally assumed every flag run finished. It now checks actual truncation. No controller, score or decision rule changed. The 4,967,816 evaluated episodes used cached image descriptors. Most were not run through the live simulator individually.

Each [episode archive](results/episodes) stores a `results` array indexed by budget, arm, start and column. The arrays `budgets`, `arms`, `starts`, `columns` and `reasons` decode it. End coordinates are offsets from the expert. The stop field indexes reasons. A value of −1 for query-only motion fields means unavailable. Reversals count changes of defocus direction. See [field results](results/fields.csv), [paired counts](results/paired.csv), [donor gaps](results/mapping.csv), [camera selections](results/selected.csv) and [query selections](results/choices.csv). The pervol and tune directories hold candidate totals.

The suffix H adds corrections. raw, half, blur and multi use unit steps. legacy and old4 use the earlier guarded search. swap and swap4 transfer learned commands from a different start. random replaces them with seeded random commands. probe keeps the probes but zeros the prediction. two uses corrections alone. stay stops immediately. blind attempts extreme jumps. axis charges for travel. The _cam and _up suffixes separate camera and query rules.

The protocol and policy code were locked before the full sweep. The dataset, earlier tests and score choices were already familiar. The native audit, summaries, analytic check and illustrations came later and are outside the pre-run code lock. At 25, native replay covered 480 of 50,692 primary trajectories plus the boundary diagnostic. Other new arms and budgets used the tables. See the [simulator revision](https://github.com/zzy-kevin/SEM-FASTGym/tree/95d5048c8623050ba747a8a16940952c23c87350) and [data credit](../README.md#data-and-contributions).
