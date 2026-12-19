# Move one travel limit and the controller ranking reverses

**Challenge 3.25 · SEM autofocus and astigmatism correction**

On the full recorded grid the hybrid reached the expert setting more often than search alone. When we moved one travel limit to one step beyond the expert, its exact-stop rate fell from **76.37% to 47.94%**. Search fell from **73.80% to 67.75%** on the same starts. Most of the hybrid's newly lost successes ended during local search after its learned moves.

[Replay the seventh request](Replay.html) · [Study plan](Protocol.md) · [Locked files](lock.json) · [Design review](Review.md) · [Per-date results](results/dates.csv) · [Reproduce the checks](#reproduction)

To run the replay, download the HTML file and open it locally. It contains the original images. At request seven, switch between the full grid and the restricted run. The controller asks for X = +2 in both cases. One run receives a frame. The other crosses the +1 limit and ends. This example was selected after scoring.

![On the same starts, the learned controller goes from 76.37% exact on the full grid to 47.94% with a closer wall. With explicit limits it reaches 79.01%.](wall.svg)

## What we measured

The task is to stop at the expert setting on focus and both stigmators within 25 charged requests. We used the 40 recorded SEM-FASTGym V1.0 volumes. The expert setting and physical start stayed fixed. We changed which recorded frames a controller could request. We used no synthetic images. These are offline replays with custom travel restrictions. They complement the [native default-margin study](https://github.com/rdpujari/travel-limits/tree/744b156bf470cf57ea76fa5ef34eebf2c722fa21/margin-study).

For the primary comparison we moved one of six walls. Each start was at least one step inside the smaller window. Both initial focus probes were available. The 40,110 paired starts include repeated physical positions under different walls. The model trained on the six other acquisition dates. We selected the comparison search on those same training dates from 12 score and schedule combinations. We held the hybrid fixed. A failed request consumed budget and ended the strict run. Each physical return also cost a request.

We averaged over starts, placements, volumes within each date and finally seven dates. Counts are pooled and can give different percentages. Acquisition dates can share specimens. This test reuses previously studied volumes and does not establish performance on unseen materials.

| Held-out date | Search | Hybrid | Hybrid minus search, pp |
|---|---:|---:|---:|
| 29 March | 89.56% | 37.33% | −52.22 |
| 3 April | 67.48% | 45.07% | −22.41 |
| 24 August | 46.32% | 58.25% | +11.93 |
| 27 August | 59.40% | 30.74% | −28.66 |
| 8 October | 57.84% | 41.98% | −15.85 |
| 29 October | 84.20% | 49.21% | −34.98 |
| 31 October | 69.46% | 73.02% | +3.55 |
| **Mean** | **67.75%** | **47.94%** | **−19.81** |

Differences use unrounded rates. The primary hypothesis failed. The hybrid improved on two dates. Omitting any one date gave a difference from −25.10 to −14.40 percentage points. The change in the hybrid's advantage from the full grid to the restricted grid was −22.37 points. It beat the donor-command control by 31.34 points. That control cannot establish a gain over search. Under distance-sensitive charges, the hybrid also trailed search, 40.95% versus 58.92%. [Decision](results/assessment.json) · [All contrasts](results/contrasts.csv)

## Where the losses occurred

The strict policies could not see the wall. We checked every paired path up to an exit. A successful full-grid trajectory could only lose its success by requesting a newly forbidden point. The hybrid lost 11,367 exact stops this way. Search lost 2,559. No previously failed run became a success simply by shrinking the window.

| First forbidden operation in a previously successful hybrid run | Count |
|---|---:|
| First learned correction | 777 |
| Second focus pair | 1,132 |
| Second learned correction | 1,497 |
| Subsequent local search | 7,961 |

This follow-up traces the last request. Earlier learned moves can put the controller in a position where local search has no room to move. The counts do not identify a single component as the sole cause. In the restricted comparison, differences where one policy succeeded and the other exited contributed −23.12 points. Cases where one succeeded and the other stopped incorrectly contributed +3.31. Both contributions use all starts in the denominator. [Paired decomposition](results/attribution.csv) · [Individual exits](results/exit_stage.csv) · [Changes by volume](results/switches.csv)

**When travel limits are known**, skip unsupported probes and neighbours, and clip learned landings to the permitted range. This recovered 11,125 of the hybrid's 11,367 lost successes. Both methods avoided all exits. The modified hybrid reached 79.01%, ahead of plain unit search at 74.15%. The stronger training-selected search reached **82.47%**. All seven training folds chose three-step then one-step search when limits were available and unit steps when limits were hidden. The known-limit hybrid used 33.53 grid steps of travel on average versus 51.66 for the selected search, at 18.26 versus 18.19 charged requests. A lattice step has different physical meaning on different axes. These counts cannot establish a time or wear advantage. [Training choices](results/selected.csv) · [Rates and costs](results/overall.csv)

## Why shifting the box can still give away the answer

An image-blind method that knows the construction and relative limits can narrow the one-wall problem to two possible expert settings. The shortened axis is visible from its width. Either end could be one step beyond the expert. The two signs are equally likely for every visible interior start. Picking one gives 50% exact. Scoring both with the four-scale sharpness measure and returning to the better one gave **40,110 of 40,110 exact stops in at most four requests**, including the initial frame and any return.

The control has privileged information. A microscope operator cannot assume that a physical optimum sits exactly one step from a travel limit. This perfect result demonstrates a weakness of the constructed test. We excluded this controller from the practical comparison. The four-scale score had been explored on these volumes before this study.

We independently grouped starts by identical visible limits and recomputed the candidate scores from the original PNGs. The smallest winning score gap was 0.0753 in mean log gradient energy. As a separate retrospective check, the expert was the unique maximum across the entire recorded grid in all 40 volumes for both the half-resolution and four-scale scores, and in 34 for full resolution. A high global score at the target does not tell a controller how to find it under a budget. [Candidate audit](results/candidate_audit.csv) · [Full-grid ranks](results/peaks.csv)

## Secondary checks

* **Same width, shifted centre.** We translated a smaller cube by one step on each axis in all eight sign combinations. Both windows shared 58,048 paired starts. The strict hybrid gained 3.29 points on the shifted cubes, positive on four dates. The range after dropping one date crossed zero. The known-limit hybrid trailed the selected search by 4.67 points. [Figure](translated.svg)
* **Edge starts.** Of the 58,048 shifted cases, 24,752 began on a face. Plain unit search exited on every such start because its first sweep tests both signs. The hybrid could jump clear. Restricted to interior starts in the shifted cubes, exact rates were 50.76% for the hybrid and 72.15% for selected search. This is a descriptive breakdown. [Face results](results/faces.csv)
* **Information in the shifted cube.** Knowing the relative box and sampling rule leaves one to eight possible targets. The optimal blind rate was 20.86% with equal date weights. Checking those candidates with the four-scale score gave 58,048 exact stops in at most ten charged requests. This is another constructed shortcut.
* **Training imbalance.** Weighting positive-focus training pairs fourfold changed performance on the opposite one-wall focus side from 46.31% to 48.78%. Mirroring the perturbation changed the other side from 47.14% to 47.87%. Neither met the planned five-point drop. Performance on the upweighted sides fell. [By volume](results/focus_weights.csv)

## Reproduction

From this directory, the first two commands require only Python 3.12 and NumPy. They check the locked code and raw episode receipts, recalculate the training choices, recompute weighted results and check the recorded paths. No model service is required.

```sh
python -I -B summarize_window.py --check
python -I -B verify.py
```

The [80 compressed arrays](results/) hold 3,409,124 scored controller trajectories as endpoint and cost records. Each location row holds three placement coordinates followed by the physical start. Results are indexed by side, controller, location and field. Side 0 is the larger or centred reference. Side 1 is the restricted or translated window. The two prior controls are undefined on side 0 and encoded as −99. Each array names the fields, controllers and stop reasons. The [6,720 raw-image replays](results/raw_paths.csv) include full paths. Candidate tuning counts are separate from the scored trajectory count.

For a new run, copy the study scripts and Protocol.md into a new empty directory. Use the environment in [lock.json](lock.json) and the [main repository](https://github.com/rdpujari/travel-limits/tree/744b156bf470cf57ea76fa5ef34eebf2c722fa21). Set TRAVEL_ROOT to the absolute path of this repository, SEM_DATA to the unpacked V1.0 dataset and SEM_WORK to a scratch directory. Keep the archived lock and results in place. The scripts use the existing pinned control-study features and controller sources. Stop on any error.

```sh
python -I -B frames.py
python -I -B test_motion.py
python -I -B seal_window.py
python -I -B run.py
python -I -B summarize_window.py
python -I -B check_pixels.py
python -I -B verify.py
python -I -B interpret.py
python -I -B candidates_check.py
python -I -B peaks.py
python -I -B exit_check.py
python -I -B figure.py wall
python -I -B figure.py translated
python -I -B replay_view.py
```

Copy view.in with the scripts to regenerate the offline replay. Playwright and Chromium are optional for test_view.py. The main run rechecked hashes and features for all 25,346 original frames. The code used a second tree traversal on the sampled raw paths. The subsequent exit, score ranking and candidate checks were descriptive. This study has no independent hardware measurements.

[SEM-FASTGym V1.0, Zhang et al.](https://doi.org/10.5281/zenodo.25042491) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Simulator source](https://github.com/zzy-kevin/SEM-FASTGym/tree/95d5048c8623050ba747a8a16940952c23c87350). The replay embeds unaltered recorded PNGs.
