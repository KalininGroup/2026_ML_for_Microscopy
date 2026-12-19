> **Historical record.** The previous overview below describes earlier protocols. Its video and report predate the final comparisons. Use the [current results](../README.md) and [current verification instructions](Reproduce.md) for this release. The original software is now under the [MIT license](../LICENSE).

# Travel Limits · SEM autofocus and astigmatism control

Rohitdutt Pujari · FAU Erlangen · solo entry · Microscopy Hackathon 3, challenge 3.25 · December 2026

## Run the interactive SEM control laboratory

Use Python 3.12 in a separate environment. Install the viewer dependencies once with `python -m pip install -r requirements.txt`. From the repository root, start the offline app with one command.

```sh
streamlit run app.py
```

Open the loopback address printed by Streamlit. Try request seven, then switch on the limit guard. The app includes all 343 original PNGs from volume 01 and trajectories for all 40 regions. Set `SEM_DATA` to an extracted V1.0 directory for additional recorded frames. The optional [Windows lock file](../lab_data/windows-py312.lock) lists the versions used for the clean-environment test.

[Equal-tuning protocol](../PREREGISTRATION_325_EQUALTUNING.md) · [Reproduction commands](../equal_tuning/README.md) · [Geometry auditor](../auditor/README.md) · [Limit guard](../limit_guard/README.md) · [50-request simulator check](../bridge/README.md)

Run `python -I -B verify.py` for the latest comparison and `python -I -B verify.py --full` to include the 160,440 one-wall replay checks. The original `python -I -B check.py` verifies the earlier benchmark. Run `python -I -B lab_data/test_app.py` to test the interface with the raw dataset disconnected.

The 25-request hybrid uses learned corrections and local search. The 50-request RL actor trained on all 40 volumes. They use different methods and boundary rules. Both run in simulation. The [laboratory data](../lab_data/vol_01.zip) contains unaltered frames renamed by lattice offset from [Zhang et al., SEM-FASTGym V1.0](https://doi.org/10.5281/zenodo.25042491), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Earlier default-margin experiment

**Should a microscope spend some of its image budget on learned corrections?** At a limit of 25 images, adding corrections to a tuned search increased exact stops from **64.93% to 69.18%** in SEM-FASTGym. The gain fell short of the five points we required and reversed on three of seven acquisition dates. Both controllers started from every recorded position in the same 40 volumes. We averaged the rates across volumes.

**A better candidate emerged in the secondary comparisons.** With fixed unit steps, the four-scale hybrid reached **79.07%**. It beat the selected search on six dates and lost 26.82 points on 27 August. This comparison changes the step schedule as well as the corrections. We identified it after seeing the results. It needs a new test. [Date-by-date comparison](../margin-study/results/posthoc.csv)

A separate check reached the expert setting on **25,344 of 25,346 starts without reading the pixels**. The simulator reports when a move crosses the recorded grid. Its expert target sits in the middle. Counting steps from the edges is enough to locate it. This result identifies a limitation of the benchmark. The image controllers never use that flag to choose moves.

**Does the source of a probe image matter?** On 3,424 starts one step inside a focus face, we replaced one recorded image with a reconstruction for the first learned move only. The mean remaining error fell by 0.502 grid steps across seven dates. We have no recorded counterpart outside the grid, so this test cannot estimate the effect of the simulator's full margin. [Inspect the pairs](../diagnostics/Probe%20325/README.md) · [Two-page report](../diagnostics/Probe%20325/Probe%20report.pdf)

One calibration stopped abnormally. A double-precision refit preserved all 50 affected primary moves. In one of 200 extra noise trials it changed a move and both searches missed the target. [Calibration audit](../diagnostics/Calibration%2002/README.md)

## What if the target is away from the midpoint?

We moved one travel limit and replayed the same 40,110 starting cases using recorded frames only. The hybrid went from **76.37% exact on the full grid to 47.94%**. Search alone went from **73.80% to 67.75%**. Each percentage gives equal weight to seven acquisition dates. Both controllers used a 25-request cap. This separate test uses familiar volumes and custom limits.

The hybrid lost 11,367 previous successes. In 7,961 of those runs, the first unsupported request came during local search after the learned corrections. Providing both controllers with the travel limits prevented exits. The modified hybrid reached 79.01%, while the training-selected search reached 82.47%.

The design also exposed a shortcut. A controller that knows how we moved the wall can narrow the answer to two settings. Scoring those two images solved every case in at most four requests. That advantage depends on the test construction.

[Study and data](../diagnostics/Window%20325/README.md) · [Download the interactive replay](../diagnostics/Window%20325/Replay.html) · [Date comparisons](../diagnostics/Window%20325/results/contrasts.csv) · [Design review](../diagnostics/Window%20325/Review.md)

[Compare budgets offline](../margin-study/Compare.html) · [Study and calculation](../margin-study/README.md) · [Frozen plan](../margin-study/Protocol.md) · [Results](../margin-study/results/totals.csv) · [Video](../archive/narrated-video-1/Project%20video.mp4) · [Report](../archive/narrated-video-1/Scientific%20summary.pdf) · [Transcript](../archive/narrated-video-1/Transcript.md) · [Simulator](https://github.com/zzy-kevin/SEM-FASTGym)

![Exact-stop rates by image budget and gains and losses at 25 images for each date.](../margin-study/budget.svg)

## What changes the result?

The search used the same four-scale score and step sizes in both arms at 25 images. With only unit steps, the apparent gain rose to 19.85 points. Restricting the comparison to starts at least two steps from each edge reversed the main result to a loss of 7.14 points. [Paired comparisons](../margin-study/results/deltas.csv) · [Code](../margin-study/efficient.py)

To check the new study without raw images, use Python 3.12 with NumPy. The first command recomputes 4,967,816 outcomes from saved episode records. The second verifies how many moves the boundary check needs at every budget.

```sh
python -I -B margin-study/analyze.py
python -I -B margin-study/geometry.py
python -I -B "diagnostics/Probe 325/audit.py"
python -I -B "diagnostics/Calibration 02/verify.py"
python -I -B "diagnostics/Window 325/summarize_window.py" --check
python -I -B "diagnostics/Window 325/verify.py"
```

## Earlier study on a sample of starts

[Replay a run](../control-study/Replay.html) · [Executed notebook](../control-study/Control%20study.ipynb) · [Earlier protocol](../control-study/Protocol.md) · [Earlier results](../control-study/controller-results/overall.csv)

![With acquisition dates held out, on 1,280 paired simulator starts both methods succeeded on 364, only the hybrid on 455, only local search on 61, and neither on 400.](paired-stops.svg)

## Results on the same 1,280 starts

Every method runs from the same 1,280 starts, 32 drawn from each of 40 recorded volumes. The simulator's default margin adds two synthetic steps beyond the recorded grid, and going farther ends the episode. Hard limits clamp motion at the recorded edge.

| Method | Date holdouts, default margin | Volume folds, default margin | Date holdouts, hard limits |
|---|---:|---:|---:|
| Local search | 425 | 425 | 427 |
| Adapted Ong | 44 | 44 | 44 |
| Adapted MAPFoSt | 136 | 118 | 133 |
| Learned corrections alone | 65 | 68 | 61 |
| Learned corrections followed by search | 819 | 880 | 798 |
| Four-scale search, no learning (exploratory) | not run | not run | 891 |
| Four-scale score, learned corrections then search (exploratory) | not run | not run | 1,031 |

The default-margin columns are the primary result. Across the seven acquisition dates, the hybrid's gain over local search averaged 28.9 percentage points (95% t interval 13.2 to 44.6, exact sign-flip p = 0.031). It was positive on six dates and zero on August 27.

With date holdouts the hybrid made 448 wrong stops and left the allowed area 13 times. With five volume folds it made 390 wrong stops and left the area 10 times. Mean images per run were 28.88 for the date-holdout hybrid, 26.89 for the volume-fold hybrid and 29.30 for local search.

Under the default margin, all five methods missed every one of the 64 starts on August 27. Under hard limits the four-scale search reached 33 of them and the four-scale hybrid 24. [Inspect volumes 16 and 17](../control-study/controller-results/fields.csv)

The last two rows were absent from the original default-margin comparison. They come from a separate study of all 25,346 recorded starts, restricted here to the same 1,280. We chose the four-scale score after seeing these volumes. [The script that prints these rows and intervals](../all-starts/same_starts.py)

## What this does not show

- Performance on a microscope. Every result replays recorded images in a simulator.
- Performance on unseen specimens. The dataset does not identify which volumes share a specimen, so neither split establishes it.
- A ranking of published methods. The Ong and MAPFoSt rows are our adaptations. A matched comparison with the complete upstream tuned baselines and five-fold RL agent remains open.
- Tolerance to small errors. Success requires an exact match on all three axes, so a stop one step away counts as a failure.
- Transfer of the tuned search to a microscope with different margins, travel costs or a target away from the centre.

## Check it yourself

Run this from the repository root with Python 3.12. It uses the standard library to compare saved outcomes on identical starts and finishes in about a second.

```sh
python -I -B control-study/paired.py
```

In the `day open` row, expect 455 hybrid-only successes, 61 search-only successes, 364 shared successes and 400 shared failures. The `fold open` row gives 501, 46, 379 and 354. [Per-start records](../control-study/controller-results/episodes.csv)

A second script prints the four-scale rows of the table, the August 27 counts and both date-level intervals from the saved outcomes. It also uses the standard library and takes about two seconds.

```sh
python -I -B all-starts/same_starts.py
```

To watch a run, download [Replay.html](../control-study/Replay.html) with GitHub’s **Download raw file** button and open it locally. Move the acquisition slider to see how each controller spends its budget. Choose **See August 27** to inspect a failure. The replay uses recorded simulator trajectories and works offline.

Rebuilding the experiment needs the dataset and the packages pinned in [requirements.txt](../control-study/requirements.txt). [Rebuild the experiment](../control-study/README.md)

## How the controller decides

1. Acquire images one focus step below and above the current setting.
2. Compare directional gradients at four scales. A 64-tree regressor estimates a correction in focus and both stigmator axes. Apply at most two corrections.
3. Probe both sides of each axis and move toward higher sharpness. Stop when a sweep finds no improvement or the remaining budget is too small.

The simulator charges for the first image, probes, corrections and return moves. It scores the final stop. [Controller code](../control-study/benchmark.py) · [Training and splits](../control-study/learn.py)

## What happens at a hard travel limit?

In a separate exploratory study, we tried every one of the 25,346 recorded starts. With hard limits and a four-scale sharpness score, the hybrid averaged 80.82% exact stops across volumes and search alone averaged 68.84%. With the original score the same two controllers averaged 61.57% and 32.11%. The average gives each volume equal weight.

Averaged by date, the four-scale hybrid's gain over the four-scale search is 9.7 percentage points, with a 95% interval from −5.7 to +25.1. It was positive on six of seven dates and negative on August 27.

There is a shortcut under this rule. Each grid is centred on the expert setting. With unrestricted simulator moves and reported motion, an image-blind controller can locate opposite corners and return to their midpoint. This makes the clamped grid useful for diagnosing behaviour at a boundary.

[Nine policies](../all-starts/README.md) · [Scores by volume](../all-starts/sem/recheck.csv) · [Simulator motion rules](https://github.com/zzy-kevin/SEM-FASTGym/blob/95d5048c8623050ba747a8a16940952c23c87350/sem_fastgym/simulator.py#L364-L428)

## Repository layout

| Path | Contents |
|---|---|
| `margin-study/` | Default margin, 25,346 starts, seven budgets, 28 arms, geometry check and interactive comparison |
| `control-study/` | The 40-volume controller study: protocol, code, per-start results, replay and notebook |
| `all-starts/` | The exploratory study of all 25,346 starts under hard limits, with nine policies |
| `benchmark/` | The earlier blocked-move pilot on eight fields, with its evidence and older copies of the video and report |
| `archive/narrated-video-1/` | Video, transcript, subtitles and two-page report |
| `docs/` | Figure source and reproduction notes |
| `check.py` | Verifies the pilot's evidence manifest (about ten seconds) |
| `Paired_starts.ipynb` | Notebook that rebuilds the pilot's 512 paired starts from the trajectory logs |

## Earlier pilot and presentation

The [video](../archive/narrated-video-1/Project%20video.mp4), [transcript](../archive/narrated-video-1/Transcript.md), [subtitles](../archive/narrated-video-1/Narration.srt) and [report](../archive/narrated-video-1/Scientific%20summary.pdf) cover the new default-margin experiment. The blocked-move pilot used a pretrained actor that had seen all eight fields. Its [replay](../benchmark/Compare.html) and `python -I -B check.py` cover that pilot. The 40-volume study trained a separate model on each permitted split.

## Data and contributions

The [SEM-FASTGym V1.0 data](https://doi.org/10.5281/zenodo.25042491) and adapted images are from Zhang et al. under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Pinned simulator](https://github.com/zzy-kevin/SEM-FASTGym/tree/95d5048c8623050ba747a8a16940952c23c87350) · [MIT notice](../benchmark/screen/evidence/upstream/LICENSE). The [MIT license](../LICENSE) covers the original project software. To cite this work, use [CITATION.cff](../CITATION.cff).

This work used recorded data only. No microscope was operated.
