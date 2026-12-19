# Stopping errors in SEM autofocus and astigmatism correction

Travel Limits · Rohitdutt Pujari, FAU Erlangen · ML for Microscopy Hackathon 3 · [Challenge 3.25](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/main/3.%20Active%20Experiment/3.25_Fast%20and%20Robust%20Autofocus%E2%80%93Autostigmation%20Adjustment%20on%20SEM/3.25_README.md) 

[Project page](https://rdpujari.github.io/travel-limits/) · [Results notebook](Results.ipynb) · [Report](https://rdpujari.github.io/travel-limits/docs/Travel-Limits-3.25.pdf) · [Watch Focus Lab (2:38)](https://rdpujari.github.io/travel-limits/watch/) · [Open Focus Lab in your browser](https://rdpujari.github.io/travel-limits/app/Focus-Lab.html) · [Check the numbers](#reproduce-the-results) · [Controller code](focus/code/focus_first.py) · [Limits and failed tests](studies/README.md)

A scanning electron microscope (SEM) can reach the expert setting and then move away. At a limit of 20 images, my hybrid controller, Agreement, and the supplied reinforcement learning agent, trained with proximal policy optimization (PPO), each reached that setting in about 75% of runs. Agreement stopped there in 74.72% of runs and PPO in 48.49%.

I gave PPO a way back. With four requests left, it returns to the sharpest setting it has seen if it can get there. Exact stops rose to **62.95%** without retraining. Mean image use fell from **17.69 to 15.89 requests**.

![Visit and exact stop rates at 20 and 25 images. The orange segment shows how often a controller visited the expert setting but failed to finish there.](app/stops.svg)

## For the jury

| If you want to | Open |
|---|---|
| Read the method and results in two pages | [PDF](docs/Travel-Limits-3.25.pdf) · [LaTeX and figures](docs/report/) |
| Follow the example in volume 35 | [YouTube](https://www.youtube.com/watch?v=fuKp5lE-s5I) · [Player and transcript](https://rdpujari.github.io/travel-limits/watch/) · [English captions](watch/Focus-Lab.srt) |
| Watch a controller succeed and fail, no install | [Open Focus Lab](https://rdpujari.github.io/travel-limits/app/Focus-Lab.html) (about 89 MB, give it a few seconds to load) |
| Check the headline numbers in seconds | `python -I -B verify_release.py` (standard library only) |
| See how literature search through Valency MCP changed decisions | [docs/Valency.md](docs/Valency.md) and [focus/analysis/Literature.md](focus/analysis/Literature.md) |
| See what failed and where the controller breaks | [studies/README.md](studies/README.md) |

## What I tested

I replayed every one of the 25,346 starting settings in the 40 recorded SEM-FASTGym volumes. Each move changes focus or one stigmator by one or two grid steps, and the controller gets a new image after each move. Only the evaluator knows the expert coordinates. These are offline replays of recorded grids with a simulated margin. Nothing here ran on a live microscope.

The PPO numbers split into two kinds of error. In 18.60% of all runs PPO reached the target and then left it. In another 8.13% it ended at the target without issuing STOP. Even when I credited unmodified PPO for those unannounced finishes, it reached 56.62%, still below the 62.95% with the return rule. The rule changes the last moves as well as the decision to stop. [Results by volume](studies/Robustness%20325/stop_volumes.csv) · [Return controls](studies/Robustness%20325/equal_summary.csv)

### Two decisions

When should the controller trust a learned move? Agreement first finds a local focus peak, then compares directional texture on either side of it. It accepts a learned stigmator jump only when the predicted direction agrees with that image evidence, and otherwise searches locally. Every intermediate move, repeat and return costs an image. [Method](focus/analysis/Methods.md) · [Ablations](studies/Robustness%20325/ablation_summary.csv)

Can an existing policy finish better? I kept PPO's recorded actions until four requests remained, honoring earlier stops and exits. If the best multiscale sharpness score seen so far was within reach, the controller went back there one axis at a time. This uses an extra image score and changes the path. PPO is not retrained. [Return function](studies/Robustness%20325/finish_policy.py) · [Matched-cost control](studies/Robustness%20325/equal_cost.py)

### How many images does a better stop cost?

The cap is the maximum the controller can spend. It can stop early. The first image, repeats, return moves and attempted exits all count. Moving back to a known setting can take fewer requests than continuing the search.

| Policy at a cap of 20 | Exact stops | Mean requests |
|---|---:|---:|
| Supplied PPO | 48.49% | 17.69 |
| PPO with four reserved (primary test) | 62.95% | 15.89 |
| PPO with two reserved | 69.33% | 17.05 |
| PPO with six reserved | 53.78% | 14.37 |
| Agreement | 74.72% | 18.65 |

Reserving four requests raised the stop rate in 39 of 40 volumes. A random return with the same movement cost reached 51.38%. Two and six were planned sensitivity checks. Reserving two let PPO search longer. It used 1.16 more images on average than the four-request rule and stopped correctly more often. Each policy ran with its assigned budget. These replays cannot measure scan time or how long the microscope takes to settle.

### Results at 25 image requests

| Controller on the authors' five volume folds | Exact stop | Strict stop | Mean requests |
|---|---:|---:|---:|
| Agreement | 85.00% | 74.86% | 20.93 |
| Earlier hybrid | 83.02% | 64.23% | 21.90 |
| Classical search | 77.53% | 55.55% | 21.63 |
| PPO with four requests reserved | 75.81% | 53.88% | 18.55 |
| Supplied PPO | 66.12% | 47.87% | 19.52 |

An exact stop matches the expert on all three axes, and PPO must issue STOP. A strict stop also requires every frame to come from the recorded grid. Both rates use all starts as the denominator within each volume. I averaged seeds within volumes and weighted the 40 volumes equally. The two budgets were evaluated separately.

At the same 25-image cap, Agreement gained 18.88 percentage points over PPO and used 1.41 more requests. With only 20 allowed, Agreement still exceeded PPO at 25 by 8.60 points and used 0.86 fewer requests on average (differences from unrounded means). The four-request return improved PPO on 39 of 40 volumes at 25. Some starts still went from successes to misses. [Controller results](studies/Robustness%20325/stop.csv) · [Return results](studies/Robustness%20325/equal_summary.csv) · [Paired visits](studies/Robustness%20325/joint.csv)

### What Valency changed

I used Valency MCP to look for evidence that noise or texture can make a misleading image look sharp. That led me to test the score against every image in each recorded grid. In volume 13, the single-scale score ranked the expert setting **340th of 343**. Scoring the same image at four scales put it first. The earlier search still found and stopped there from only 82 of 343 starts. That difference is why I check the score, the path and the stopping decision separately.

The expert setting ranked first on 34 of 40 grids under the old score and 40 of 40 under the revised one. I chose the score after inspecting those grids. [Query V5, papers, limitations and a reproducible check](docs/Valency.md)

### Held-out dates

Holding out each acquisition date during training, Agreement reached 84.24% exact, 72.45% strict and 21.26 requests at 25 images. The earlier hybrid scored 80.50% exact, and six of seven dates favored Agreement. On volume 24 the rate fell from 79.20% to 52.86%. Removing the sign check alone cost only 0.45 percentage points; most of the gain came from changing several decisions together.

Holding out both date and magnification gave 81.06% exact across 33 eligible volumes with one training seed. The supplied PPO checkpoints use different folds, so they are not in these comparisons. The same recordings informed several design decisions, and without a specimen map and new measurements I cannot show that the controller generalizes to unseen specimens.

The first optical-only hypothesis missed its criterion. Agreement began as a planned secondary variant. A later rescue recovered 420 paths on a single date but missed its adoption rule, so the frozen controller leaves it out. [Decision record](studies/README.md) · [Matched jump test](focus/analysis/agreement/Protocol.md) · [Failure analysis](focus/results/focus/failures.csv)

## Try it in Focus Lab

[Open Focus Lab in your browser](https://rdpujari.github.io/travel-limits/app/Focus-Lab.html). It is one HTML file of about 89 MB because it carries 541 recorded images, so the first load takes a few seconds. To use it offline, download [app/Focus-Lab.html](app/Focus-Lab.html) with **Download raw file** and open it in any browser. It needs no Python and no microscope.

![Focus Lab shows the starting image, the recorded image after the return, control offsets and sharpness history for volume 32.](app/preview/wide.png)

1. Select **PPO vs return** and press **Play**. Both paths reach the expert setting at image 13. At image 16 the return rule goes back and finishes at 17. PPO moves on and misses at 20.
2. Select **Manual tuning**, adjust focus and both stigmators, then choose **Stop and score**. Compare your path with Agreement's saved path from the same start. All 343 settings of volume 10 are built in.
3. In **Benchmarks**, change the budget or hold out an acquisition date. Volume 24 shows a regression. **Stress tests** shows where surface depth misled the search in the EDMORE simulator.

The four paired replays were chosen to show recoveries. The [full comparison](studies/Robustness%20325/equal_summary.csv) includes the losses. [Viewer details and build instructions](app/README.md)

## Reproduce the results

Run these from the repository root with Python 3.12. The first checks need only the standard library and work offline.

```sh
python -I -B verify_release.py
python -I -B focus/check.py --paths
python -I -B focus/compare.py
python -I -B app/build.py
```

To run the controller on saved image features, install the pinned packages in a virtual environment. The first replay checks one start, and the second checks all starts for one training seed. Repeat with seeds 326 and 327 for the three-seed comparison.

```sh
python -m pip install -r focus/requirements.txt
python -I -B focus/reproduce.py --volume vol_14 --start 2 0 0
python -I -B focus/reproduce.py --volume all --rule agreement --seed 325
python -I -B replay_returns.py --volume all
```

The return replay uses saved PPO actions and measured scores. The private checkpoints and the authors' manuscript are not included. Unit tests for the auditor and the movement guard run with `python -m pytest auditor limit_guard`. [Reproduction guide](docs/Reproduce.md) · [Training and raw image checks](focus/analysis/Methods.md)

## Repository map

The first five rows cover the current work. The rest is the record of how the project got there.

| Path | What it contains |
|---|---|
| [watch](watch/) | Video player, transcript, cover and English captions |
| [docs](docs/) | Two-page report, figures and their scripts, reproduction guide, Valency notes |
| [studies](studies/) | Stopping rules, robustness, failure cases, date refits, optical measurements and simulation results for the frozen controller |
| [focus](focus/) | Agreement: controller code, fitted models, image features, training code, saved trajectories and the first Agreement report |
| [app](app/) | Focus Lab, its build script, visual tests and preview images |
| [Full-grid study](docs/Full-grid-study.md), [native](native/) | Earlier controller and PPO checkpoint evaluation on the full grid |
| [Earlier studies](docs/Earlier-studies.md), [margin-study](margin-study/), [control-study](control-study/), [all-starts](all-starts/), [diagonal](diagonal/), [equal_tuning](equal_tuning/) | Earlier comparisons: learned corrections against search, sharpness scores, joint probes and equal tuning, each with its frozen protocol |
| [benchmark](benchmark/), [bridge](bridge/), [diagnostics](diagnostics/), [auditor](auditor/), [limit_guard](limit_guard/) | Boundary diagnostics: what happens when a move leaves the recorded volume, plus a reusable movement guard |
| [archive](archive/) | Earlier narrated videos and two-page reports |
| `verify_release.py`, `replay_returns.py` | Release check for every file and headline number, and the PPO return replay |
| `verify.py`, `check.py`, `app.py` | Checks and a Streamlit app from earlier stages. `check.py` re-runs the benchmark scripts, which were written on Windows; on Linux and macOS they write different line endings and path separators, so the stored hashes do not match. Use `verify_release.py` there. |

## Sources, credit and disclosures

Kevin Zhang shared the PPO checkpoints and suggested testing small sequential moves, acquisition cost, interpretability and transfer across sessions. [SEM-FASTGym V1.0](https://doi.org/10.5281/zenodo.25042491) by Zhang et al. supplies the recorded images under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Software revision and licensing](focus/analysis/Provenance.md) · [Valency literature decisions](focus/analysis/Literature.md) · [Citation](CITATION.cff) · [MIT license for original code](LICENSE)

Before the 15 December kickoff I reviewed literature, set up the software, tried preliminary controllers and ran a nested-range experiment and an eight-field pilot. During the event I developed and compared the sequential controllers, tested the return rule and built Focus Lab. Codex assisted with the experiments, code and writing. Claude reviewed selected evidence. ElevenLabs synthesized the narration. I have not tested this controller on live hardware.
