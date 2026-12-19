# Travel Limits · Can SEM focus corrections transfer across sessions?

> Earlier experiment. The [current controller and results](../README.md) include a subsequent sign check, budget-specific replay and stop analysis.

Rohitdutt Pujari · FAU Erlangen · Microscopy Hackathon 3 · Challenge 3.25 · Solo entry

[Open the offline full-grid replay](../native/Replay.html) · [Watch the 87-second film](../archive/narrated-video-2/Project%20video.mp4) · [Two-page report](../archive/narrated-video-2/Scientific%20summary.pdf) · [Code and all results](../native/README.md)

**A learned controller reached the expert setting on 72.17% of starts at a 25-request cap, compared with 59.51% for the strongest matched classical search. When we retrained with a whole acquisition date held out, the learned result fell to 58.38%.** The classical method used 23.34 requests on average, the main learned policy 24.32. These are averages over 40 recorded SEM volumes. Date grouping provides a proxy for material differences. A material class can recur across dates and specimen identities are unavailable.

Each small probe changes focus or one stigmator, then acquires a micrograph. A neural network uses six signed responses to propose a correction. The joint controller can change several controls between images. Its single-axis counterpart reached 38.23%. All recorded starting settings were evaluated. Counting any reliance on an exterior simulated image as failure reduced the main advantage to 0.82 percentage points. The robustness limit matters when deciding whether to transfer a controller.

![Exact stops, sensitivity to the synthetic margin and paired effects by date.](../native/Transfer.png)

[Vector figure](../native/Transfer.svg) · [Generate the figure](../native/figure.py) · [Local protocol and scoring](../native/Protocol.md) · [Per-volume results](../native/reports/volumes.csv)

**Decision after the blind audit.** Keep the classical controller as the reference for a new session. The archived pass flag uses a weaker comparator for several checks. It is not evidence of general superiority. On interior starts at 25, simple scalar searches scored 80.34% and 80.77%, compared with 76.77% for the learned controller. Read the [audit and sensitivity checks](../native/Audit.md).

To run an actual closed-loop simulation on the original data, install the [native dependencies](../native/README.md), set SEM_DATA and run the following command. The optional argument --start 2 -2 2 selects the first example instead of sampling a random starting setting.

    python -I -B native/tune.py --volume vol_01 --policy learned --cap 25

Quick verification from the repository root with Python 3.12 and no added dependencies

    python -I -B native/verify_native.py

This recounts 1,064,532 trajectories and checks the endpoints and costs of 177,422 of them. To rerun from images, follow the [full-grid instructions](../native/README.md). Only the controller and image simulator are in the loop. The app below covers our earlier diagnostics.

## The PPO comparison

After the first release, we received Kevin Zhang’s 15 fold-specific PPO checkpoints and evaluated every starting setting across three seeds. **PPO scored 66.12% at 25 steps and 80.52% at 50. It beat our one-axis controller at both budgets.** Our joint controller has different movement permissions. The author’s weights are excluded from this package. See [the full evaluation and its limits](../native/PPO/README.md).

## Earlier boundary experiments

**Moving one recorded boundary reversed the ranking of two autofocus controllers.** With the same starting images, the learned hybrid went from 76.37% to 47.94% exact stops. A tuned classical search went from 73.80% to 67.75%. An SEM benchmark can reward how a controller handles the sampled area as much as how it reads an image.

In a separate balanced-window test, one ranked joint probe after classical search raised exact stops from **89.08% to 93.86%**. It used 2.19 more acquisitions on average. The gain of 4.78 percentage points missed the five-point requirement. All seven acquisition dates improved, but the same 40 volumes informed the experimental design. The conditional interaction arm stayed closed.

[Reproduce](Reproduce.md) · [Single-probe experiment](../diagonal/README.md) · [Geometry auditor](../auditor/README.md) · [Limit guard](../limit_guard/README.md) · [Valency evidence](Valency.md) · [Development record](#development-record)

![A recorded boundary reverses the hybrid and classical ranking. Equal tuning yields a small difference. Stopping a blocked RL action eliminates exits but loses correct stops.](hero.svg)

[Download the 300 dpi figure](hero.png) · [Figure source](hero.py)

## Three-minute local check

Use Python 3.12. Install the viewer requirements once. The time estimate starts after installation. On Windows, run from the extracted repository root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -I -B check.py
.\.venv\Scripts\python.exe -I -B verify.py --full
.\.venv\Scripts\python.exe -I -B lab_data/test_app.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

With the environment active, launch with `streamlit run app.py`. The app uses localhost. Default replay works offline. Only volume 01 has bundled images, with all 343 recorded frames. Other volumes show coordinates unless SEM_DATA points to a verified V1.0 folder. The app uses cached scores, predictions and trajectories. A new volume requires the [feature pipeline and fitting procedure](Reproduce.md).

Open **Boundary replay** at the default start (−1, 0, 2). At request seven the hybrid asks for X = +2 when the adjusted grid ends at +1. Turn on the guard. On this selected example the guarded hybrid takes 23 requests and 41 grid steps. Tuned bounded search takes 18 requests and 47 grid steps. The global rates underneath stay fixed when the example changes.

## What the boundary means

The dataset records a finite range of focus and stigmator settings. The edges reflect data collection choices. They are not calibrated mechanical limits. The reference setting sits in the middle of every original volume. Earlier tests showed that a controller using boundary feedback alone can exploit this geometry. The [auditor](../auditor/README.md) computes the best *static* blind guess, assuming every legal setting can be reached in one charged request. It cannot exclude sequential leakage.

In each balanced 4 × 4 × 4 window the reference occupies all 64 possible positions equally often for each local start. Visible limits alone allow a blind exact stop in 1.56% of cases. Visiting 25 distinct settings can cover 39.06%. A visit does not identify which image to keep.

## Results by protocol

Each exact stop has to match the expert focus and both stigmator coordinates. The initial image and every return cost one acquisition. The three protocols have different designs. Do not rank their percentages against one another.

| Recorded windows, cap 25 | Exact stops | Mean requests | Mean grid travel |
|---|---:|---:|---:|
| Tuned classical search | 89.08% | 13.55 | 27.76 |
| Learned two-probe hybrid | 89.51% | 13.82 | 28.91 |
| Zero-correction probes | 88.54% | 16.14 | 30.88 |
| Four-scale classical subset | 89.08% | 13.55 | 27.76 |
| Classical plus one ranked diagonal | 93.86% | 15.74 | 32.40 |
| Classical plus a random diagonal | 91.02% | 15.67 | 32.62 |
| Classical plus a random unseen point | 90.06% | 15.62 | 36.11 |

**Equal tuning.** All arms use 163,840 placements with equal weight per volume within date and then equal weight per date. Nested tuning chose the four-scale score and steps 2 then 1 for classical on every fold, so the restricted subset ties it. Zero correction still pays for probes and landings. The hybrid improved by 0.43 points, with a descriptive 95% interval of −2.21 to +3.08. Four dates improved. The hybrid failed all three advancement tests. [Protocol](../PREREGISTRATION_325_EQUALTUNING.md) · [Numbers](../equal_tuning/results/decision.json)

**Joint probe.** After a fixed classical stop, the controller uses the observed one-axis losses to rank unseen two- and three-axis neighbors. It measures one candidate and either returns or resumes the unit search. The measured improvement was +4.78 points over classical (descriptive interval +0.95 to +8.62) and +2.84 over a random diagonal (−0.37 to +6.04). The evaluator averages all possible random choices. No branch receives another branch's images. A 15-request sensitivity gained 2.26 points over classical. [Locked protocol](../diagonal/Protocol.md) · [Replication and failed gate](../diagonal/README.md)

**One shortened boundary.** On 40,110 paired placements, giving the controller the bounds, skipping illegal probes and clipping landings recovered 11,125 of 11,367 previously successful paths lost to the restriction. The modified hybrid reached 79.01% versus 82.47% for tuned bounded search. Travel was 33.53 versus 51.66 grid steps at 18.26 versus 18.19 requests. These indices combine distinct physical axes. They cannot establish time, dose or wear savings. [Study](../diagnostics/Window%20325/README.md) · [Guard checks](../limit_guard/checked.json)

**RL diagnostic failure.** The supplied deployment actor trained on all 40 volumes. We sampled 16 starts per volume and used the upstream simulator with a cap of 50. At synthetic margin two the actor hit 555/640, versus 372/640 with our clip-and-stop adapter. Exits fell from 11 to zero. A fully blocked move caused STOP, which can preserve containment while destroying accuracy. Under strict recorded limits the same comparison was 370 versus 372. Under clamping it was 412 versus 372. This adapter is a failure example. The actor differs from the learned two-probe model. [Code and all environments](../bridge/README.md)

## Interpretation and literature

These are simulations using measured SEM images and, where identified, synthetic exterior frames. No verified mapping connects regions to individual specimens. Dates may share material and the training folds overlap. The seven paired date effects are descriptive. No new-specimen, time-saving, hardware-safety or deployment claim follows. [Earlier studies, pilot and historical media](Earlier-studies.md) remain available for provenance. The full-grid film and report are in archive/narrated-video-2/. The earlier film and report are in archive/narrated-video-1/.

[Valency MCP searches](Valency.md) helped separate score quality from search performance. In the archived audit, the four-scale score placed the expert setting first on 40/40 grids versus 34/40 for the original gradient score. Those grids also informed score choice. Paired probes and hybrid search have prior art.

## Development record

Times are CET. Git dates identify commits. The hash locks are local evidence, not an external timestamp service.

| Date and time | Commit or receipt | Work |
|---|---|---|
| Dec 15 | [range lock](../benchmark/evidence/sem/lock.json), [pilot start](../benchmark/screen/pilot-run/started.json), [completion](../benchmark/screen/pilot-run/completed.json) | Literature and setup, preliminary controller work, nested range experiment and eight-field pilot on the released data. Both earlier experiments entered the repository later. |
| Dec 15, 17:41 | `72e184d` | First commit, including the earlier records. |
| Dec 15, 22:11 and 22:50 | `b540ca3`, `48c5477` | Learned model and 40-volume date splits, followed by the clamped all-starts study. |
| Dec 16, 01:29 to 02:04 | `4fe1801`, `6193f96`, `441d0c1` | Default-margin protocol, seven budgets and secondary analysis. The old pitch describes this phase. |
| Dec 16, 10:41 and 11:05 | `744b156`, `eb2e00d` | Probe calibration check and paired boundary study. |
| Dec 16, 12:53 to 13:18 | [Local seal](../equal_tuning/preregistration.json), [successful start](../equal_tuning/results/START.json), [bridge receipt](../bridge/results/done.json), `e0869a1` | Equal tuning, geometry auditor, guard, 50-request diagnostic and Streamlit viewer. Protocol and results first entered Git together. [Initial import failure](../equal_tuning/preflight_01/STOP.txt). |
| Dec 16, 15:02 | `b42362f` | Invalid measurements, guard regressions, original bridge code preserved and viewer caveats. |
| Dec 16, 15:06 | `9b6d618`, [locked files](../diagonal/results/lock.json), [execution start](../diagonal/results/START.json) | Committed the joint-probe rules and code before new evaluation. The same grids and failure modes had already been examined. |
| Dec 16, 15:10 | `07a99a9`, [repeat receipt](../diagonal/repeat/done.json) | Original and repeated outcomes, CLI correction and independent path checks. The fifth arm remained closed. |
| Dec 16, 16:07 CET | [Full-grid protocol hash](../native/protocol.lock.json) and [decision record](../native/reports/decision.json) | The recorded-stencil comparison used all native starts, five volume folds and seven date refits. |
| Dec 16, 16:39 CET | [Supplementary evaluation](../native/PPO/lock.json) | Replayed 15 author-supplied policies after the controller comparison. No changes to the earlier scores. |

## Attribution and assistance

[SEM-FASTGym V1.0](https://doi.org/10.5281/zenodo.25042491), Zhang et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [image bundle](../lab_data/vol_01.zip) contains unaltered original PNGs renamed by lattice offset. Plots, derived scores and trajectories use the recorded volumes. [Pinned simulator and supplied actor](https://github.com/zzy-kevin/SEM-FASTGym/tree/95d5048c8623050ba747a8a16940952c23c87350) · [Upstream notice](../benchmark/screen/evidence/upstream/LICENSE) · [Earlier upstream notice](../benchmark/evidence/sem/upstream/LICENSE). The [MIT license](../LICENSE) applies to original project software. Third-party material retains its existing terms. [Citation metadata](../CITATION.cff).

This work used recorded data only. No microscope was operated.

For the earlier boundary experiments, the recorded numerical comparisons determine the decision.


For the full-grid study, the synthetic training probes and the stopping rule were changed before scoring. The results remain a reanalysis of overlapping volumes. The source images are attributed to Zhang et al., SEM-FASTGym V1.0, CC BY 4.0.
