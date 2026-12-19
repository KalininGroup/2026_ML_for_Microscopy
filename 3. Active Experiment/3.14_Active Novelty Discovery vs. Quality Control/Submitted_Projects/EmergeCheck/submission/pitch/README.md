# Live presentation

**EmergeCheck · Microscopy Hackathon 3 · Challenge 3.14**

Seven slides, about **2 min 55 s** at a steady pace. Read the narration aloud and use the slide notes for the transitions. This version is for presenting in person. The submitted video has its own script.

## Framing

- Use 16:9 slides and keep the bottom right free for the presenter's camera, about one-fifth of the frame width.
- Position the figures across the left three-quarters and place the title above them. On the results slide, keep the bars, units, and all four values visible.
- Advance at the end of each narration block. On slide 5, keep the left chart in view until you say “With the same two hundred measurements.” Keep the last slide on screen until the narration ends.

## Slide 1 · Novelty or measurement fault? · 0:00–0:21

[Two curves from the same episode](figures/01_two_curves.png)

Start with the figure and place the challenge title above it in smaller text. The green curve on the left is a novelty candidate. The orange curve on the right shows simulated clipping. The dashed line is the signal recorded at that pixel. Keep both panel labels visible.

> An autonomous microscope has just measured two unusual curves. On the left is a candidate for novelty. On the right is a simulated clipping fault. Chasing the fault wastes measurements. Discarding the candidate misses a discovery. EmergeCheck decides which is which, and where to measure next.

## Slide 2 · Each call measures one position · 0:21–0:37

[Image channel and positions through calls 12 and 50](figures/02_sampled_positions.png)

Display the maps side by side. Point to the yellow rings at the 12 initial positions, then to the green points added through call 50. Show the budget of **200 calls per episode**.

> We start with the simulator’s image map. The tip measures the voltage response at twelve points. From there, each curve guides the next measurement. Every policy gets the same budget of two hundred measurements per episode.

## Slide 3 · From a reading to the next point · 0:37–1:08

[Decision diagram for the selected policy](figures/03_decision_flow.png)

Follow the diagram from left to right. Point to the lower branch when discussing artifacts and inconclusive readings. Then show how curves that pass QC are scored for rarity and update the GP. Emphasize the **Next point** box when discussing predicted rarity and uncertainty.

> First we look for breaks in the measurement itself: a response that saturates, jumps between bias steps, or fails to repeat across cycles. Artifacts and inconclusive readings stay out of the model. A curve that passes is scored by its hysteresis opening, and a large opening makes it a novelty candidate. Accepted curves update a Gaussian process, which uses the image map, predicted rarity, and uncertainty to choose the next point.

## Slide 4 · How we assess discovery · 1:08–1:25

[One train–test fold of the PTO maps](figures/04_validation_fold.png)

Show the two training maps on the left and the held-out map on the right. Point to the green border when saying “the third.” The evaluator uses the reference regions after the agent has made its decisions.

> We use three lead titanate maps from the simulator. We train on two and test on the third, rotating the held-out map. We inject known faults, and the evaluator counts each reference region on its first correct nomination.

## Slide 5 · About 96% fewer accepted artifacts · 1:25–1:58

[Comparison after 200 calls](figures/05_results.png)

Start with the left chart. **17.10** and **0.73** are the mean numbers of accepted injected artifacts **per episode**. At “With the same two hundred measurements,” move to the right chart. **41.2%** and **39.3%** are the fractions of reference regions found. Gray represents the GP without QC. Green represents EmergeCheck.

> Under mixed faults, accepted artifacts fell from seventeen point one to zero point seven three per episode, about ninety-six percent. Artifacts flagged as novelty fell from about five per episode to zero point two. With the same two hundred measurements, the agent found thirty-nine point three percent of the reference regions, against forty-one point two percent without the filter. On new seeds that gap was six points, so the filter does cost some discovery.

## Slide 6 · What does near-complete discovery cost? · 1:58–2:20

[Discovery at 50, 100, and 200 calls and in extended replay](figures/06_coverage_tradeoff.png)

Show the left panel first, then point to the final step on the right at **call 6,139**. The raster numbers are spoken and come from the full-raster report.

> How much does complete coverage cost? Extended to its limit, the agent reached ninety-nine point five percent of the regions by call six thousand one hundred thirty-nine. A full raster with the same filter needed nine thousand eight hundred sixty-seven calls and accepted thirty-four artifacts per episode.

## Slide 7 · Limits and reproducibility · 2:20–2:55

[One 200-call simulator trajectory](figures/07_replay_trajectory.png)

Show the measured points and the rings marking the first correct nomination of each region. This is one trajectory. Put the code link in the video description or in a readable part of the slide. [Project repository](https://github.com/lorenzo-br/3.14.-Active-Novelty-Discovery-vs.-Quality-Control)

> The method has limits. Discovery ranged from about two thirds of the regions on one map to one in eight on another, and the filter misses slow drift. On one map it set aside a third of the readings. We traced part of that to a single amplitude feature and report the test in the repository. The notebook reproduces the agent’s decisions, and the code and call logs are public. The next step is to test the candidates on new specimens.

## Before presenting

- Time the narration from the first word to the last. The seven blocks hold about 390 words.
- Describe 200 calls per episode as the benchmark measurement budget. [Benchmark configuration](../../micnovelty/benchmark.py)
- Slides 2 and 3. Say “image map” instead of “topography” or “surface map”. The simulator documents the `image` channel as topography, but its values track the mean response amplitude of the full recording, so it may carry information from pixels that were not measured. This is an inference from the data. [Evidence](../../data/README.md)
- Slide 5, benchmark seeds, 60 paired mixed-fault episodes per policy. Accepted artifacts fell by **95.7%**, from 17.10 to 0.73. Injected readings nominated as novelty fell from **5.17 to 0.22** per episode. Final discovery fell by **1.9 percentage points**, with a paired 95% interval from −7.7 to +3.8. [Benchmark table](../../results/full-revision/results.md) · [Per-episode results](../../results/full-revision/episodes.csv)
- Slide 5, “on new seeds.” In 60 new episodes the gated policy found **6.2 points** fewer regions than the ungated control, with a paired 95% interval from 0.6 to 11.6. [Refinement study](../../results/refinement/results.md)
- Slide 6. In the extended replay, **58 of 60 episodes reached 100%** and mean discovery reached **99.48% at call 6,139**. The full raster reached the same mean coverage at **call 9,867** and accepted **33.82** injected artifacts per episode. Both stopping points are measured retrospectively with the reference regions. [Coverage report](../../results/coverage-cost/results.md) · [Full raster](../../results/full-raster/results.md)
- Slide 7. Under mixed faults the agent found **67.5%**, **37.9%** and **12.5%** of the regions on the 1.3, 1.7 and 3 µm maps. On the 1.7 µm map, **66 of 200** calls were inconclusive. The selected gate accepts most drifted readings. Removing the absolute-amplitude descriptor raised retention of fault-free readings on that map from 55% to 83% and admitted 0.42 more artifacts per episode, above the 0.25 margin, so the published gate stays the default. [Refinement study](../../results/refinement/results.md)
- The reported discoveries refer to simulator reference regions. Physical confirmation requires independent measurements. The opening slide shows calls 81 and 68 in one audited episode. [Example calls](../../results/full-revision/demo_cases.csv) · [Executed notebook](../../novelty_vs_quality_control.ipynb)

## Regenerate the figures

From the project root, with the pinned environment active, `python -m scripts.build_rehearsal` rebuilds the seven figures and `rehearsal_kit.zip` from the archived results. The [coverage plot code](../../micnovelty/coverage_cost_report.py) reads the [mean curve](../../results/coverage-cost/mean_curve.csv) and [manifest](../../results/coverage-cost/manifest.json).
