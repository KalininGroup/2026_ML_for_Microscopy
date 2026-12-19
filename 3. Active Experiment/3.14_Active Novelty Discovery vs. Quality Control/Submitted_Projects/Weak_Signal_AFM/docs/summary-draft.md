# When a weak signal follows the tip in conductive AFM

En-Shuo Zhang and Amine Ait Elamiri · University of Cincinnati · [Code](https://github.com/en-shuo-zhang/mic-hackathon-3) · [Video](https://youtu.be/5uEEfLgv1oU)

If the tip in conductive atomic force microscopy (AFM) weakens, nearby measurements can agree for the wrong reason. Checking neighbors is a known idea. We add curve shape, a repeat at the same site and visits to earlier sites to test whether a drop is local.

![The same low reading from three causes](../experiments/same_reading.png)

Across 200 simulated tip failures, local checks labeled the first weak reading a possible discovery 169 times. Revisits removed all 169 labels without losing a single patch detection. Stopping took a median of four more calls. In 200 healthy controls, visits cost 2.17 readings on average with no warnings. With more noise, 10 of 100 healthy scans triggered a warning.

## What gets through the local checks?

A Gaussian process predicts log current. We check curve shape and investigate surprises above three standard deviations. If neighbors disagree, we measure the site again. Across 400 scans we caught 990 of 1,076 added artifacts (92%) and rejected 3 of 18,924 unmodified readings, all at one pixel. Omitting repeats caught 1,041 artifacts but rejected 180 unmodified readings. [Thresholds](threshold.md)

| Sampling strategy | No checks | Four checks | Maps improved |
|---|---:|---:|---:|
| Random | 0.937 | 0.847 | 77 / 100 |
| Spatial spread | 0.952 | 0.816 | 91 / 100 |
| Uncertainty | 0.965 | 0.892 | 68 / 100 |
| Upper confidence bound | 1.307 | 1.253 | 62 / 100 |
| All strategies | 1.040 | 0.952 | 298 / 400 |

Four strategies shared 100 seeds, with 50 readings per scan including extra checks. Map error is RMSE divided by the true map’s standard deviation. Guessing the mean gives 1.0. A robust model scored slightly better overall (0.932) but worse in the three target regions (2.84 vs 2.29 with checks and 2.63 without). Regional errors remain large. [Comparison](regions-and-new-kinds.md)

We designed the shape check for spikes, saturation, contact loss and noise bursts. Detection fell to 38% on five other fault types and 17% on single weak readings with a normal shape. The simulator repeats recorded curves exactly unless we add variation. Real repeats may be noisier or change the sample.

## When nearby readings agree for the wrong reason

If both reference sites fall below 82% of their starting current we warn. Below 50% at both sites we stop and refit without the readings since the last check. We assume a healthy tip at the start.

![Recorded target with two added regions and the two reconstructed maps](../results/summary-maps.png)

In this separate replay sensitivity fell 90% at call 15. Local checks kept 36 affected readings. Reference visits stopped the scan after 20 calls, too few to show any of the three regions. [Replay](../notebooks/novelty_3_14.ipynb)

## Should we correct a weak signal automatically?

| Simulated loss | Local checks | Adaptive visits | Action in 80 scans |
|---|---:|---:|---|
| Healthy | 0.769 | 0.780 | No warnings |
| Sudden 30% loss | 0.818 | 0.835 | 80 warnings, no stops |
| Sudden 90% loss | 2.090 | 0.966 | 80 stops |

In the 30% test, warnings came a median of ten calls after onset and the map kept 22 affected readings on average. Adaptive visits caught 79 of 80 gradual 30% losses and used 45% fewer reference calls on healthy scans. [Steps](step.md) · [Drift](drift.md)

A uniform sample change can mimic a weak tip. On 100 new simulated 30% drops, correcting from reference currents helped only 52 maps if the tip changed. If the sample changed instead, the same correction made 98 maps worse. We keep the original map.

## Can an agent recognize unfamiliar artifacts?

Claude controlled 24 new simulated scans. It excluded 41 of 42 artifacts of the five other kinds. Our rules excluded 18 of 35. The paths differed. On the identical first ten readings per scan, Claude excluded all 19 injected artifacts and our rules excluded 16. Both kept all 221 other readings. Claude flagged more sites outside known regions (36 vs 11) with no clear map improvement. [Agent logs](agent.md)

## What Valency MCP changed

Bond found [Jiang et al.](https://doi.org/10.3390/ma12030459), inspiring revisits and a second test. Shifting curves by 50 and 100 mV triggered warnings in 45 and 100 of 100 scans respectively. We chose the shifts. We found [Ahmed et al.](https://arxiv.org/abs/2112.00600) after building our neighbor check. Our version of their rule caught 20–21% of the four original types and 27–41% of normal-shaped faults (ours caught 17%). We had already planned repeats when Bond found [Martinez-Cantin et al.](https://arxiv.org/abs/1712.04567), who reconsider outliers. [Search log](valency-log.md)

## Data and contributions

We used [mexpsimu](https://pypi.org/project/mexpsimu/0.1.1/) for artificial_defect_cAFM and three PTO recordings. Matching voltage phases on PTO cut false rejections from 624 to 36 but slightly raised map error (0.604 vs 0.599). [Transfer](transfer.md)

Before kickoff we built the simulator interface, sampler, plots and shape, surprise and neighbor checks. We added repeats, tip monitoring, experiments and the interactive replay during the event. Claude Code and Codex assisted with code and drafts. All tests here use simulated faults.
