# Studies

Rohitdutt Pujari · challenge 1.18 · [Front page](../README.md) · [Findings in full](../docs/Findings.md)

Each folder is one study with its own README. Folder names are kept as they were when the protocols were hashed, because the locked scripts refer to each other by name.

## Follow-up studies

These were run after the archived benchmark and change none of its files. "Hashed first" means the protocol was written and its hash recorded before the run. A lock is my own record of the order of work and cannot be checked independently from this repository.

| Folder | Question | Outcome | Hashed first |
|---|---|---|---|
| [evidence-118](evidence-118/README.md) | What does a lost spacing look like, and what is the trade-off per image? | Frame 4 loses seven spacings and six return when filtering first. The warnings catch 94% of synthetic failures with 69% false alarms and warn on everything on the ten frames | Yes |
| [rule-118](rule-118/README.md) | Is filtering first the starter at another cutoff, and can that recover spacings without labels? | The equivalence holds. The recovery rule failed its 90% bar (36% on synthetic images) | Yes |
| [equivalence-118](equivalence-118/README.md) | Does the equivalence hold on two series the control had not seen? | Yes, on 525 of 525 frames. The equivalent cutoff there is 0.28 and 0.30 | Yes |
| [method-118](method-118/README.md) | Does the starter run at the smaller of 0.25 and the equivalent cutoff measure more spacings than as shipped, on images not scored before? | Yes, by the registered criterion: 1.27 points more on 10,000 synthetic images (1.22 to 1.32), with 6,416 against 3,415 extra detections. A cutoff tuned with labels fell below the starter's F1 | Yes |
| [ensemble-118](ensemble-118/README.md) | Does an ensemble of denoising networks with a member vote measure more lattice spacings than the starter's smoothing on single frames, and does a two-part score rank the measurable ones better than the evidence score? | Yes to both, by the registered rules. 97.3% against 90.6% of 46,550 spacings with lower error and 391 against 947 spurious detections. The score is 6.9% better, and its gain comes from filter-bank spread, not from the networks. Run afterwards: 508 against 455 of 514 spacings on the ten frames, and fewer spacings than the starter on the Wei images | Yes. The held-out blocks had been scored before for other outcomes |
| [wide-118](wide-118/README.md) | Does training the ensemble on a wider range of column spacings remove its loss on the Wei images? | One of two registered rules. The retrained ensemble measured 67.3% of 27,804 reference spacings against 49.8% for the first one (17.4 points, 7.4 to 28.0), which met its rule. Against the starter's 64.5% the gain was 2.7 points (−5.6 to 10.6), which missed, with 2,482 against 38,627 extra detections. A second protocol then tested the retrained ensemble on the held-out repeated scans: 99.6% of 46,550 lattice spacings against 90.6% for the starter (9.0 points, 8.2 to 10.0) with 12 against 947 spurious detections, both rules met. Run afterwards, it measured 85.0% on closely spaced procedural scenes against 94.9% for the first ensemble. |
| [judge-118](judge-118/README.md) | Can a detector decide whether a spacing lost to a raised cutoff was real, where three scores could not? | Registered rule met. Keeping a lost spacing when the retrained ensemble has a detection within 2.25 px of both raw peaks kept 96.8% of 5,908 real cutoff losses and cleared 96.5% of 1,229 spurious ones (94.9 to 97.9; bar 95% and 80%). The radius was chosen on two development blocks; at 2.0 px it would have missed. Given the same retention afterwards, the best earlier rule cleared 81.9%; with the starter's own detections as judge the rule cleared 78.1%. |
| [score-118](score-118/README.md) | Do the new scores close the two failures of the evidence score: spurious spacings lost to a raised cutoff, and ranking on the ten experimental frames once the border is removed? | One of three registered rules. At a cutoff of 0.55 the combined score cleared 48.5% of spurious cutoff losses and a rule that also reads the networks 72.2%, against 64.0% for the evidence score and a bar of 80%. On the 306 interior spacings of the ten frames the combined score ranks 9.9% better than the starter's confidence, interval clear of zero | Yes |
| [denoisers-118](denoisers-118/README.md) | Do median or Wiener filters keep measurements better than Gaussian smoothing? | No. Both missed the registered criterion | Yes |
| [physics-118](physics-118/README.md) | How much of a Ti displacement is read back, with thermal motion and thickness? | 0.78 at 3.1 nm and 0.61 to 0.71 beyond. Three thicknesses pass every gate. Two registered expectations failed | Yes, two amendments |
| [convergence-118](convergence-118/README.md) | Has the gain converged with phonon configurations, and does focus matter? | The convergence rule was missed narrowly. The gain depends on focus | Yes |
| [smoothing-118](smoothing-118/README.md) | Does smoothing change the simulated gain? | It lowers it by 0.013 to 0.022. One plane "no material change", two inconclusive | Yes |
| [repeat-118](repeat-118/README.md) | Can spurious spacings be flagged without labels, against repeated-scan truth? | Yes at the starter's cutoff: 98.4% of real spacings kept, 97.0% of spurious ones cleared | Yes |
| [repeat-118/stress](repeat-118/stress/README.md) | Does that hold for cutoff losses at a raised cutoff? | Returned spacings were real (817 of 830). The score cleared 64.0% of spurious ones against a bar of 80% | Yes, after the parent result |
| [ranking-118](ranking-118/README.md) | Does the same score rank the spacings that stay measurable after smoothing better than the starter's confidence? | Against the confidence, yes: 7.5% lower error across rejection levels, rule met. Against the cutoff margin, 4.0%, rule missed. On real spacings alone it ranks error only weakly | Yes. The held-out blocks had been scored before for another outcome |
| [ranking-frames-118](ranking-frames-118/README.md) | Does the score also rank spacings on the ten experimental frames? | The registered rule was met (29.8% and 32.7% lower error), but a check made afterwards traced it to the image border, where the fitted references stop. On the 306 interior spacings the score is 4.3% below the confidence, interval includes zero. Nothing is claimed | Yes. The frames were familiar and the border check is post hoc |
| [trust-118](trust-118/README.md) | Does a reference-blind model beat simple baselines at finding real spacings? | Not by the 3-point rule. Exploratory | Yes |
| [app-118](app-118/README.md) | The cutoff audit app | Self-test and a 37-step headless test | No protocol |

## The archived benchmark

The baseline evaluation, kept as written. Its 494 file hashes are checked by `check.py`. Three of its numbers are qualified by the later studies. See [the benchmark page](../docs/Benchmark.md).

| Folder | Contents |
|---|---|
| [benchmark](benchmark/README.md) | The challenge task: starter baseline, smoothing comparison, review flags, the frame viewer and notebook |
| [pairs](pairs/study/README.md) | Pair-by-pair review after smoothing on 94 Wei fields |
| [neighbours](neighbours/README.md) | Pairs that fail because the nearest neighbour changed |
| [identity](identity/README.md) | Column identity and spacing reliability across two detectors and five cohorts, with data and licence notes |
| [cells](cells/README.md) | Five-site displacement on Sm-BFO cells |
| [uncertainty](uncertainty/README.md) | The error forecast for a displacement and its offline map |
| [reference-swap](reference-swap/README.md) | The same predictions scored against four reference choices on the first SrTiO₃ stack |
| [shift-study](shift-study/README.md) | Known displacements in a static crystal, optical controls and per-cell observations |
| [acquisition-check](acquisition-check/README.md) | The transfer test of the error radius on a separate 500-frame SrTiO₃ acquisition |
| pitch | Video, transcript, subtitles and an earlier two-page report. They predate the later studies and are left out of the public copy |
