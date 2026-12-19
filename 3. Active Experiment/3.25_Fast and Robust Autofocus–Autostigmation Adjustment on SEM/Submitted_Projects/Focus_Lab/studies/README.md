# What the controller gets right, and where it fails

This folder contains the analyses that followed the [portable focus study](../focus/README.md). The same recordings informed the design and evaluation. I froze Agreement on 17 December 2026. All percentages below describe offline development results.

## Reaching the setting and stopping there

With 20 requests on the authors’ volume folds, Agreement visited the target in 75.21% of runs and PPO in 75.22%. They often reached it on different starts. Both visited in 62.21% of matched start and seed pairs. Those shared visits account for 19.57 of the 26.23 percentage points separating their final exact rates. The nine seed pairs per start share data. [Joint results](Robustness%20325/joint.csv) · [Definitions and code](Robustness%20325/match.py)

**Why does an earlier report give 40.30% for Agreement by image 20?** That run had 25 requests available and only counted correct stops already made by request 20. With a 20-image cap from the outset, the controller plans a shorter search and stops correctly in 74.72%. The stopping decision depends on the budget. [Earlier trajectory statistic](../focus/results/focus/comparison.csv) · [Budget-specific results](Robustness%20325/stop.csv)

| Cap | PPO | Stop at four-slot cutoff | Four-slot return | Two-slot return | Six-slot return |
|---|---:|---:|---:|---:|---:|
| 20 | 48.49% | 38.86% | 62.95% | 69.33% | 53.78% |
| 25 | 66.12% | 59.81% | 75.81% | 77.93% | 72.11% |

Four was the primary reserve. Two and six were prespecified sensitivity settings. After seeing the two-slot result, I compared it with a uniform draw among previously visited positions at the same return cost. That control scored 58.59% and 70.85%. Two slots improved mean exact, strict and request count on each of 40 volumes after averaging seeds. Individual correct stops were still lost. The policy sees a new score and changes its trajectory. This test cannot isolate the effect of STOP alone or identify a universally optimal reserve.

[Protocol](Robustness%20325/protocol.txt) · [Stop at cutoff](Robustness%20325/graft_control_summary.csv) · [Equal-cost comparison](Robustness%20325/equal_summary.csv) · [Per-volume wins and losses](Robustness%20325/graft_by_volume.csv) · [Reproduce the intervention](../replay_returns.py)

## How fragile is Agreement?

* **Dates.** Compared with the earlier hybrid, Agreement gained 3.74 points exact and 13.15 strict on held-out dates at 25 images. Omitting one date at a time left a gain of 2.19 to 5.12 points exact. The two-sided sign-flip tail area was 0.125 for exact and 0.015625 for strict. These unadjusted comparisons use seven dates. [Paired comparisons](Robustness%20325/paired.csv)
* **Difficult conditions.** One combined August holdout reached only 54.02% exact. On 8 October the earlier hybrid won on exact. Six refits reached the 480-epoch cap. Longer fits removed the warnings but retained the October loss. [Grouped refits](Robustness%20325/refit_summary.csv) · [Convergence](Robustness%20325/convergence_summary.csv)
* **Ablations.** In the date split, removing the late trip, focus probe or final return individually gave 82.71%, 83.75% and 83.28% exact. Removing all three gave 81.11%. The components interact. Removing the learned jump gave 80.12%. Keeping the jump without checking the sign gave 83.79%. [All variants](Robustness%20325/ablation_summary.csv)
* **Rescue.** A directional stigmator probe corrected 411 paths on volume 35 and nine on volume 38. Both volumes came from the same date. The gain from 84.24% to 84.72% failed the planned test on difficult volumes. I kept the original controller. [Rescued paths](Robustness%20325/rescued.csv) · [Difficult cases](Robustness%20325/difficult.csv)
* **Local peaks.** Allowing two-step moves increased the fraction of starts with a strictly improving route from 94.35% to 98.95% on the weak-axis score. The calculation sees the whole grid and ignores the cost of discovering an improving move. It bounds strictly ascending routes only. [Landscape](Robustness%20325/landscape.csv) · [Geometry code](Robustness%20325/geometry.py)
* **Confidence.** The stopping and alarm tests did not justify replacing the frozen policy. A high score can occur on a wrong peak. Avoid interpreting the displayed model output as a calibrated probability. [Criteria](Reliability%20325/rules.txt) · [Risk results](Reliability%20325/risk.csv)
* **Baselines.** The larger [screen](Robustness%20325/screen_summary.csv) uses 12 starts per volume. Several methods had limited tuning, calibration or training. The [settings](Robustness%20325/screen.txt) explain what was reduced. This is a compatibility check, not a ranking of fully trained methods. [Classical runs](Robustness%20325/classical_all.csv) · [Date selection](Robustness%20325/classical_dates.csv)

## What the simulator and external images tell us

| Study | Finding |
|---|---|
| [Optics](Optics%20325/Results.md) | Under large astigmatism, the weak direction picked nominal focus in 79.72% of comparisons versus 38.10% for total gradient energy. This is a pairwise cue test. |
| [Public transfer](Public%20transfer%20325/Protocol.md) | The [external pairs](Public%20transfer%20325/focus_summary.csv) test measurement components. They do not provide independent closed-loop validation. |
| [Blind calibration](Blind%20calibration%20325/Results.md) | Spending eight requests on calibration cut recorded exact stops to 57.54% at a cap of 25. |
| [Target departures](Target%20departures%20325/Results.md) | In simulation, temporary magnification helped on reused centers. A return veto failed. |
| [Acquisition choice](Acquisition%20choice%20325/Results.md) | On shifted simulated fields, a fixed magnification and gain setting reached 107/128. Paper accounted for 15 of 21 misses. |
| [Paper visibility](Paper%20visibility%20325/Results.md) | Across eight new sites on one simulated paper model, automatic cropping reduced exact stops from 7/64 to 3/64. |
| [Repeat control](Reliability%20325/paired_summary.csv) | With matched noise, a timed repeat on paper yielded 10/64 versus 11/64 with full-frame search. Both reached 52/56 on other surfaces. |

EDMORE supplied simulated fields. The [DeepFocus check](../focus/analysis/external/README.md) used physical images to evaluate a directional cue. Neither establishes that the complete controller works on new physical specimens.

## Scope of the archive

Use the [reproduction guide](../docs/Reproduce.md) for executable entry points. The full portable controller, training code, weights and input features live in [focus](../focus/). The additional study folders contain analysis source, protocols, selected intermediate data and saved results. The original standalone research scripts can assume private workspace paths, external datasets, fitted caches or simulator dependencies. Use the root replay for the PPO return experiment. Some historical scripts write outputs and should be run in a separate scratch copy.

[Decision](Decision%20325/cap_means.csv) records the budget study. [Reliability](Reliability%20325/summary.csv) covers seven budgets and stopping controls. For date and volume splits at 20 and 25, use the newer three-seed [Robustness table](Robustness%20325/stop.csv). The 33-volume joint holdout uses one seed. A volume can share a specimen with another volume. A new operator-labelled recording session with specimen identities would be the most useful next test.
