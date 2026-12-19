# Earlier practice panels and attempted improvements

These are three separate simulations from before the [63-column comparison](CONFIRMATION.md). They address different questions. Do not pool instruments, masked repeats or calibration observations to make a larger validation claim. Each recorded column used the same 102-image, 51-unit schedule. An earlier set of 32 **training** columns is separate from the first 32 **evaluation** columns below.

![The 32-, 16- and 40-instrument panels give separate height errors. In the last panel three corrections fell back and two returned fits missed by more than 5 mm.](figures/height.png)

## 32 instruments · What did regression add?

The full method achieved 0.961960, the highest mean among [12 tested methods](data/source/first32.csv). The original solver scored 0.951386, the strongest physical fit 0.954326, the strongest fixed offset 0.959773, the displacement regression 0.960963 and the variant omitting the additional gun-current term 0.961672.

The improvement over the original was 0.010574 [0.008813, 0.012308], with 32/32 score wins. Against displacement it was **0.000996 [0.000403, 0.001531]**, with 27/32 wins. Gun deflector position MAE improved by 0.097 mm [0.015, 0.178] from 0.345 to 0.248 mm. Both fits covered all 52 properties on only 11/32 columns. The physical and simpler-regression comparisons passed the intended incremental tests. The complete fit had 90/96 gun intervals covered and no update failures. Eight fits of the alternative square-detector check reached their iteration limit and were retained.

The added gun-current term contributed 0.000288 [0.000163, 0.000408] to the score. Its axial reduction was just 0.0097 mm [−0.0056, 0.0253], so the requirement for both lower limits to exceed zero failed. The full estimator used centered current residuals on 24 columns, paired residuals on one and neither on seven.

One practice identifier also appeared in a prior lower-level design study. The prespecified sensitivity excluding that identifier gave 0.000981 [0.000342, 0.001524] over displacement. This qualification belongs with the result. The [reported sensitivity and branch counts](data/reported.csv) are transcribed aggregates. The 95% paired percentile intervals over 100,000 whole-column draws reselect the strongest alternative in each designated comparator group.

[32-column contrasts](data/source/first32_paired.csv) · [Grouped comparisons](data/contrasts.csv).

## 16 instruments · What happens with fewer usable camera views?

The natural-image comparison was secondary to a test of retrying a failed optimizer. With full support, the correction scored 0.969220 versus 0.968124 for displacement, a paired 0.001096 [0.000548, 0.001722]. Height MAE fell from 0.261 to 0.147 mm. All 52 intervals covered on 8/16 columns for both methods. No failed fit triggered a retry, leaving the recovery question unresolved.

In a stress check each instrument retained every possible pair of the four deflected spot observations in turn. The four current readings remained available. These are 96 correlated masks from **16 instruments**. Masks were averaged within instrument before paired inference. They neither reduce the original exposure cost nor test a physically shorter acquisition.

The score difference became 0.000746 [−0.000165, 0.001500]. The position advantage was 0.065 mm [−0.060, 0.169]. The full correction incurred nine masked errors above 2 mm versus eight for displacement. None of the stress fits triggered the optimizer rescue either. Accurate convergence status alone could not identify those large errors. These intervals use 100,000 whole-column resamples.

[16-column means, support and trigger counts](data/source/support16.csv) · [Paired contrasts](data/source/support16_paired.csv).

## 40 instruments · Do the gains replicate and do the intervals work?

The corrected score rose from 0.953180 to 0.963038 against the original fit, a gain of 0.009859 [0.007707, 0.011820]. There were 34 wins, three ties and three losses. Mean absolute gun deflector position error fell from 1.825 to 0.601 mm, a reduction of 1.224 [0.755, 1.653] mm. There was **no displacement-only control** on these 40 columns. Do not attribute the full reduction to the spot-radius feature.

The numerical effect sizes passed the thresholds. The reliability requirement failed. Three updates retained the original result. Two other completed fits missed the axial position by more than 5 mm. All remained in the aggregates. A separate set of 39 columns supplied the simultaneous interval calibration and included another failed update. The observation that all four failures were among the seven instruments with exactly two accepted spots is post hoc across both groups. It was never a validated rejection rule.

[40-column paired means and differences](data/source/joint40_paired.csv) · [Reported failure counts](data/reported.csv) · [Interval comparison](UNCERTAINTY.md).

![Paired score changes show smaller gains against stronger regressions and an interval spanning zero during the masked-view stress check.](figures/score_comparison.png)

## Auxiliary studies outside the scored pipeline

**Shorter schedules.** In a 32-column training replay, an 84-image fixed schedule scored 0.966478 versus 0.966568 for the 102-image reference. Its simulated cost was 42 units instead of 51. An 80-image schedule saved 11 units with a score loss of 0.000565 [0.000024, 0.001066]. It cleared a development screen, but its upper loss endpoint exceeded the 0.001 tolerance. In a separate design replay the adaptive 80-image option trailed its best fixed alternative by 0.000457 [−0.000253, 0.001481] in loss units. These were subsets of a previously measured sequence. They do not establish equivalence, physical dose savings or performance of a newly ordered session.

[Fixed schedules](data/source/fixed_development.csv) · [Fixed contrasts](data/source/fixed_development_contrasts.csv) · [Adaptive schedules](data/source/schedule_development.csv) · [Adaptive contrasts](data/source/schedule_development_contrasts.csv).

**Two extra rotation views.** A separate synthetic angle test priced each pair at one additional unit. With an independent orientation reference the learned reader gained just two correct decisions over disk edges on 1,200 nominal attempts, and six on 600 blurred attempts. Under motion both made 345 mistakes among 581 decisions on 600 attempts. This did not establish a remedy for the historical rotation misses.

**Four extra views.** In a different synthetic model an alternating disk-edge readout used two units. It resolved 192/384 linear-motion and 212/384 curved-motion cases correctly against 184 and 201 for the strongest nonalternating control. Neither gain met the ten-percentage-point target. Unmodeled cubic motion gave 176 wrong decisions among 321 issued. Command-linked motion gave 196 wrong among 314. Without independent bounds on orientation and motion, withhold the absolute angle. These were manufactured angle tasks, separate from the 52-property solver and its costs.

[Two-view results](data/source/rotation_two.csv) · [Two-view cost](data/source/rotation_two_budget.csv) · [Four-view results](data/source/rotation_four.csv) · [Four-view cost](data/source/rotation_four_budget.csv).
