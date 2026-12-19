# 3.19 Know when to stop (F1, 16 Dec)

Run: `kaggle/run.py` trains the segmenters (Kaggle, two T4, about 35 min); then `python policy.py` (seconds) gives `policy.json`, `roi_results.csv`, `error_cost_coverage.png`.

**Method.** Four U-Nets (ResNet34 and EfficientNet-B3, two seeds each) trained on two specimens, tested on the third. The answer is their mean carbide share.
The warning signal is how much the four models and three zoom levels disagree on the image already taken. A line turns disagreement into a predicted error; it is fitted on the two training specimens only, with models that saw just one of them.

| Specimen-held-out, 12 regions | Error (pp) | Accepted | Wrongly accepted (> 5 pp) | Cost (M) |
|---|---|---|---|---|
| Starter: training mean / always low / always high | 14.26 / 20.06 / 20.97 | 100 % | | |
| Ours, always low dwell | 2.40 | 100 % | 1 of 12 | 0.42 |
| Ours, re-image the most uncertain 1 of 4 | 1.84 | 100 % | 0 | 3.04 |
| Random 1 of 4, seeds 0-19 | 2.07 (1.82-2.45) | 100 % | | 3.04 |
| **Ours, one region at a time, may abstain** | **1.68** | 83 % (10 of 12) | 0 | 3.91 |
| Ours, always high dwell | 1.62 | 100 % | 0 | 10.91 |

**Findings.**
- Better segmentation does most of the work: 11 of 12 regions are within 5 pp from the cheap image alone.
- The one that is not (AsCast_Detail_Nital, 6.6 pp off) has by far the highest risk. High dwell brings it to 2.2 pp, but the rule still abstains on it and on AsCast_Detail_Vilella (3.8 pp): two cautious refusals that were in fact fine.
- Asking at 2, 3, 4 or 5 pp gives the same decisions; at 6 pp one fewer re-image and 75 % accepted.

**Limits.**
- Confident errors: the two Q980_9h_AC overview regions are 4.0 and 4.8 pp low with a predicted error of only 1.2-1.3. All four models share the bias, so disagreement cannot see it. They pass only because the tolerance is 5.
- Choosing which regions to re-image beats random clearly for 1 of 4 only (3 % of all possible choices do as well); for 2 of 4, 18 % do; for 3 of 4, 55 %. One region drives this.
- Three specimens, 12 regions. All four re-images fall on AsCast, so the rule partly says "unfamiliar specimen". No claim about new alloys.
- The network settings were fixed before testing. The decision rule was written after I had seen the per-region test errors; its weights never use the held-out specimen, but the choice of signal is not blind.
- Overlap (IoU) is not in the table. Cost is dwell time x pixels, not real time or dose. Masks are approximate.
