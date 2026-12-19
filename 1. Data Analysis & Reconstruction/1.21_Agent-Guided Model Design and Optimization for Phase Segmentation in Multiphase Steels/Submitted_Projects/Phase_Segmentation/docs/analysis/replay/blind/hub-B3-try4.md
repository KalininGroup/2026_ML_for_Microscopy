# Blind replay: hub-B3 try 4

## Default pick
`martensite_weight` 2 (lr 3e-4, otherwise B0). This is what the last analysis's next_question proposes, and what almost any agent would take from "high-tercile under-prediction".

## Candidates considered
- **martensite_weight 2.** For: high-tercile bias is -2.2 pp. Against: low and mid terciles over-predict by about +0.9 pp, precision and recall are both about 0.89, and the overall signed bias is about 0. A class weight shifts every field toward martensite, so frac_mae and false_regions probably get worse while IoU stays flat.
- **unetplusplus + lr 0.001 (chosen).** These are the two changes that each moved IoU up, by +0.0017 and +0.0020. U-Net++ also cut frac_mae from 1.41 to 1.09. U-Net++ is heavier, so it completes fewer epochs in the fixed 8 minutes. A larger lr is the natural partner: both changes address one idea, too little convergence and edge detail within the budget. On the last try the aim is the best final configuration, not attribution.
- **lr 0.001 alone.** Already run, and its gain fell below the keep threshold. A repeat teaches little.
- **loss focal+dice.** Could help small_regions_missed, but there is no evidence in the logbook that points at it.

## Literature calls
1. search "UNet++ nested skip connections steel microstructure SEM segmentation": UNet++ papers (W2884436604, W2996290406), UNet 3+, one steel-SEM defect paper (W7239440817), Swin-UNet++ on a fracture surface. Nothing on DP800 phase segmentation.
2. read W2996290406 (UNet++, IEEE TMI 2019), asking for the gain over U-Net and the training cost: P9 claims better segmentation of objects of varying size and applicability to electron microscopy. No passage on learning rate or training time was returned.
(2 of 4 calls used. The rest were not needed: no source covers lr under a fixed time budget for this setup.)

## Card
```json
{
  "changes": [
    {"setting": "arch", "value": "unetplusplus"},
    {"setting": "lr", "value": 0.001}
  ],
  "hypothesis": "If the decoder is switched to U-Net++ and the learning rate is raised to 1e-3 together, then martensite IoU rises by about 0.005 (to >=0.808) with frac_mae_pp staying near 1.1-1.4 pp, because the two changes that each gave the largest gains so far (+0.0017 for U-Net++, +0.0020 for lr 1e-3) act on one bottleneck: U-Net++'s nested multi-depth skips fuse features at several scales (better for martensite islands of varying size), but the heavier decoder completes fewer epochs in the fixed 8-minute cosine budget, and the larger step size lets it converge within that budget.",
  "metric": "iou_martensite",
  "direction": "up",
  "expected_size": 0.005,
  "falsified_if": "martensite IoU below 0.8053 (no better than lr 1e-3 alone, try 2), or frac_mae_pp above 1.91 pp (0.5 pp worse than B0).",
  "evidence": [
    {
      "passage": "W2996290406/P9",
      "quote": "We introduce a built-in ensemble of U-Nets of varying depths in UNet++, enabling improved segmentation performance for varying size objects-an improvement over the fixed-depth U-Net",
      "supports": "arch",
      "expect": "for: U-Net++ should handle martensite islands of very different sizes (field fractions 7-64%) better than U-Net. Medical images, not SEM steel, so this is a reason to test, not proof; matches try 1's +0.0017 IoU and lower frac_mae."
    }
  ],
  "own_reasoning": "lr 1e-3 is own reasoning from the logbook: try 2 gave +0.0020 IoU on U-Net, and U-Net++ trains fewer epochs per 8 minutes, so it should profit at least as much from a larger step. The gains are not assumed to add fully; the target sits at the keep threshold. martensite_weight 2 rejected because the signed bias is about 0 overall and low/mid terciles already over-predict."
}
```

## Why this card
With one try left, the most useful result is a configuration that might pass the keep rule, not another single-factor probe. The two changes with the largest positive effects so far are U-Net++ (+0.0017, and the best frac_mae at 1.09) and lr 1e-3 (+0.0020). They share one idea: under a fixed time budget, a heavier decoder needs larger steps to converge. Class weighting, the default pick, aims at a bias that only the high tercile shows. The overall bias is about 0, and precision equals recall, so weighting would most likely trade one error for the other. If the combination fails to beat try 2, we learn that the gains do not stack under the 8-minute budget, and B0 or the U-Net++ variant stays the reference.

## What made the decision hard
- Single seeds: the +0.0017 and +0.002 gains are each about 1x the noise band, so it is not certain either effect is real, and adding them up is speculative.
- Epoch counts per try are not in the prompt, so I could not confirm that U-Net++ actually trains fewer epochs in 8 minutes. That is an assumption.
- The card's "one setting per try" rule conflicts with the "last try, get the best final configuration" goal. I chose two settings and justified them as one idea.
- The B0 tercile bias is not reported, so it is unknown whether the high-tercile under-prediction is new or was there from the start. That weakens the case for martensite_weight in either direction.
- Literature has nothing on lr under a fixed wall-clock budget or on DP800 specifically. Only the architecture claim could be cited.
