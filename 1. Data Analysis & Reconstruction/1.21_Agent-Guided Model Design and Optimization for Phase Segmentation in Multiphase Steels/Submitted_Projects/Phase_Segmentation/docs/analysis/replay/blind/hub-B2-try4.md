# Blind replay: hub-B2 try 4

## Default pick
`martensite_weight` 2, the first candidate the last analysis names. It aims at the high-martensite fields, which are under-predicted.

## Candidates considered
1. `martensite_weight` 2. It targets the high-field under-prediction (−0.92 pp in try 2, the kept config). But low and mid fields are already over-predicted (+0.58 / +1.22 pp), so a global push towards martensite likely makes those worse and raises `frac_mae_pp`. Precision would probably fall too.
2. `augment` flips+brightness+scale. Try 3 refuted "under-trained", so the limit is more likely generalisation from 143 fields. The hardest fields (76, 99) have correct fractions but wrong shape and position, which is a feature or generalisation problem, not a threshold problem. Brightness also mimics real SEM contrast and brightness drift between fields.
3. `postprocess` closing. It needs no retraining risk, but it fills gaps between nearby islands. It could raise `false_regions` and the fraction over-prediction in low and mid fields, and it does nothing for the boundary band.
4. `lr` 0.0001. The mirror of try 3. Nothing shows the 0.0003 run over-fits, and with 8 minutes of cosine decay a smaller lr more likely under-trains.

## Literature calls
1. search "data augmentation scale brightness SEM steel microstructure segmentation": 5 hits. The most relevant was W4389057038, "Training Tricks for Steel Microstructure Segmentation with Deep Learning" (2023, SEM steel, ferrite/martensite dataset).
2. read W4389057038 (augmentation question): P19 defines "strong augmentation" as flips, rotation, cutout and photometric (brightness/contrast) distortion. P31 says the tricks improved accuracy "in most cases". P30 says the change on the ferrite dataset "is not obvious".
3. read W4389057038, Table 4 (ferrite dataset): stacking the tricks raised ferrite IoU 71.19 → 72.32 → 73.75 %. The checkmarks were lost in the extraction, so I cannot attribute a single step to strong augmentation.
(1 call unused.)

## Card
```json
{
  "changes": [{"setting": "augment", "value": "flips+brightness+scale"}],
  "hypothesis": "If augmentation is widened from flips to flips+brightness+scale (kept focal+dice U-Net/ResNet-34, lr 0.0003, everything else unchanged), then martensite IoU rises by about 0.006 over 0.8128, because try 3 showed the model is not limited by under-training, so the remaining error is a generalisation problem from only 143 fields: the hardest fields (76, 99) have nearly correct fractions but wrong shapes and positions, and random brightness mimics the field-to-field SEM contrast drift while random scale varies the apparent size of martensite islands, both of which should make the learned ferrite/martensite features less tied to the training fields.",
  "metric": "iou_martensite",
  "direction": "up",
  "expected_size": 0.006,
  "falsified_if": "iou_martensite rises by less than 0.002 (inside seed noise) or falls, or frac_mae_pp worsens by more than 0.5 pp (e.g. because the model under-fits within 8 minutes with the harder augmented data).",
  "evidence": [
    {
      "passage": "W4389057038/P31",
      "quote": "Based on the above results, transfer learning, strong data augmentation, and enlarging the receptive field have improved model prediction accuracy in most cases, indicating that these techniques can play a positive role without significantly increasing computational complexity.",
      "supports": "augment",
      "expect": "For: stronger augmentation (including random brightness) usually raises IoU on SEM steel segmentation, at no extra compute, which matters under the fixed 8-minute budget."
    },
    {
      "passage": "W4389057038/P30",
      "quote": "Figures 5c-e and 6c-e show the segmentation results of the models on the ferrite dataset, and the transformation is not obvious after adding training techniques.",
      "supports": "augment",
      "expect": "Against / caution: on their ferrite-martensite dataset (26 images, different steel) the visible gain was small, so the expected size stays modest (about 0.006, just above the keep threshold)."
    }
  ],
  "own_reasoning": "martensite_weight 2 was rejected because low and mid fields are already over-predicted (+0.58 / +1.22 pp), so a global push towards martensite would likely worsen frac_mae_pp. lr 0.0001 was rejected because try 3 gave no sign that 0.0003 over-fits. Closing was rejected because it does not touch the boundary band and could add false regions. Scale augmentation was not specifically covered by the paper; it rests on the observation that martensite islands vary widely in size (per-field fraction 7-64%)."
}
```

## Why this card
With one try left, I wanted the lever that the evidence points to and that is least likely to break the fraction score. Try 3 refuted under-training, and the remaining hard fields fail on shape rather than fraction, which points to generalisation from a small train set. Augmentation addresses that. martensite_weight 2 addresses only the high-field bias and would likely worsen the low and mid fields. The one steel-SEM paper found supports strong augmentation "in most cases", with a small gain on its ferrite/martensite set. So I predict a gain just above the keep threshold, not a large one. The result is interpretable either way: a null result says the data variety is not the bottleneck either.

## What made the decision hard
- The last analysis offers "spend the try on seed reruns" as an option, but the card format has no way to submit a rerun without a change, and the system prompt treats reruns as a section 7 team decision. I treated the try as a config change.
- The Table 4 extraction lost the checkmarks, so I could not attribute the effect size to augmentation alone. The paper's data (26 images, different steel, DeepLabV3+) also only loosely matches ours.
- I don't know the exact scale range or how much heavier augmentation slows convergence in 8 minutes. Under-fitting is the main risk, and the try 3 result shows this budget is sensitive.
- The bundled option `flips+brightness+scale` puts two ideas into one setting, so a gain or loss can't be split between brightness and scale.
- No per-field training curves were available, so neither over-fitting nor under-fitting at lr 0.0003 is actually shown.
