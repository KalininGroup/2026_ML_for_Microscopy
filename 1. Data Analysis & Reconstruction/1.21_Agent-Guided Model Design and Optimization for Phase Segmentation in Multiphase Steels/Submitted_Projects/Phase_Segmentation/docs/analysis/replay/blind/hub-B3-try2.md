# Blind replay: hub-B3 try 2

## Default pick

`lr: 0.001`, which is the first example in the analysis's next_question ("trains more effectively in 8 minutes"). Almost any agent would take it straight from the prompt.

## Candidates considered

1. **lr 0.0003 -> 0.001.** Tests the "compute-limited" cause. But the packet gives no epoch count or loss curve, so under-training is unconfirmed. And try 1 was the heavier U-Net++, while the current best is the plain U-Net, which runs faster per epoch. A 3x higher lr on a pretrained encoder with AdamW also risks instability.
2. **augment flips -> flips+brightness.** The errors look like field-to-field variation, not capacity: the worst field (85) is spatially wrong with its fraction right, and the signed fraction error flips sign by tercile (+0.67/+0.68/-0.92 pp). Brightness/contrast jitter targets SEM contrast differences between fields, with only 143 training fields.
3. **augment flips -> flips+brightness+scale.** Same idea, plus scale. All fields seem to share one magnification, so scale jitter could teach invariance the validation set does not need, and it would confound the brightness effect.
4. **martensite_weight 1 -> 2.** Targets the -0.92 pp under-prediction in high-martensite fields. But the overall signed bias is about 0 (-0.05 pp) and low/mid fields already over-predict, so this would likely hurt frac_mae there.

## Literature calls (2 of 4 used)

1. search "data augmentation SEM micrograph segmentation dual-phase steel martensite U-Net" -> U-Net (2015), Complex-Phase Steel UNet (Materials 2023, W4388858758), Nature Comms 2021 microstructure inference, an EBSD DP-steel paper, a DP-steel field predictor.
2. read W4388858758 (augmentations and their effect) -> P31: intensity, gamma and HE augmentations, motivated by SEM brightness/contrast variation. P59: "Stock UNet with Custom Augmentation (CA) shows a moderate enhancement in performance over the RA variant". Different steel (complex-phase), 27 images, MPA/Dice metric, and confounded with zoom/rotation, so this is weak support.

## Card

```json
{
  "changes": [{"setting": "augment", "value": "flips+brightness"}],
  "hypothesis": "If brightness/contrast jitter is added to the flip augmentation (augment flips -> flips+brightness, all else as the current best U-Net/resnet34), then martensite IoU rises by about 0.005, because the remaining errors look like field-to-field variation rather than a capacity limit: U-Net++ did not reduce boundary error, the worst field (85) is spatially wrong although its fraction is right, and the signed fraction error changes sign between low/mid (+0.67/+0.68 pp) and high-martensite fields (-0.92 pp). With only 143 training fields, intensity jitter should make the gray-level threshold between ferrite and martensite less tied to each field's SEM contrast, and so generalise better to the 20 validation fields.",
  "metric": "iou_martensite",
  "direction": "up",
  "expected_size": 0.005,
  "falsified_if": "iou_martensite rises by less than 0.002 (inside the seed band, i.e. below 0.8053) or falls, or frac_mae_pp gets more than 0.5 pp worse (above 1.912); also count it against the mechanism if the high-tercile signed fraction error does not move towards 0 by more than 0.18 pp.",
  "evidence": [
    {
      "passage": "W4388858758/P31",
      "quote": "We incorporated random intensity fluctuations into our images, introducing variations in brightness and darkness to diverse lighting conditions or material properties.",
      "supports": "augment",
      "expect": "For: intensity augmentation is a standard choice for SEM steel segmentation to handle brightness variation; suggests flips+brightness is reasonable here. The paper uses a different steel and 27 images, so it motivates the test, not the size."
    },
    {
      "passage": "W4388858758/P59",
      "quote": "The Stock UNet with Custom Augmentation (CA) shows a moderate enhancement in performance over the RA variant.",
      "supports": "augment",
      "expect": "Weakly for: tailored augmentation (incl. intensity/gamma/contrast) gave a moderate gain over generic augmentation. Confounded with zoom/rotation and with a different metric (MPA/Dice), so I expect a small gain (~0.005) at best."
    }
  ],
  "own_reasoning": "Chose brightness without scale so the try tests one idea (contrast invariance); scale jitter would add magnification invariance that a single-magnification validation set probably does not need. Preferred it over lr 0.001 because nothing in the packet shows under-training of the plain U-Net (no epoch count or loss curve), whereas the per-field pattern points at variation between fields."
}
```

## Why this card

The U-Net++ result argues against capacity as the bottleneck, and the per-field evidence (a spatially wrong field with its fraction right, and a fraction bias that changes sign with martensite content) fits poor generalisation across fields better. With 143 fields, intensity jitter is the cheapest way to address SEM contrast differences, and it changes one setting, so the result can be attributed. lr 0.001 rests on an unmeasured assumption (under-training) and carries a crash or divergence risk that would burn a try. If brightness gives nothing, that is informative too: it points back at the budget or the labels, and the lr test can take try 3.

## What made the decision hard

- No epoch count, loss curve or train-vs-val gap in the packet, so "under-trained" and "over-fitted" cannot be told apart. That is the key fact for choosing between lr and augmentation.
- The menu's brightness option has no documented range (how strong the jitter is), so the size prediction is a guess.
- The analysis's next_question points at lr/resnet18, which anchors towards the default. Departing from it needed a reason the packet only half supplies.
- The literature found only weak, confounded support from a different steel type, so the size prediction rests mainly on own reasoning. The 0.005 prediction sits right at the keep threshold, so even a true effect may be ruled "inconclusive" on one seed.
