# Blind replay: hub-B3 try 1

## Default pick
Raise `martensite_weight` to 2, or switch the loss to `focal+dice`. Most ML agents' first idea for a minority class (28% martensite) with "missed small regions" is class reweighting.

## Candidates considered
1. `augment` flips -> flips+brightness: there are only 143 train fields, and SEM brightness and contrast vary from field to field. Photometric augmentation targets the interior/contrast confusion without changing the physical scale.
2. `augment` -> flips+brightness+scale: the same, plus scale jitter that could help with the ~86 missed small regions. Rejected for try 1: scaling changes the apparent grain size at a fixed magnification and adds a second effect, so the result would be harder to attribute.
3. `martensite_weight` 2: aimed at the missed small regions. Rejected: B0 precision and recall are already balanced (0.892 / 0.890) and the signed fraction error is about 0 (-0.05 pp), so a weight would mainly push the fraction toward too much martensite and risk the frac_mae rule.
4. `arch` unetplusplus: aimed at boundary_err_rate 0.288 through denser skip connections. Kept as a later candidate. There is no error map yet to tell whether the errors come from edges or from contrast.

## Literature calls
1. search "data augmentation SEM steel microstructure segmentation martensite" -> 5 hits. Most relevant: W4389057038 "Training Tricks for Steel Microstructure Segmentation with Deep Learning" (2023).
2. read W4389057038 Results -> P31: transfer learning, strong augmentation and a larger receptive field improved accuracy "in most cases". P28: the effect depends on model and dataset.
3. read W4389057038 Table 1 -> strong-augmentation mIoU gain of +1.35 / +1.19 (carbide) and -0.79 / +0.25 (ferrite), average +0.5. The evidence is mixed.
4. read W4389057038 §2.3.2 -> strong augmentation = flips, 90° rotation, cutout and photometric distortion (random brightness and contrast), added on top of random cropping only.

## Card
```json
{
  "changes": [{"setting": "augment", "value": "flips+brightness"}],
  "hypothesis": "If augment changes from flips to flips+brightness, then martensite IoU rises by about 0.006, because SEM fields differ in brightness and contrast, and with only 143 training fields a model trained only on flips can tie the phase decision to absolute gray level instead of to the relative contrast and texture of martensite islands. Photometric jitter forces it to use the relative cues, which should reduce interior confusion on validation fields with a different exposure.",
  "metric": "iou_martensite",
  "direction": "up",
  "expected_size": 0.006,
  "falsified_if": "iou_martensite rises by less than 0.002 (inside the seed noise band) or falls, or frac_mae_pp gets more than 0.5 pp worse than 1.412",
  "evidence": [
    {
      "passage": "W4389057038/P31",
      "quote": "transfer learning, strong data augmentation, and enlarging the receptive field have improved model prediction accuracy in most cases",
      "supports": "augment",
      "expect": "for: stronger augmentation tends to raise IoU in steel SEM segmentation, so a gain is plausible here"
    },
    {
      "passage": "W4389057038/P19",
      "quote": "applying photometric distortion (random brightness and random contrast)",
      "supports": "augment",
      "expect": "for: photometric distortion was part of the augmentation that helped; we already have flips, so brightness is the closest remaining part on our menu"
    },
    {
      "passage": "W4389057038/P55",
      "quote": "Ferrite | DeepLabV3Plus PSPNet | 80.35 80.32 | +0.75 +0.68 | -0.79 +0.25",
      "supports": "augment",
      "expect": "against: on a ferrite dataset strong augmentation gave -0.79 / +0.25 mIoU, so the gain is model- and data-dependent and may land within the noise band"
    }
  ],
  "own_reasoning": "Class reweighting was rejected because B0 precision and recall are balanced and the signed fraction error is about 0. Scale augmentation was postponed to keep a single attributable change."
}
```

## Why this card
B0 shows no class-bias problem (P ≈ R, signed fraction error ≈ 0), so the usual reweighting default would mostly trade fraction accuracy for recall. With 143 fields, the cheapest generalisation lever left on the menu is augmentation. The literature on steel SEM gives a small positive average gain for strong augmentation that includes brightness and contrast, but it is mixed across datasets. Brightness alone keeps the physical scale fixed and is one setting, so the result can be attributed. Either outcome teaches something: if it fails, contrast variation is not what limits us and the next try should target boundaries (arch or scale).

## What made the decision hard
- There is no error map or per-field analysis before try 1, so I could not tell whether the errors come from boundaries (boundary_err_rate 0.288) or from interior contrast. The choice rests on priors.
- The packet does not say what "brightness" does exactly (does it include contrast? how strong?), or how much "scale" jitters.
- The only applicable paper uses different steels and models, and its augmentation bundles several transforms, so the brightness effect alone is not isolated.
- 4 literature calls allowed one search plus three reads of a single paper. There was none left to check boundary-focused options.
- The expected size (0.006) sits just above the keep threshold (0.005). The literature average (+0.5 mIoU points ≈ 0.005) makes even a correct hypothesis close to the line.
