# Blind replay: hub-B2 try 3

Blind arm: a fresh subagent with no context. It saw only the packet `docs/analysis/replay/packets/hub-B2-try3.md` and the literature tool, and made 3 of its 4 allowed calls.

## Default pick

`crop: 256` + `augment: flips+brightness+scale`. This is the analysis's own `next_question`, and it is what almost any agent would copy from the prompt.

## Candidates considered

1. **crop 256 + flips+brightness+scale (default).** It probes whether the boundary error of about 0.29 is a floor. But it changes two settings at once, and it removes the 512 px context that may be helping the interior gains.
2. **augment flips+brightness+scale at crop 512.** It tests scale on its own. But the validation fields come from the same micrographs and magnification, so a scale shift may not be the problem.
3. **augment flips+brightness at crop 512.** The gain from try 2 was in the interior: interior_err_rate fell by 0.0031, recall rose by 0.0126, and small_regions_missed fell by 5.7. The per-field fraction bias also differs by group: +0.58 pp low, +1.22 pp mid, −0.92 pp high. Contrast and brightness that vary from field to field are a plausible cause of the remaining interior and bias errors, and this change acts on exactly that.
4. **postprocess closing.** It costs no training. But it would grow martensite blobs, and the model already over-predicts by +0.38 pp signed, so it would likely worsen frac_err and boundary placement.

## Literature calls

1. search "data augmentation SEM microstructure segmentation dual-phase steel": returned 5 hits. Most relevant: W4388858758, UNet for complex-phase steel across magnifications. Semantic search hit an OpenAlex 429.
2. read W4388858758, augmentation question: P31 lists flip, rotation, zoom 1–2.5x, intensity, gamma and histogram-equalization augmentations with their rationale. P25: training used one magnification only, and other magnifications were used for transfer tests.
3. read W4388858758, Table 1 (P119): stock UNet with random augmentation vs with custom augmentation, for example 58.85 vs 70.01 MPA at x3000 and 28.82 vs 78.75 at x5000. The gains are shown mostly on transfer to other magnifications and steel types, not on a split at the same magnification.
(The 4th call was not used.)

## Card

```json
{
  "changes": [{"setting": "augment", "value": "flips+brightness"}],
  "hypothesis": "If augmentation is changed from flips to flips+brightness (U-Net, ResNet-34, focal+dice, crop 512, everything else unchanged), then martensite IoU rises by about 0.005 over 0.8128, because the remaining errors after try 2 sit in the interior and differ by field group (signed fraction error +0.58 / +1.22 / -0.92 pp for low / mid / high fields). Fields that differ in SEM brightness and contrast make the gray-level threshold between ferrite and martensite shift from field to field. Random brightness changes during training force the model to rely on morphology and local contrast rather than absolute gray level. Scale augmentation and cropping are left out on purpose: validation fields share the training magnification, and crop 256 would remove the context that try 2's interior gain may depend on.",
  "metric": "iou_martensite",
  "direction": "up",
  "expected_size": 0.005,
  "falsified_if": "Martensite IoU changes by less than +0.002 (inside the seed band) or falls, or frac_mae_pp rises by more than 0.5 pp over 1.4965. If interior_err_rate does not fall outside its 0.0003 band, the brightness mechanism is not supported even if IoU moves.",
  "evidence": [
    {
      "passage": "W4388858758/P31",
      "quote": "We incorporated random intensity fluctuations into our images, introducing variations in brightness and darkness to diverse lighting conditions or material properties.",
      "supports": "augment",
      "expect": "For brightness augmentation: it targets intensity variation between SEM images. Weak transfer: complex-phase steel with EBSD labels, Dice metric, not DP800."
    },
    {
      "passage": "W4388858758/P25",
      "quote": "In the training phase of our study, we used only ×2700 magnified E-type steel images to augment, train, and validate the model's learning.",
      "supports": "augment",
      "expect": "Against counting on scale augmentation here: the paper's large augmentation gains (Table 1) are measured on transfer to other magnifications, a shift our same-magnification validation split does not have. So I keep scale out and test brightness alone."
    }
  ],
  "own_reasoning": "One setting, so the effect can be attributed. With 2 tries left, a clean test of field-level intensity robustness is easier to read than the crop+scale combination, which changes two things and removes context. If brightness fails, try 4 can still go to the fraction bias or treat the boundary as a floor."
}
```

## Why this card

The analysis shows that the kept gain came from interior pixels and recall, not from the boundary. Two tries, a decoder change and a loss change, both left boundary_err_rate inside noise, so spending another try on the boundary has low expected value. The remaining per-field fraction bias changes sign between field groups. That points to something that differs per field, such as SEM brightness and contrast, rather than to a global threshold shift. Brightness augmentation is the one menu option that acts on intensity variation between fields, and it keeps the 512 px context. The only paper found shows large augmentation gains, but mostly for transfer to other magnifications. So I used it as weak support for brightness and as a reason to leave scale out.

## What made the decision hard

- The packet has no information on how brightness and contrast vary between fields. A per-field mean-intensity vs error plot would have confirmed or killed the mechanism before spending a GPU run.
- The analysis's `next_question` suggests crop 256 + scale. Going against the prompt's own suggestion needs a reason the packet supports only indirectly.
- The menu option `flips+brightness+scale` bundles scale with brightness. To isolate brightness you have to pick the middle option, so a clean scale-only test is not possible.
- The literature tool found no DP800 or same-magnification augmentation ablation. The only applicable paper is about complex-phase steel and transfer between magnifications. One semantic search failed with HTTP 429.
- The reference is a single seed (0.8128), so a keep threshold of +0.005 on top of it carries seed noise of its own.
