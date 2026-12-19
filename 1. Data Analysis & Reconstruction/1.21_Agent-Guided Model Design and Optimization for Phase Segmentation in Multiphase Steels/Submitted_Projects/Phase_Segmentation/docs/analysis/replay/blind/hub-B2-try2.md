# Blind replay: hub-B2 try 2

Written by a fresh subagent that saw only `docs/analysis/replay/packets/hub-B2-try2.md` and the literature tool (4 calls).

## Default pick

`loss: ce+dice -> focal+dice`. The analysis's `next_question` names it first, and it is the usual first answer to "errors are concentrated on hard pixels".

## Candidates considered

1. **loss = focal+dice.** Errors are a boundary band with about 29% error rate (boundary_share_of_errors went up under U-Net++). Focal loss weights hard, uncertain pixels, and those are mostly boundary pixels. It is also a direct test of candidate cause 1 ("the boundary is a floor set by the labels").
2. **crop = 256 + augment = flips+brightness+scale.** More optimizer steps in 8 min, and scale variation might reduce the pull towards the mean fraction (+0.70 pp low fields, −1.53 pp high fields). Risk: less context per crop, and it changes two settings at once.
3. **martensite_weight = 2.** Targets the −1.53 pp in high-martensite fields. Rejected before searching: low fields are already +0.70 pp and the overall signed error is about 0, so a global weight would only move the bias rather than remove the pull towards the mean. It would most likely make low fields worse.
4. **augment = flips+brightness.** SEM contrast varies from field to field, which could explain the fields that are wrong in a field-specific way. Weak tie to the evidence, though, because the worst fields have correct fractions, which points to boundary shape rather than a phase bias.

## Literature calls

1. search "focal loss boundary pixels steel microstructure SEM segmentation martensite": 5 hits. The relevant one is W4389057038 "Training Tricks for Steel Microstructure Segmentation" (2023), which has a ferrite/martensite SEM dataset.
2. read W4389057038 (training tricks: loss, augmentation, crop): they use focal loss as the *baseline* (P13) and give a rationale but no ablation. "Smaller input images" lowered mIoU on carbides (P28). Strong augmentation includes photometric distortion (P19).
3. read W4389057038 Table 1: on the ferrite dataset, strong augmentation gave −0.79 / +0.25 mIoU (mixed) and a larger receptive field gave +0.87 / +0.24 (P55).
4. search "focal loss versus cross-entropy dice comparison microstructure segmentation dual-phase steel": only medical-imaging loss papers (Unified Focal loss, Dice/Jaccard optimisation). No steel comparison. Budget used up, nothing read.

## Card

```json
{
  "changes": [{"setting": "loss", "value": "focal+dice"}],
  "hypothesis": "If the loss is changed from ce+dice to focal+dice (everything else as B0), then the martensite boundary error rate falls by about 0.008 (from 0.288), because focal loss down-weights the many easy interior pixels and concentrates the gradient on low-confidence pixels. After try 1, those are mostly the 2 px ferrite-martensite boundary band, which already holds a growing share of the errors. If the boundary band is instead a floor set by ambiguous labels, focal loss will not move it, and that answers the analysis's open question.",
  "metric": "boundary_err_rate",
  "direction": "down",
  "expected_size": 0.008,
  "falsified_if": "boundary_err_rate drops by less than the noise band (0.0041), or martensite IoU falls by more than 0.002 or frac_mae_pp rises by more than 0.4 pp. In that case focal reweighting does not reach the boundary error, and the boundary is likely limited by labels or the image.",
  "evidence": [
    {
      "passage": "W4389057038/P13",
      "quote": "it has a stable gradient, is more robust for unbalanced categories, and resembles the true goal of maximizing intersection over union (IoU)",
      "supports": "loss",
      "expect": "For focal loss, but only as a stated rationale in a steel SEM study (ferrite/martensite and carbide datasets), not a measured comparison with CE. It is a reason to test it, not a size estimate."
    },
    {
      "passage": "W4389057038/P28",
      "quote": "but a lower mIoU with smaller input images",
      "supports": "crop",
      "expect": "Against crop 256 (carbide dataset). Keep 512 for this try."
    },
    {
      "passage": "W4389057038/P55",
      "quote": "Ferrite | DeepLabV3Plus PSPNet | 80.35 80.32 | +0.75 +0.68 | -0.79 +0.25 | +0.87 +0.24",
      "supports": "augment",
      "expect": "On a ferrite/martensite SEM set, strong augmentation was mixed (-0.79 / +0.25 mIoU) while a larger receptive field helped. So stronger augmentation or smaller crops are not the better-supported next step. Keep augment = flips and crop = 512."
    }
  ],
  "own_reasoning": "The analysis shows that pixel errors are a boundary band and that a decoder change did not move it. The loss is the remaining part of training that directly reweights boundary pixels. Class weight was rejected because the fraction error is a pull towards the mean, not a global bias."
}
```

## Why this card

Try 1 showed that the architecture leaves the boundary band unchanged. So the most informative next step is a change that acts directly on which pixels the gradient emphasises, and focal+dice does that with one setting, so the result can be attributed. The literature argued against the two alternatives (smaller crops lowered mIoU; strong augmentation was mixed on a ferrite/martensite SEM set). It gave only a rationale, no measurement, in favour of focal loss. The metric is boundary_err_rate rather than IoU, because that is where the mechanism acts and where a null result is informative (it supports "label floor"). The falsification still guards IoU and fraction error, so the keep rule stays honest. I expect any IoU gain to be small, at most around the 0.005 threshold.

## What made the decision hard

- No source compares focal+dice with ce+dice on steel. The one steel paper used focal loss as its baseline without an ablation, so expected_size is own reasoning.
- The card asks for one `metric`, but the keep rule is defined on martensite IoU. A card targeting boundary_err_rate can be "confirmed" and still be reverted. The prompt does not say which should drive the choice.
- The focal alpha and gamma used by the menu's `focal+dice` are not stated, so its strength (and whether alpha down-weights martensite) is unknown.
- The analysis's two candidate cures (focal+dice, crop 256 + scale) target two different symptoms (boundary band vs pull towards the mean). One try can test only one of them.
- The packet does not say how many epochs fit in 8 minutes, so I could not judge lr or crop on undertraining grounds.
- The 4-call budget allowed one useful paper. The last search returned only medical-imaging loss papers, with no calls left to read them.
