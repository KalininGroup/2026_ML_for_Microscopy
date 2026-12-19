# Blind replay: hub-B3 try 3

## Default pick
`martensite_weight: 2` (lr back at 3e-4). The last analysis's next_question suggests it outright, and class weighting is the reflex answer to "martensite under-predicted in high-fraction fields".

## Candidates considered
- **martensite_weight 2**: aims at the high-tercile under-prediction (-1.34 pp). But the low and mid terciles already over-predict (+0.71/+1.04 pp) and B0's signed error is about 0 (-0.05 pp), so a global weight most likely buys recall with precision (the lr try already showed that shift) and leaves IoU flat.
- **augment flips+brightness**: arch (try 1) and optimisation (try 2) both left IoU at about +0.002 and boundary_err_rate at about 0.288. The untested axis is data and generalisation: 143 fields, and the worst val field (85) is at IoU 0.643. Brightness and contrast vary between SEM fields (etch, detector, session).
- **loss focal+dice**: shifts the loss weight onto hard pixels, which are mostly in the boundary band. Plausible, but it also changes calibration and fraction bias, so the result is harder to read.
- **postprocess closing**: free in compute, but it fills gaps and merges blobs. The analysis shows small_regions_missed is already worse, so it risks frac_mae and small regions.

## Literature calls
1. search "data augmentation SEM steel microstructure segmentation martensite ferrite": 5 hits. The relevant one is W4389057038 (Training Tricks for Steel Microstructure Segmentation, SEM, ferrite/martensite, 26 + 64 images). Semantic search hit HTTP 429.
2. read W4389057038 (augmentation, loss): P19 defines strong augmentation as flips, rotation, cutout and photometric brightness/contrast. The table check marks were lost in extraction, so I could not attribute the per-step IoU gains (ferrite dataset IoU 71.19 -> 72.32 -> 73.75 for DeepLabV3Plus, stacked).
3. read W4389057038 section 3.2: P28 says strong augmentation helped PSPNet but not DeepLabV3Plus on the ferrite/martensite dataset. P30 says on that dataset "the transformation is not obvious". This is mixed evidence.
(1 call left unused.)

## Card
```json
{
  "changes": [{"setting": "augment", "value": "flips+brightness"}],
  "hypothesis": "If augmentation is extended from flips to flips+brightness (U-Net/ResNet-34, lr 3e-4, all else as the current best), then martensite IoU rises by about 0.005, because the model will rely less on absolute gray level, which varies between SEM fields with etch depth and detector settings, and more on the morphology and texture that separate martensite from ferrite. Neither decoder capacity (try 1) nor optimisation speed (try 2) moved IoU beyond about +0.002, which points to generalisation from 143 fields rather than fitting as the limit.",
  "metric": "iou_martensite",
  "direction": "up",
  "expected_size": 0.005,
  "falsified_if": "iou_martensite below 0.8063 (less than +0.003 over 0.8033, i.e. not clearly outside the 0.002 noise band), or frac_mae_pp rising above 1.91 pp; additionally, if the worst field (85) does not improve, the gray-level-variation mechanism is not supported even if the mean moves.",
  "evidence": [
    {
      "passage": "W4389057038/P31",
      "quote": "transfer learning, strong data augmentation, and enlarging the receptive field have improved model prediction accuracy in most cases",
      "supports": "augment",
      "expect": "for: photometric plus flip augmentation tends to raise IoU on SEM steel segmentation, so a gain on the same kind of images is plausible"
    },
    {
      "passage": "W4389057038/P28",
      "quote": "For the ferrite dataset, the DeepLabV3Plus model benefits from transfer learning and enlarging the receptive field, while the PSPNet model benefits from transfer learning, strong data augmentation, and enlarging the receptive field.",
      "supports": "augment",
      "expect": "mixed: on the ferrite/martensite SEM set, augmentation helped one architecture and not the other, so the gain is uncertain and may be small; that is why the prediction is only +0.005"
    },
    {
      "passage": "W4389057038/P19",
      "quote": "applying photometric distortion (random brightness and random contrast)",
      "supports": "augment",
      "expect": "the paper's strong augmentation includes the brightness component this try adds, so the try tests the photometric part on our data"
    }
  ],
  "own_reasoning": "Not chosen: martensite_weight 2. The fraction bias is tercile-dependent (+0.71/+1.04/-1.34 pp) with a near-zero overall signed error, so a global class weight would worsen low and mid fields while fixing high ones, and the lr try already showed that more liberal martensite prediction trades precision for recall without IoU. Scale augmentation is left out to keep one idea per try, and because all fields share one magnification."
}
```

## Why this card
Two structurally different changes (decoder, lr) both gave about +0.002 IoU and no boundary change, so further fitting capacity or speed looks exhausted. The remaining menu axes are loss/weighting, which mostly move the precision/recall balance and fraction bias and not IoU, and augmentation, which targets generalisation from 143 fields. martensite_weight 2 fits the per-tercile bias badly: it would push the already over-predicting low and mid fields further. Brightness augmentation is a single, physically motivated change (SEM gray-level variation between fields) with low risk to frac_mae. The literature is mixed, so I predict a modest +0.005 and a clear falsification threshold. Either outcome is informative: a null result after three different axes would support the label-noise floor the analysis raises.

## What made the decision hard
- I can't see the error maps or the per-field gray-level statistics, so I don't know whether field 85 is a contrast outlier. The mechanism rests on a general SEM property, not on an observation in this data.
- The literature tables lost their check marks, so the per-trick IoU deltas could not be attributed, and the best source is a different steel with 26 images. Semantic search was rate-limited (429).
- The analysis's next_question nudges towards martensite_weight 2 while its own tercile data argues against a global weight. It also frames the goal as boundary error, but the keep rule is IoU.
- With 2 tries left, the keep threshold (+0.005) is above anything seen so far, so any single-setting try has a low chance of being kept. I optimised for what the try teaches, not for the chance of keeping it.
- I don't know whether brightness augmentation in the harness includes contrast, or its range.
