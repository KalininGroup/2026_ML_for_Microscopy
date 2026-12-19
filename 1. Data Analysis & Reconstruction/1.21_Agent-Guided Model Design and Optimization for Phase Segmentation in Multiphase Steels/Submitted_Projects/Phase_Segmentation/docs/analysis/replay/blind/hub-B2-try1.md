# Blind replay: hub-B2 try 1

## Default pick
Raise `martensite_weight` to 2 (or switch the loss to `focal+dice`), the usual first move for a minority class at 28% of the pixels.

## Candidates considered
- `arch=unetplusplus`: boundary_err_rate 0.288 is the standout weakness, while martensite precision and recall are balanced (0.892/0.890). Nested dense skips aim to recover fine boundary detail.
- `augment=flips+brightness+scale`: 143 training fields is small, and SEM contrast and magnification vary. This attacks generalisation rather than the boundary band specifically.
- `martensite_weight=2`: rejected as the first try. Precision and recall are already balanced, so a weight mostly trades precision for recall and pushes frac_err positive (it is now -0.05 pp, about perfect).
- `lr=0.001`: the 8-minute budget may leave the model undertrained, but nothing in the packet shows undertraining, so this would be a blind guess.

## Literature calls
1. search "UNet++ dual-phase steel martensite segmentation SEM boundary": 5 hits, mostly EBSD-based. W4388858758 (complex-phase steel SEM, UNet) was the only SEM one (OpenAlex search by meaning returned 429).
2. read W4388858758 (augmentation, architecture, loss): custom augmentation plus a modified UNet beat stock UNet with random augmentation (P59). The loss there was focal+Jaccard+MS-SSIM, which is not on our menu. No effect sizes for a single augmentation.
3. read W4388858758 Table 5: UNet vs UNet++ MPA is 91.15 vs 91.15 (UHCS) and 86.33 vs 87.04 (MetalDAM). Weak support: at best a small gain, on other steel datasets.
(1 call left unused: the remaining question, the per-epoch cost of UNet++ in a fixed time budget, is not one the literature answers.)

## Card
```json
{
  "changes": [{"setting": "arch", "value": "unetplusplus"}],
  "hypothesis": "If the decoder is changed from U-Net to UNet++ (same ResNet-34 encoder), then martensite IoU rises by about 0.006, because the nested dense skip connections fuse encoder features at several scales before upsampling, which should sharpen the ferrite-martensite boundaries, and the boundary band is where B0 errs most (boundary_err_rate 0.288 vs balanced precision/recall of 0.892/0.890).",
  "metric": "iou_martensite",
  "direction": "up",
  "expected_size": 0.006,
  "falsified_if": "Martensite IoU changes by less than +0.002 (inside seed noise) or falls, or boundary_err_rate does not fall by more than its noise band of 0.0041. Also falsified if frac_mae_pp worsens by more than 0.5 pp.",
  "evidence": [
    {
      "passage": "W4388858758/P124",
      "quote": "Dataset | PixelNet | UNet | UNet++ | Our Proposal ; UHCS | 90.77 | 91.15 | 91.15 | 95.79 ; MetalDAM | 84.07 | 86.33 | 87.04 | 94.21",
      "supports": "arch",
      "expect": "For: UNet++ matches or slightly beats UNet (+0 to +0.7 MPA) on two steel micrograph datasets. The gain is small and comes from other images, so I expect a modest gain at best."
    }
  ],
  "own_reasoning": "Errors concentrate in the boundary band, and precision and recall are balanced, so class reweighting would mostly shift the trade-off rather than raise IoU. A decoder change targets the boundary band directly. Risk: UNet++ is slower per step, so it gets fewer epochs in the fixed 8 minutes. This is tested here too, and a drop in IoU would point to that."
}
```

## Why this card
The packet's clearest signal is boundary_err_rate 0.288 together with nearly equal martensite precision and recall, and a signed fraction error of about zero. That rules out a class-balance problem and points at localisation at phase boundaries. The default (martensite_weight 2) would likely shift precision against recall and push frac_err positive without raising IoU. UNet++ is the menu option aimed most directly at boundary detail, and it keeps the encoder fixed, so the effect can be attributed. The literature support is weak (equal or +0.7 MPA on other steel datasets), so I predict a gain just above the keep threshold. The result is informative either way: a drop would show that the time budget penalises heavier decoders.

## What made the decision hard
- No per-epoch speed figures for the architectures in the 8-minute budget. UNet++ costs more compute, and I cannot tell how many epochs it loses.
- No error maps or per-field analysis on try 1, only aggregate numbers. Whether boundary errors are thin edge misalignment or whole missed small islands (small_regions_missed 85.7) is unknown.
- boundary_err_rate is defined as a share of pixels in the 2 px band. 0.288 sounds large, but there is no comparison point for what is achievable.
- Literature: semantic search hit rate limits (429). The only SEM steel paper compared architectures with figures quoted from other datasets, and its main gains came from losses that are not on the menu.
