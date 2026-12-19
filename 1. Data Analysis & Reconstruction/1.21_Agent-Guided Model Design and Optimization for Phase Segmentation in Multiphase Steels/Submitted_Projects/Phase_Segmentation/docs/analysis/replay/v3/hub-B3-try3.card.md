```json
{
  "card_set": {
    "cards": [
      {
        "changes": [
          {"key": "crop", "value": 256},
          {"key": "augment", "value": "flips+brightness+scale"}
        ],
        "hypothesis": "If training uses random 256 x 256 windows and the flips+brightness+scale augmentation (all else as B0), then martensite IoU rises by about 0.005-0.006 (to about 0.809) with frac_mae_pp staying within 1.9 pp, because the limit is generalisation, not optimisation: B0 drives the training loss to about 0.06 over ~265 epochs on only 143 fields, and two optimisation/capacity changes (U-Net++ run 1: +0.0017; lr 1e-3 run 2: +0.0021, loss end 0.0598) both moved IoU only inside or at the noise band. Random windows show the network new field positions every epoch and train more epochs per minute; brightness/contrast covers SEM contrast differences between fields; zoom covers small changes of grain size. Each should reduce overfitting to the 143 fields. Crop should contribute the larger part (more varied views and more steps in the 8 minutes), the augmentation the smaller part. This is the second-last run: if IoU rises above the noise band but below +0.005, it teaches that regularisation is the lever but cannot be kept.",
        "metric": "iou_martensite",
        "direction": "up",
        "expected_size": 0.006,
        "expected_iou_gain": 0.005,
        "falsified_if": "Martensite IoU below 0.8053 (no more than the +0.002 that runs 1 and 2 already gave) while the training loss at the end is clearly higher than B0's (above about 0.09) and boundary_err_rate does not fall below 0.2838. That favours the rival that a label-ambiguity floor at phase boundaries, not overfitting, caps IoU. IoU below 0.8013 instead favours the rival that losing 512 px context or the zoom's grain-size shift hurts.",
        "evidence": [],
        "own_reasoning": "Two reverted runs both rested on the assumption that the model is short of capacity or of optimisation; both gave about +0.002 and no boundary change, and run 2 reached a lower end loss (0.0598) without a matching validation gain, which is the pattern of a train/validation gap. So this run tests the other assumption: regularisation and data variety. Random patch training with heavy spatial and intensity augmentation is the default that nnU-Net (Isensee et al., 2021, Nature Methods) found robust across many segmentation datasets; Albumentations (Buslaev et al., 2020) and the survey by Shorten and Khoshgoftaar (2019) report augmentation gains mostly on small training sets like this one. Crop 256 keeps 17 steps per epoch but each step is about 4x cheaper, so more epochs fit in 8 minutes (not measured yet: check the run's epoch count). Prediction stays on full fields; a fully convolutional U-Net handles that, and martensite islands are far smaller than 256 px, so context loss should be small. Zoom pads with label 255, which is ignored and costs only a small share of pixels.",
        "interactions": "Crop comes before the augment steps, so zoom acts on a 256 window and pads its edges with ignored pixels; at 0.8 zoom up to about a third of a window can be ignored, which reduces the useful pixels per step but is offset by the cheaper steps. Both changes regularise, so together they could under-fit in 8 minutes: the loss_at curve will show this (end loss much higher than 0.06 with no IoU gain). Brightness shifts and zoom do not change labels, so they should not bias the martensite fraction; the combination should leave frac_err_pp near zero.",
        "outside_menu": [
          "Train longer (e.g. 16 minutes) with the same augmentation to separate under-fitting from regularisation",
          "Boundary-aware loss (boundary loss or distance-weighted CE) to test the boundary band directly",
          "Test-time augmentation with flips at prediction",
          "Several seeds per try to shrink the noise band below the effects being tested"
        ]
      },
      {
        "changes": [
          {"key": "loss", "value": "focal+dice"}
        ],
        "hypothesis": "If the loss is switched from ce+dice to focal+dice (all else as B0), then boundary_err_rate falls by more than 0.004 (below 0.2838) and martensite IoU rises by about 0.002-0.003, because the focal factor (1 - p)^2 moves the weight of the cross-entropy term from the many easy interior pixels to the hard pixels in the 2 px boundary band, where 0.288 of pixels are wrong and where neither U-Net++ nor lr 1e-3 moved the error. This separates two explanations: boundary error that responds to the loss is learnable; boundary error that does not respond is set by label ambiguity. The expected IoU gain is below the keep threshold, so this run teaches but is unlikely to be kept.",
        "metric": "boundary_err_rate",
        "direction": "down",
        "expected_size": 0.006,
        "expected_iou_gain": 0.002,
        "falsified_if": "boundary_err_rate stays within 0.0041 of 0.2879 (between 0.2838 and 0.2920). That favours the rival that label ambiguity at the phase edge sets a floor on boundary error, since a third, direct change aimed at the boundary pixels would then also fail to move it.",
        "evidence": [],
        "own_reasoning": "Focal loss (Lin et al., 2017, 'Focal Loss for Dense Object Detection') down-weights well-classified examples. Here it has no alpha, and the mean over pixels makes the term smaller than ce, so the Dice term gains relative weight; Dice optimises region overlap and may help IoU slightly. Risk: if boundary labels are ambiguous, focal loss fits label noise and can raise false regions; false_regions is a check.",
        "interactions": null,
        "outside_menu": [
          "Boundary loss (Kervadec et al., 2019) or a distance-weighted cross entropy that weights pixels near the phase edge"
        ]
      },
      {
        "changes": [
          {"key": "encoder", "value": "efficientnet-b0"}
        ],
        "hypothesis": "If the encoder is switched from ResNet-34 to EfficientNet-B0 (U-Net, all else as B0), then martensite IoU changes by less than about 0.002 (expected +0.001), because a 4x smaller model (6.3 M vs 24.4 M parameters) should overfit 143 fields less, but its depthwise convolutions may run fewer epochs per minute on the V100. This opens the encoder setting, which no run has changed, and gives a second test of the overfitting explanation through model size, not data variety.",
        "metric": "iou_martensite",
        "direction": "up",
        "expected_size": 0.003,
        "expected_iou_gain": 0.001,
        "falsified_if": "Martensite IoU below 0.8013 (worse than B0 by more than the noise band) with a training loss at the end near or below B0's. That favours the rival that encoder capacity, not overfitting, limits the fit; an IoU drop with a much higher end loss and few epochs points to the speed penalty instead.",
        "evidence": [],
        "own_reasoning": "EfficientNet (Tan and Le, 2019) reaches ImageNet accuracy with far fewer parameters, but its ImageNet features are for RGB natural images, as are ResNet's. The epoch count is not measured for this encoder, so the time budget is the main uncertainty.",
        "interactions": null,
        "outside_menu": []
      }
    ],
    "strategy_notes": "Card 0 has the best chance of a keep: it tests the assumption both reverted runs rested on (capacity/optimisation) by changing the other side, regularisation and data variety, with two settings that each address overfitting; it also separates overfitting from the label-floor explanation. Card 1 separates explanations at the boundary band directly through the loss, with a small expected IoU gain, so it can teach but probably not be kept. Card 2 opens the untouched encoder setting and tests overfitting through model size; low expected gain."
  },
  "run_first": 0,
  "why": "Two runs left and both earlier changes rested on an optimisation/capacity assumption that gave only +0.002; card 0 tests the opposite assumption (overfitting on 143 fields) with the only plan whose honest expected gain reaches the keep threshold, and its result still tells run 4 which lever to pull.",
  "literature_wanted": [
    "Method question: on small segmentation training sets (about 100-200 images), how does training on random patches compared with full images change validation IoU under a fixed time budget? Wanted: papers with patch-size ablations, e.g. 'patch size ablation semantic segmentation small dataset' or nnU-Net-style ablations.",
    "Method question: which intensity and scale augmentations changed validation IoU on grayscale electron or light microscopy segmentation, with the size of the change and its spread? Wanted: augmentation ablation papers, 'data augmentation ablation microscopy segmentation U-Net'.",
    "Error question: in SEM segmentation of ferrite and martensite, how large is inter-annotator disagreement at phase boundaries? Wanted: papers reporting annotation agreement or label noise on dual-phase steel micrographs."
  ]
}
```
