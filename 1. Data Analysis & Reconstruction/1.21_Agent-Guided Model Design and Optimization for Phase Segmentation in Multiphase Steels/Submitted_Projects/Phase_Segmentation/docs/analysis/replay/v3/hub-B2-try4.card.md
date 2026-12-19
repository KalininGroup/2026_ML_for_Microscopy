```json
{
  "card_set": {
    "cards": [
      {
        "changes": [{"key": "lr", "value": 0.0001}],
        "hypothesis": "If the start learning rate is lowered from 0.0003 to 0.0001 (kept focal+dice U-Net/ResNet-34, everything else unchanged), then martensite IoU rises by about 0.004 over 0.8128, because run 3 showed that a larger step size hurts this fine-tuning setup strongly (lr 0.001: -0.022 IoU, interior_err_rate +0.0072, below B0), which points at the pretrained ImageNet encoder features being disturbed by large early AdamW steps with no warm-up; at 0.0001 the encoder is disturbed less, and the budget (about 260 epochs at full 512 fields, end training loss 0.031 in run 2) is long enough that a smaller rate does not leave the model under-trained. Each step costs the same, so the epoch count stays about 260. My honest gain is just below the 0.005 keep threshold; this card is chosen because it rests on the one logged result that moved far beyond noise (run 3) and keeps every other setting of the kept configuration.",
        "metric": "iou_martensite",
        "direction": "up",
        "expected_size": 0.004,
        "expected_iou_gain": 0.004,
        "falsified_if": "Martensite IoU at or below 0.8128 (no gain beyond the 0.002 noise band) with the training loss at the end clearly above run 2's 0.031 would favour the rival: lr 0.0003 is already at or below the optimum and 0.0001 under-trains in 8 minutes, so run 3 only showed that the upper side is bad. A drop beyond 0.002 together with higher interior_err_rate would refute the hypothesis outright.",
        "evidence": [],
        "own_reasoning": "Rests on the record, not on a passage. Run 3 (lr 0.001) lost 0.022 martensite IoU, about 11x the noise band, on every pixel score and both error locations, with end training loss 0.049 vs 0.031 in run 2: the higher rate fit the training data worse, not only the validation data. That is the signature of too-large steps for a pretrained encoder, and the common practice of fine-tuning ImageNet encoders with AdamW around 1e-4 (e.g. Loshchilov and Hutter 2019, 'Decoupled Weight Decay Regularization', which shows the good lr range shrinks with weight decay coupling) suggests the optimum may sit below 0.0003. Rival: the response is flat between 0.0001 and 0.0003 and run 3 only shows the cliff above. The run cannot be kept unless the gain reaches 0.005; risk to frac_mae_pp is low because the threshold behaviour of the model should change little. Risk of a failed run is minimal: the configuration is the kept one with one number changed.",
        "interactions": null,
        "outside_menu": ["a short lr warm-up before the cosine decay", "a lower lr for the encoder than for the decoder (discriminative learning rates)", "averaging the last checkpoints (SWA) to reduce seed and late-training noise"]
      },
      {
        "changes": [{"key": "augment", "value": "flips+brightness+scale"}],
        "hypothesis": "If augmentation is extended from flips to flips+brightness+scale (kept focal+dice config), then martensite IoU rises by about 0.003 over 0.8128, because the model trains about 260 epochs over only 143 fields and reaches a training loss of 0.031, so it likely fits the training fields closely; random zoom of 0.8-1.2 shows martensite islands and boundaries at more sizes and may lower small_regions_missed (80) and the interior error. The gain is expected below the 0.005 keep threshold, and the literature notes predict a gain below seed noise for consistently imaged SEM data, so this card mainly opens the untouched augmentation part of the menu.",
        "metric": "iou_martensite",
        "direction": "up",
        "expected_size": 0.003,
        "expected_iou_gain": 0.003,
        "falsified_if": "Martensite IoU within 0.002 of 0.8128 would favour the rival from W3156693589/P48: with low intra-domain variance the augmentation changes nothing measurable. A fall of IoU beyond 0.002 with a shifted signed fraction error would point at the zoom or brightness changes making training fields less like validation fields.",
        "evidence": [
          {
            "passage": "W3156693589/P48",
            "quote": "This implies that data augmentation is not generally essential for small-scale data sets, but only when the applied transformations render the training set more representative of the test set.",
            "supports": "augment",
            "expect": "Against a large gain: a change of martensite IoU near or below the 0.002 noise band, unless zoom makes the training fields more representative of validation fields."
          }
        ],
        "own_reasoning": "The passage W3156693589/P48 argues against a gain; I still list the card because no run has touched augment, the training loss shows a close fit, and zoom is the only menu option that adds scale variation. Expectation rests on reasoning, not on the record.",
        "interactions": null,
        "outside_menu": ["elastic deformation or small rotations", "test-time augmentation with flips at prediction"]
      },
      {
        "changes": [{"key": "crop", "value": 256}],
        "hypothesis": "If training uses random 256 x 256 windows instead of full 512 fields (kept focal+dice config), then martensite IoU changes by about +0.002 over 0.8128, because each step processes a quarter of the pixels, so the model trains several times more epochs in the 8 minutes, and each epoch draws new windows, which acts as a regularizer against the close fit seen in the 0.031 training loss. The rival is that 256 windows lose context that large martensite regions and high-fraction fields need (run 3 already showed high-fraction fields under-predicted at -2.09 pp). The gain is not expected to reach the keep threshold.",
        "metric": "iou_martensite",
        "direction": "up",
        "expected_size": 0.003,
        "expected_iou_gain": 0.002,
        "falsified_if": "Martensite IoU below 0.8128 by more than 0.002 together with a more negative signed fraction error on high-martensite fields would favour the rival (lost context) over more epochs and window diversity.",
        "evidence": [],
        "own_reasoning": "Own reasoning on the step cost: the epoch count is fixed by time, and smaller windows make each step cheaper, so more epochs fit (not measured on this platform; it could be limited by data loading). The notes hold an argument-only passage against crop 256 from EBSD data, which I do not rely on here. Higher risk than card 0 because it changes what the model sees at train time versus full-field prediction.",
        "interactions": null,
        "outside_menu": ["sliding-window prediction with overlap", "larger batch with 256 crops"]
      }
    ],
    "strategy_notes": "Card 0 is the best chance of a keep on the last run: it rests on the only logged result far beyond noise (run 3, lr up gave -0.022), stays one number away from the kept configuration and carries the lowest risk of a failed run or a worse frac_mae_pp. Card 1 opens the untouched augmentation part of the menu against an overfitting signal, with literature notes that predict a small effect. Card 2 changes the training window, trading context for more epochs and window diversity. None of the cards is expected with confidence above the 0.005 threshold; the honest values are given."
  },
  "run_first": 0,
  "why": "On the last run lr 0.0001 has the best chance of a keep: it follows the direction run 3 measured at 11x the noise band and changes nothing else in the kept configuration.",
  "literature_wanted": [
    "Method: how does the start learning rate (1e-4 vs 3e-4 vs 1e-3) with AdamW affect fine-tuning of ImageNet-pretrained encoders for semantic segmentation of small grayscale image sets? Wanted: papers with a learning-rate ablation table, e.g. 'transfer learning learning rate ablation segmentation pretrained encoder'.",
    "Error: why are high-martensite-fraction DP steel SEM fields under-predicted (signed fraction error about -1 to -2 pp) while low-fraction fields are over-predicted? Wanted: papers on per-image phase-fraction bias in dual-phase steel segmentation.",
    "Method: does random scale (zoom) augmentation reduce missed small regions in binary segmentation of microscopy images with consistent imaging? Wanted: augmentation ablation papers on SEM or optical micrographs with per-object metrics."
  ]
}
```
