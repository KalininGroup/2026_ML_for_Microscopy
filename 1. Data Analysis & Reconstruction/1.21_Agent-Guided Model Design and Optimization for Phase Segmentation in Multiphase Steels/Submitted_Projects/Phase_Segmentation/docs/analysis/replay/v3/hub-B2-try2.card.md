```json
{
  "card_set": {
    "cards": [
      {
        "changes": [
          {"key": "augment", "value": "flips+brightness+scale"}
        ],
        "hypothesis": "If augment goes from flips to flips+brightness+scale (U-Net, ResNet-34, everything else as B0), then martensite IoU rises by about 0.005 over 0.8033 and the pull towards the mean fraction shrinks, because the model is limited by generalization, not by capacity or training length: B0 trains 263-266 epochs on only 143 fields, and run 1 (U-Net++) reached the same IoU to 4 decimals with only 148 epochs, so more optimization or a different decoder adds nothing. Random contrast and brightness (SEM fields differ in contrast between micrographs) and random zoom of 0.8-1.2 (martensite islands and grains of different size) widen what the network sees and should make boundary placement less tied to the training fields. The scale step also shows the network fields with large and small martensite shares at new sizes, which may reduce the -1.53 pp under-prediction in high-martensite fields. This is a test of the generalization explanation as well as a keep attempt: a gain above the noise band (0.002) but below the keep threshold (0.005) teaches that augmentation is the right direction but cannot be kept. The steel SEM study in the notes (W3156693589/P29) found little change across training strategies, so a small effect is a real risk.",
        "metric": "iou_martensite",
        "direction": "up",
        "expected_size": 0.005,
        "expected_iou_gain": 0.005,
        "falsified_if": "iou_martensite stays within 0.8033 +/- 0.002 and boundary_err_rate stays within 0.2879 +/- 0.0041: this favours the rival that the boundary error is a floor set by labels or image, not by generalization. If iou_martensite falls by more than 0.002, this favours the rival that the harder augmented task leaves the model undertrained in the fixed 8 minutes (check epochs and end training loss against B0).",
        "evidence": [
          {
            "passage": "W3156693589/P29",
            "quote": "The similar segmentation results of U-Net-based models point towards general performance robustness concerning different architectures and training strategies.",
            "supports": "augment",
            "expect": "Against the idea: in steel SEM data, changes of training strategy moved little, so the gain may be within noise. Run 1 already confirmed this for the architecture; this run checks whether it also holds for augmentation here."
          }
        ],
        "own_reasoning": "Epoch counts: B0 263-266 epochs, U-Net++ 148 epochs, identical IoU, end training loss 0.069 for U-Net++. The model reaches the same validation score with half the epochs, so it is saturated on the training set; the remaining lever is the variety of the training data. Brightness/contrast and zoom are cheap per step (no large drop in epochs expected, unlike U-Net++). From own knowledge (Shorten and Khoshgoftaar 2019, 'A survey on image data augmentation for deep learning'; Buslaev et al. 2020, 'Albumentations'), photometric and scale augmentation tend to help most when the training set is small, as here (143 fields); this is a reason to test, not proof. Zoom pads with label 255, so a few border pixels drop out of the loss; minor.",
        "interactions": null,
        "outside_menu": [
          "elastic deformation or random rotation by 90 degrees",
          "test-time augmentation (average over flips) to steady boundary placement"
        ]
      },
      {
        "changes": [
          {"key": "loss", "value": "focal+dice"}
        ],
        "hypothesis": "If the loss goes from ce+dice to focal+dice, then boundary_err_rate falls by at least 0.006 (from 0.2879) and martensite IoU rises by about 0.002, because the focal term (1-p)^2 down-weights the easy interior pixels (interior error rate is already very low) and concentrates the gradient on the uncertain pixels, which sit mostly in the 2 px boundary band. This card separates two explanations from run 1: (a) the boundary error is model-limited and moves when the loss targets it, against (b) it is a floor set by ambiguous labels or the image. Expected IoU gain is below the keep threshold, so this run is mainly for learning.",
        "metric": "boundary_err_rate",
        "direction": "down",
        "expected_size": 0.006,
        "expected_iou_gain": 0.002,
        "falsified_if": "boundary_err_rate changes by less than 0.0041 (the noise band) in either direction: this favours the rival that the boundary band is a label/image floor, since a loss aimed at hard pixels could not move it. A rise in false_regions or a signed frac_err_pp shift beyond 0.184 pp with no boundary gain would show the focal term only miscalibrates the output.",
        "evidence": [],
        "own_reasoning": "Run 1: boundary_share_of_errors rose and interior error fell, and the worst fields (85: IoU 0.658, fraction 0.308 vs 0.302; 76: IoU 0.723, 0.176 vs 0.175) have exact fractions but poor IoU, so errors are misplaced edges, not phase bias. The focal loss (Lin et al. 2017, 'Focal Loss for Dense Object Detection') was built to shift weight to hard examples; at a boundary band the hard pixels are exactly where B0 errs. Risk: the focal term takes a plain mean and its magnitude is smaller, so the Dice term dominates more; it may also make probabilities less calibrated and shift the area fraction.",
        "interactions": null,
        "outside_menu": [
          "boundary-weighted cross entropy (distance-map weights, as in the original U-Net paper)",
          "label smoothing in the boundary band to model label uncertainty"
        ]
      },
      {
        "changes": [
          {"key": "crop", "value": 256}
        ],
        "hypothesis": "If crop goes from 512 to 256, then martensite IoU rises by about 0.002, because each step is about 4 times cheaper, so the model sees many more random windows in the fixed 8 minutes, and random window positions act as translation augmentation on a small training set. The rival is that less context per window hurts the large martensite regions of high-fraction fields and that BatchNorm statistics from 256 windows differ from whole-field prediction.",
        "metric": "iou_martensite",
        "direction": "up",
        "expected_size": 0.003,
        "expected_iou_gain": 0.002,
        "falsified_if": "iou_martensite falls by more than 0.002, or the signed fraction error in high-martensite fields becomes more negative than -1.53 pp: this favours the rival that context, not data variety, limits the model.",
        "evidence": [],
        "own_reasoning": "No run has touched crop yet; it is an open question. Epochs per option are not measured; with crop 256 the epoch count should rise well above 263 unless data loading limits it. Opens the input-scale part of the menu proposed in the run 1 analysis.",
        "interactions": null,
        "outside_menu": [
          "random crops of 384 px as a middle ground"
        ]
      }
    ],
    "strategy_notes": "Card 0 has the best chance of a keep and tests the generalization explanation (saturated at 148 vs 263 epochs, small data). Card 1 separates 'boundary error is model-limited' from 'boundary error is a label/image floor' by aiming the loss at hard pixels; it is mainly a learning run. Card 2 opens the untouched crop setting (input scale and steps per minute). They touch three different parts of the menu: augmentation, loss, input size."
  },
  "run_first": 0,
  "why": "With 3 runs left, augmentation is the change the evidence (identical IoU at 148 and 263 epochs on 143 fields) gives most reason to reach the 0.005 keep, and its result also tells generalization-limit from label-floor, which decides whether card 1 is worth a run.",
  "literature_wanted": [
    "Error question: in DP steel SEM segmentation, how large is the disagreement between annotators at ferrite-martensite boundaries, and is a boundary error rate near 29% in a 2 px band typical? Papers on annotation uncertainty or inter-annotator agreement in microstructure segmentation.",
    "Method question: on small grayscale segmentation datasets (about 150 images), what IoU change do photometric and scale augmentation give against flips only, with seed spread? Ablation papers on data augmentation for microscopy or medical image segmentation.",
    "Method question: does focal or boundary-weighted loss reduce boundary error compared with cross entropy plus Dice in binary segmentation, measured by a boundary metric? Loss-function comparison papers (e.g. 'loss functions for medical image segmentation' benchmarks)."
  ]
}
```
