```json
{
  "card_set": {
    "cards": [
      {
        "changes": [
          {"key": "augment", "value": "flips+brightness+scale"}
        ],
        "hypothesis": "If augment goes from flips to flips+brightness+scale (U-Net/ResNet-34 and all else as B0), then martensite IoU rises by about 0.005 and the per-field fraction bias shrinks (low-tercile +0.67 pp and high-tercile -0.92 pp both move toward 0), because B0 sees each of the 143 training fields about 265 times in 8 minutes and so likely fits field-specific contrast and island sizes; random contrast/brightness removes the shortcut of reading phase from absolute gray level, and random zoom (0.8-1.2) shows the model martensite islands at other sizes, which should help both the small regions it misses (85.7) and the large connected martensite it under-calls in high-fraction fields. Unlike run 1 this change adds no compute per step, so the epoch count should stay near B0's 263-266.",
        "metric": "iou_martensite",
        "direction": "up",
        "expected_size": 0.005,
        "expected_iou_gain": 0.005,
        "falsified_if": "martensite IoU changes by less than +0.002 (inside the seed band) and boundary_err_rate and interior_err_rate both stay within their bands, which favours the rival that B0 is not overfitting and the residual error is boundary label ambiguity in the 2 px band; or frac_mae_pp gets worse by more than 0.4 pp, which would show the brightness shift confuses the gray-level cue the phases rely on.",
        "evidence": [],
        "own_reasoning": "Run 1 (U-Net++) trained only 148 epochs versus B0's ~265 and still matched B0 (+0.0017, inside noise) while cutting false_regions by 31.7 and small_regions_missed by 5.7, both outside their bands. That suggests B0's limit is not raw training time but how well the model generalises from 143 fields: a model with fewer passes regularised better on small and false regions. Stronger augmentation is the menu's direct regulariser and no run has touched it. From my own knowledge (not read in this track): Shorten and Khoshgoftaar 2019, 'A survey on image data augmentation for deep learning', reports that geometric and photometric augmentation helps most on small datasets; Durmaz et al. 2021, 'A deep learning approach for complex microstructure inference' (Nature Communications), trained SEM steel segmentation with augmentation on a small labelled set. I expect a direction, not a size, from them. The zoom step marks uncovered borders as 255, so it costs some labelled pixels per field but adds no wrong labels.",
        "interactions": null,
        "outside_menu": [
          "test-time augmentation (average predictions over flips) to reduce boundary noise without retraining",
          "boundary-aware loss or label smoothing in a 2 px band around ferrite-martensite edges",
          "elastic deformation augmentation"
        ]
      },
      {
        "changes": [
          {"key": "arch", "value": "unetplusplus"},
          {"key": "encoder", "value": "resnet18"}
        ],
        "hypothesis": "If U-Net++ is paired with the lighter ResNet-18 encoder, then martensite IoU rises by about 0.003 against B0, because run 1 showed the U-Net++ decoder suppresses false and missed small regions (false_regions -31.7, small_regions_missed -5.7) but trained only 148 epochs; a ResNet-18 encoder (16.0 M vs 26.1 M parameters) should recover a large part of the lost epochs, so if run 1 was compute-limited the decoder benefit should now show. This gain is above the noise band but likely below the 0.005 keep threshold: it separates 'compute-limited' from 'decoder adds nothing on IoU' more than it aims for a keep.",
        "metric": "iou_martensite",
        "direction": "up",
        "expected_size": 0.003,
        "expected_iou_gain": 0.003,
        "falsified_if": "epochs rise clearly above 148 but martensite IoU stays within +0.002 of B0 (or below run 1's 0.8050), which favours the rival that the budget was never the limit and the decoder change does not move IoU; a drop below B0 by more than 0.002 would point to the smaller encoder losing feature quality.",
        "evidence": [
          {
            "passage": "W4388858758/P33",
            "quote": "Given that UNet-based models have consistently outperformed other model architectures, we recommend using a UNet-based model such as UNet++ [28], Unet3+ [32], R2Unet [33], etc.",
            "supports": "arch",
            "expect": "A recommendation, not a measured comparison, from complex-phase steel: at most a small gain from U-Net++, consistent with run 1's +0.0017; it gives no reason to expect a large effect."
          }
        ],
        "own_reasoning": "Run 1's epoch count (148 vs ~265) is new information that the run-1 card did not have, so retrying U-Net++ with a cheaper encoder is not a plain repeat of a reverted change. ImageNet-pretrained ResNet-18 and ResNet-34 usually differ little on small segmentation datasets, so the encoder swap should cost little accuracy.",
        "interactions": "The encoder swap buys epochs for the heavier decoder; if ResNet-18 features are weaker on SEM texture, the loss in encoder quality could cancel the extra epochs, and then the result would not cleanly separate the two explanations. The epoch count in the result shows how much of the budget was recovered.",
        "outside_menu": [
          "a second seed of run 1 to tell its +0.0017 from noise"
        ]
      },
      {
        "changes": [
          {"key": "crop", "value": 256}
        ],
        "hypothesis": "If training uses random 256 x 256 windows instead of whole 512 x 512 fields, then martensite IoU rises by about 0.003, because each step processes a quarter of the pixels, so the 8 minutes give roughly 4x more optimizer steps, and each epoch draws new windows, which adds translation diversity that acts as a regulariser on 143 fields; prediction on whole fields is unaffected since the network is fully convolutional.",
        "metric": "iou_martensite",
        "direction": "up",
        "expected_size": 0.003,
        "expected_iou_gain": 0.003,
        "falsified_if": "martensite IoU falls by more than 0.002 or the high-tercile fraction error grows more negative than -0.92 pp, which favours the rival that the model needs the whole-field context to recognise large connected martensite, and 256 windows cut those regions apart.",
        "evidence": [],
        "own_reasoning": "Crop is the one setting that changes the number of optimizer steps in the fixed budget without changing the model. A 256 window is still much larger than typical martensite islands in DP steel SEM fields, so context loss should be small except for the largest connected regions. No run has touched it.",
        "interactions": null,
        "outside_menu": [
          "multi-crop sampling (several windows per field per epoch)"
        ]
      }
    ],
    "strategy_notes": "Card 0 aims for a keep: it opens the untouched augment setting, targets generalisation (the failure mode run 1 hinted at through fewer false and missed small regions) and costs no epochs. Card 1 separates two explanations of run 1 (compute-limited decoder vs a decoder that does not move IoU) by buying back epochs with a lighter encoder; its honest gain is below the keep threshold, so it is mainly a learning run. Card 2 opens the crop setting, which changes the number of steps in the budget and adds crop diversity, with whole-field context as its named risk."
  },
  "run_first": 0,
  "why": "With 3 runs left, augmentation is the untouched change with the best chance of a keep, keeps B0's ~265 epochs (unlike run 1), and its result also tells whether B0 is limited by generalisation or by boundary label ambiguity.",
  "literature_wanted": [
    "Method: on small labelled sets of grayscale microscopy images with two-phase pixel labels, what do ablations show for photometric and scale augmentation versus flips only, measured as IoU with seeds? (title or method words: 'data augmentation ablation', 'microstructure segmentation', 'small dataset', 'SEM')",
    "Error: in DP800 / dual-phase steel SEM segmentation, how much of the error sits in a thin band at ferrite-martensite boundaries, and is it attributed to annotation uncertainty? (words: 'dual-phase steel', 'martensite', 'boundary', 'annotation uncertainty', 'inter-annotator')",
    "Method: does training on random patches versus whole images change segmentation IoU under a fixed training time, and does it hurt large connected regions? (words: 'patch size', 'crop size', 'context', 'semantic segmentation', 'ablation')"
  ]
}
```
