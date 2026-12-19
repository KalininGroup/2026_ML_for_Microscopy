```json
{
  "card_set": {
    "cards": [
      {
        "changes": [
          {"key": "augment", "value": "flips+brightness+scale"},
          {"key": "crop", "value": 256}
        ],
        "hypothesis": "If training uses random 256 x 256 windows with flips, brightness/contrast and zoom instead of whole fields with flips only, then martensite IoU rises by about 0.006 over the B0 mean (0.803), because B0 runs 263-266 epochs over only 143 fields, so it likely fits the training fields closely; random windows and photometric and scale variation give the network many more distinct inputs per epoch and should cut errors on validation fields whose brightness or grain size differs from the training fields. Augment should contribute most of the gain (regularisation against contrast and scale shift between fields); crop 256 adds window variety and roughly four times cheaper steps, so many more steps fit the 8 minutes.",
        "metric": "iou_martensite",
        "direction": "up",
        "expected_size": 0.006,
        "expected_iou_gain": 0.006,
        "falsified_if": "iou_martensite below 0.805 (inside or near the 0.002 noise band of B0) while the end training loss stays clearly higher than B0's: then the model was not limited by overfitting to the training fields, and the rival explanation (errors come from boundary localisation the architecture cannot resolve, which augmentation does not touch) is favoured. If iou_martensite falls below 0.801, the 256 window removed context the model needs or brightness shifts destroyed the grey-level cue that separates the phases.",
        "evidence": [],
        "own_reasoning": "No literature notes exist yet in this track, so this rests on own reasoning. 143 training fields trained for about 265 epochs is a regime where a 24 M parameter U-Net can memorise; data augmentation is the standard remedy for few annotated images, as argued in 'U-Net: Convolutional Networks for Biomedical Image Segmentation' (Ronneberger, 2015), which I name from memory and expect to stress augmentation for small training sets, not to give a number for SEM steel. The scale zoom (0.8-1.2) mimics small differences in magnification or grain size between fields. Brightness shift up to 0.2 x 255 is large for SEM, where phase contrast partly comes from grey level; contrast is kept relative within a field, so I expect the network to rely on texture and relief more, which should transfer better. Recall and precision are balanced (0.890 / 0.892) and signed fraction error is near 0, so the problem is not class bias but generalisation and boundary errors (boundary_err_rate 0.288). This is the card with the best chance to pass the +0.005 keep threshold, so I combine two settings that both act on the same suspected cause.",
        "interactions": "Crop is cut before augmentation, so zoom acts on the 256 window: zoom-out pads the window border with label 255, which is ignored, so the effective labelled area per step shrinks a little. Smaller windows give the network less context per step; the zoom and brightness variation could then make each step noisier, and with lr 0.0003 cosine over the fixed budget this could slow convergence. Crop 256 makes each step about four times cheaper, so many more epochs fit; that offsets the noisier steps but also means attribution between the two settings is lost.",
        "outside_menu": [
          "elastic deformation augmentation",
          "test-time augmentation with flips at prediction",
          "boundary-weighted loss term"
        ]
      },
      {
        "changes": [
          {"key": "augment", "value": "flips+brightness+scale"}
        ],
        "hypothesis": "If only the augmentation is widened to flips+brightness+scale (whole fields kept), then martensite IoU rises by about 0.004, because the B0 errors come mainly from overfitting to the 143 training fields rather than from too little context or capacity. This gain is above the noise band (0.002) but may stay below the keep threshold (0.005): the run is meant to teach whether the overfitting explanation holds, isolated from the crop change.",
        "metric": "iou_martensite",
        "direction": "up",
        "expected_size": 0.004,
        "expected_iou_gain": 0.004,
        "falsified_if": "iou_martensite within 0.802-0.805 (inside the noise band of B0): then more input variety does not help and the rival explanation, that errors sit at phase boundaries the decoder cannot place precisely (boundary_err_rate 0.288 unchanged within 0.004), is favoured. A drop below 0.801 would show the brightness shift removes a grey-level cue the model needs.",
        "evidence": [],
        "own_reasoning": "Own reasoning, no notes yet. Separates the two main explanations for B0's error: overfitting (helped by augmentation) versus boundary localisation (helped by architecture, not by augmentation). A single setting keeps attribution clean. Whole-field training keeps the epoch count close to B0, apart from a small cost of the zoom resampling on the CPU side, so any gain is not a side effect of more steps.",
        "interactions": null,
        "outside_menu": [
          "per-field histogram normalisation of the input"
        ]
      },
      {
        "changes": [
          {"key": "arch", "value": "unetplusplus"}
        ],
        "hypothesis": "If the decoder is switched from U-Net to UNet++ with the same ResNet-34 encoder, then boundary_err_rate falls by about 0.01 and martensite IoU rises by about 0.003, because the nested dense skip connections fuse encoder features at several scales before the final upsampling and should place the ferrite-martensite boundary more precisely, which is where a large share of B0 errors lie.",
        "metric": "boundary_err_rate",
        "direction": "down",
        "expected_size": 0.01,
        "expected_iou_gain": 0.003,
        "falsified_if": "boundary_err_rate stays within 0.284-0.292 (inside the 0.0041 noise band of 0.2879): then the boundary error is not a decoder-resolution limit, and the rival explanation (overfitting or label uncertainty at boundaries, which a better decoder cannot fix) is favoured. If epochs drop sharply (below about 180) and IoU falls, the slower step cost more than the decoder gained.",
        "evidence": [],
        "own_reasoning": "Own reasoning. 'UNet++: A Nested U-Net Architecture for Medical Image Segmentation' (Zhou, 2018), named from memory, reports gains over U-Net on medical images; I expect a mechanism (multi-scale skip fusion) and a direction, not a size for SEM. The model has only 1.7 M more parameters (26.1 vs 24.4 M) but the nested decoder is slower per step, so fewer epochs fit in 8 minutes; with B0 at about 265 epochs this should still be enough to converge. This card opens the arch setting, which no run has touched, and its expected IoU gain is below the keep threshold, so it is a learning card, not a keep card.",
        "interactions": null,
        "outside_menu": [
          "decoder with attention gates",
          "loss term on distance to the boundary"
        ]
      }
    ],
    "strategy_notes": "Card 0 has the best chance of a keep: it combines two settings that act on the same suspected cause (overfitting of a 24 M parameter model trained about 265 epochs on 143 fields) to clear the +0.005 threshold. Card 1 isolates the augmentation alone to separate the overfitting explanation from the boundary-localisation explanation, with an honest expected gain below the keep threshold. Card 2 opens the untouched architecture setting and tests the boundary-localisation explanation directly through boundary_err_rate."
  },
  "run_first": 0,
  "why": "With all 4 runs left and the first try compared with the B0 mean, the combined augmentation and crop change has the most reason to clear +0.005, and its epochs and loss_at already show whether overfitting was the limit.",
  "literature_wanted": [
    "Method question: for pixel-wise segmentation of grayscale microscopy images with about 150 annotated fields, how much do photometric and scale augmentations change IoU compared with flips only, and when do they hurt? Look for ablation studies on data augmentation for small-data semantic segmentation (e.g. 'data augmentation ablation microscopy segmentation U-Net few training images').",
    "Error question: in SEM images of dual-phase steel, where do ferrite/martensite segmentation errors concentrate (phase boundaries, small martensite islands) and what changes reduced them? Look for 'dual-phase steel martensite segmentation deep learning SEM' papers with per-class IoU and error analysis.",
    "Method question: does training on random crops smaller than the inference field change segmentation accuracy compared with whole-field training at a fixed time budget? Look for 'patch size training full image inference segmentation context ablation'."
  ]
}
```
