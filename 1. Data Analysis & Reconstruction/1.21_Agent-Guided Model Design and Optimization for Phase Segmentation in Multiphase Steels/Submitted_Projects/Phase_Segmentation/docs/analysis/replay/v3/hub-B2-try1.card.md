```json
{
  "card_set": {
    "cards": [
      {
        "changes": [
          {"key": "augment", "value": "flips+brightness+scale"},
          {"key": "arch", "value": "unetplusplus"}
        ],
        "hypothesis": "If augment goes from flips to flips+brightness+scale and arch from unet to unetplusplus, then martensite IoU rises by about 0.006 over the B0 mean (0.8033), because (a) B0 sees the same 143 fields about 265 times with only flips, so it can memorise field-specific grey levels and grain sizes; brightness/contrast and zoom make it rely on shape and texture that carry over to the 20 validation fields (expected share about +0.003 to +0.004), and (b) the nested dense skip connections of UNet++ fuse fine encoder features into the decoder at several depths, which should cut errors in the 2 px boundary band where B0 is wrong on 28.8 % of pixels (expected share about +0.002 to +0.003). Neither part alone is likely to clear the 0.005 keep threshold, which is why both go in one run.",
        "metric": "iou_martensite",
        "direction": "up",
        "expected_size": 0.006,
        "expected_iou_gain": 0.006,
        "falsified_if": "martensite IoU changes by less than +0.002 (inside the seed noise band) or falls, with boundary_err_rate not below 0.2838 (B0 minus the 0.0041 band). That result favours the rival explanation: B0's errors come mainly from ambiguous labels at phase boundaries (an annotation ceiling), not from overfitting or decoder resolution, so no menu change can move them much. A rise in IoU together with frac_mae_pp worse by more than 0.5 pp would instead point to the zoom shifting the predicted area fraction.",
        "evidence": [],
        "own_reasoning": "No literature notes exist yet for this track, so this rests on own reasoning. B0 trains 263-266 epochs on 143 fields with flips only: many passes over little data, which usually means the model fits training-field specifics. Brightness/contrast jitter covers SEM detector and contrast differences between fields; zoom 0.8-1.2 covers grain-size spread. Both leave labels unchanged except at zoomed borders, where the pixels become 255 and are ignored. From my own knowledge: Zhou et al. 2018, 'UNet++: A Nested U-Net Architecture for Medical Image Segmentation', reports IoU gains over U-Net of a few points on medical segmentation sets. I take only the direction from it, not the size, because it measured other images and other training budgets. UNet++ steps are slower (heavier decoder), so it will train fewer than 265 epochs in the 480 s. B0's epoch count is far past where gains flatten, so I expect a small or no loss from that. Precision and recall in B0 are balanced (0.892 / 0.890), so I do not change the class weight or the loss: there is no bias to correct.",
        "interactions": "Stronger augmentation makes each epoch harder to fit and UNet++ trains fewer epochs per 480 s. Together they could leave the model under-trained, so the gain would be smaller than the sum. On the other hand the higher-capacity UNet++ decoder is the part most at risk of overfitting, and augmentation counters that, so the two can also reinforce each other. Zoom adds 255-ignored borders, which slightly reduces labelled pixels per step; I expect this to matter little.",
        "outside_menu": [
          "test-time augmentation (flip averaging) at prediction",
          "boundary-aware loss term (e.g. distance-weighted CE) on the 2 px band",
          "per-field histogram normalisation of the SEM input"
        ]
      },
      {
        "changes": [
          {"key": "augment", "value": "flips+brightness+scale"}
        ],
        "hypothesis": "If augment goes from flips to flips+brightness+scale (all else as B0), then martensite IoU rises by about 0.004, because about 265 epochs on 143 fields with flips only lets the network fit field-specific grey levels and grain sizes, and contrast/zoom jitter forces features that transfer to the validation fields. The expected gain is above the 0.002 noise band but probably below the 0.005 keep threshold: this run is meant to teach (is overfitting the limiting factor?) rather than to be kept.",
        "metric": "iou_martensite",
        "direction": "up",
        "expected_size": 0.004,
        "expected_iou_gain": 0.004,
        "falsified_if": "martensite IoU within +/-0.002 of 0.8033 or lower. That favours the rival: B0 is not limited by data diversity but by boundary resolution or label ambiguity at phase boundaries, which would point the next runs to the architecture or loss, not to augmentation.",
        "evidence": [],
        "own_reasoning": "Own reasoning, no notes yet. Clean single-setting test of the overfitting explanation. Augmentation adds almost no GPU time per step, so the epoch count should stay near B0's 263-266 and the comparison is not confounded by training time. Kind of paper I would want: ablations of photometric and scale augmentation for semantic segmentation on small grayscale micrograph datasets.",
        "interactions": null,
        "outside_menu": [
          "rotation by 90 degrees as an extra augmentation step",
          "elastic deformation augmentation"
        ]
      },
      {
        "changes": [
          {"key": "loss", "value": "focal+dice"}
        ],
        "hypothesis": "If loss goes from ce+dice to focal+dice, then boundary_err_rate falls by about 0.008 and martensite IoU rises by about 0.003, because the (1-p)^2 factor reweights the CE term toward pixels the model is still unsure about. Those lie mostly in the 2 px boundary band and in small martensite islands (B0 misses about 86 small regions), while easy interior pixels already have p close to 1. The IoU gain is expected to be below the keep threshold, so this card mainly tests whether hard boundary pixels can be learned at all.",
        "metric": "boundary_err_rate",
        "direction": "down",
        "expected_size": 0.008,
        "expected_iou_gain": 0.003,
        "falsified_if": "boundary_err_rate does not fall by more than the 0.0041 noise band (stays above 0.2838). That favours the rival: errors at the boundary are label ambiguity, which no reweighting of hard pixels can fix. If small_regions_missed also does not fall by more than 1.15, hard-pixel focus does not help small islands either.",
        "evidence": [],
        "own_reasoning": "Own reasoning, no notes yet. From my own knowledge: Lin et al. 2017, 'Focal Loss for Dense Object Detection', introduced the (1-p)^gamma term to down-weight easy examples; it was tested on detection, not on boundary pixels of micrographs, so I take only the mechanism. In this code the focal term uses the plain mean, not the weighted mean, so its scale is smaller than CE; Dice keeps its full weight, which could shift the balance toward Dice. Loss choice does not change step time, so epochs should stay near B0's.",
        "interactions": null,
        "outside_menu": [
          "boundary loss or Hausdorff-distance loss",
          "tunable focal gamma"
        ]
      }
    ],
    "strategy_notes": "Card 0 is the best chance of a keep: two changes, each with its own mechanism (overfitting from many epochs on few fields, and boundary errors from decoder resolution), sized together to clear the 0.005 threshold. Card 1 isolates the overfitting explanation with one setting and no epoch cost; it separates 'data diversity limits B0' from 'boundary/label ambiguity limits B0' but is unlikely to be kept. Card 2 opens the loss part of the menu, which card 0 does not touch, and targets the boundary band and small regions directly through hard-pixel weighting; it tests whether boundary errors are learnable at all. No literature notes were available in this packet, so every card has empty evidence and rests on own_reasoning."
  },
  "run_first": 0,
  "why": "With 4 runs left, an early keep raises the reference for later runs. Card 0 is the only card whose honest expected gain (0.006) clears the 0.005 keep threshold, and each of its two changes has its own mechanism aimed at B0's likely errors.",
  "literature_wanted": [
    "Method question: in semantic segmentation of small grayscale micrograph datasets (about 150 images) trained for many epochs, how much do photometric (brightness/contrast) and scale augmentation change IoU against flips only? Wanted: augmentation ablation papers, 'data augmentation ablation semantic segmentation small dataset microscopy'.",
    "Error question: in SEM segmentation of ferrite and martensite in dual-phase steel, what share of errors lies at phase boundaries, and do the papers attribute it to annotation ambiguity or to model resolution? Wanted: DP steel SEM segmentation papers with an error analysis or inter-annotator agreement.",
    "Method question: when nested or dense skip connections (UNet++) replace plain U-Net skips under a fixed training budget, how do boundary accuracy and IoU change, and at what cost in training speed? Wanted: 'UNet++ versus U-Net ablation boundary IoU'."
  ]
}
```
