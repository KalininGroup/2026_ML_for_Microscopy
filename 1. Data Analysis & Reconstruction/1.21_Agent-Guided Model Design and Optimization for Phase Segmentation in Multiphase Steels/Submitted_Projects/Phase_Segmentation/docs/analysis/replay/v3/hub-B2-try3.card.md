```json
{
  "card_set": {
    "cards": [
      {
        "changes": [
          {"key": "augment", "value": "flips+brightness"}
        ],
        "hypothesis": "If augment goes from flips to flips+brightness (everything else as the kept focal+dice run 2), then martensite IoU rises by about 0.005 over 0.8128 and interior_err_rate falls by more than its 0.0003 band. The reason is that the error that has moved so far is interior, not boundary: run 2 cut interior_err_rate by 0.0031 (10x band) and small_regions_missed by 5.7, while boundary_err_rate stayed inside noise in both runs. Validation fields come from other micrographs than train (grouped split), so gray-level and contrast shifts between micrographs are a likely source of interior errors and of intensity-driven bias such as field 85 (+3.4 pp). Random brightness and contrast (x0.8-1.2, shift +-0.2*255) forces the model to use relative contrast and texture rather than absolute gray level, and adds regularisation where the training loss already reaches 0.031. This drops the assumption shared by runs 1 and 2, that the boundary band is the lever. A gain above the noise band but below +0.005 would teach but could not be kept.",
        "metric": "iou_martensite",
        "direction": "up",
        "expected_size": 0.005,
        "expected_iou_gain": 0.005,
        "falsified_if": "Martensite IoU changes by less than +0.002 (inside noise) against 0.8128 and interior_err_rate does not fall beyond its 0.0003 band. That favours the rival: the remaining interior errors come from shape and label content (fields 76 and 87 already have nearly exact fractions, so their errors are about position), not from gray-level differences between micrographs. A drop in IoU together with a lower training-loss fit would show that intensity is a needed cue and the augmentation removes it.",
        "evidence": [],
        "own_reasoning": "No passage in the notes tests intensity augmentation on SEM data, so this rests on the run record. Run 2 shows the movable error is interior and recall-side (recall +0.0126, precision flat). The split keeps micrographs apart, so validation sees unseen contrast settings. Brightness/contrast jitter is the menu option that addresses that shift. It costs almost nothing per step (a pointwise operation on the CPU loader), so the epoch count should stay near 261, unlike a crop or architecture change. The risk is that SEM gray level is itself the main phase cue: then jitter blurs it and IoU falls. I put the honest gain at the keep threshold, not above it, because the loss change gave +0.0095 on this same interior error and augmentation is usually a smaller lever on a fixed imaging setup.",
        "interactions": null,
        "outside_menu": [
          "flip test-time augmentation averaged over 4 flips",
          "per-field histogram normalisation (CLAHE) of the input",
          "calibrating the martensite probability threshold on validation to remove the +0.38 pp over-prediction"
        ]
      },
      {
        "changes": [
          {"key": "crop", "value": 256},
          {"key": "augment", "value": "flips+brightness+scale"}
        ],
        "hypothesis": "If training uses random 256 x 256 windows with flips+brightness+scale, then boundary_err_rate falls by more than its 0.0041 band from 0.2865, because many more and more varied windows (about 4x cheaper steps, so roughly 4x the epochs in 480 s) plus zoom 0.8-1.2 teach boundary position at several scales. This card tests the assumption shared by runs 1 and 2: that the about 0.29 boundary error is a model limit and not a floor set by labels and image. It is a separating card: my honest IoU gain is about 0, below the keep threshold, so it can teach but likely cannot be kept. Crop sets context (larger windows hold complete structures), zoom sets scale, brightness sets contrast; each has its own reason but together they give up clean attribution.",
        "metric": "boundary_err_rate",
        "direction": "down",
        "expected_size": 0.006,
        "expected_iou_gain": 0.0,
        "falsified_if": "boundary_err_rate changes by less than 0.0041 against 0.2865. After a decoder change (run 1), a loss change (run 2) and now a scale and context change, that would favour the rival: the boundary band is a floor set by the labels or the image, and the last run should go to interior errors and the fraction bias instead. If IoU falls by more than 0.005 while boundary does not move, the loss of context from the 256 window outweighs the extra epochs, as the P32 passage argues.",
        "evidence": [
          {
            "passage": "W4388858758/P32",
            "quote": "Opting for larger patches facilitated the capture of complete structural elements, which would have been potentially obscured in smaller patches.",
            "supports": "crop",
            "expect": "This argues against crop 256 (by argument only, EBSD data, no measurement). It makes me expect a possible loss of interior accuracy from lost context, which is why the IoU expectation is about 0 even if the boundary moves."
          }
        ],
        "own_reasoning": "Crop 256 makes each step about 4x cheaper in pixels, so the fixed 480 s buys roughly 4x the epochs of run 2 (261), each epoch seeing a quarter of the pixels; the total pixels seen are similar, but the windows are more varied. Zoom adds scale invariance that the boundary may need if label edges sit at slightly different widths. The zoom also fills uncovered frame with label 255, which lowers labelled pixels per step a little. Prediction still uses whole 512 fields, so a train/test context gap is the main risk.",
        "interactions": "Crop 256 raises epochs about 4x and removes global context; zoom then shrinks or enlarges that small window further, and out-of-frame pixels become ignored labels, so the effective labelled area per step drops. Brightness jitter adds a second regularisation on top of more epochs, which together may underfit interior intensity cues. If IoU falls, the crop is the likeliest cause; if boundary moves, I cannot say whether crop or zoom moved it.",
        "outside_menu": [
          "a loss that down-weights or ignores a 1-2 px band around label boundaries, to test label uncertainty directly",
          "training at 512 with zoom only, to separate scale from context"
        ]
      }
    ],
    "strategy_notes": "Card 0 asks a different question than runs 1 and 2: it drops the boundary lever and attacks the interior error that has proven movable, with the best chance of a keep among the untouched settings and no epoch penalty. Card 1 tests the assumption both earlier runs shared (boundary is reducible by the model) through scale and context, which no run has touched; it separates 'boundary is a floor' from 'boundary is a model limit' but is not expected to be kept. With 2 runs left, running card 0 first keeps a keep possible on run 3 and leaves run 4 to build on it; card 1's question matters less once the interior is the target."
  },
  "run_first": 0,
  "why": "Both earlier runs bet on the boundary band and it never moved, while interior errors did; brightness/contrast augmentation targets that movable interior error across unseen micrographs at no epoch cost, so it has the best chance of a keep with 2 runs left.",
  "literature_wanted": [
    "Method: does brightness/contrast intensity augmentation improve segmentation IoU on held-out micrographs with different contrast settings? Ablation papers on data augmentation for grayscale microscopy or SEM semantic segmentation (augmentation ablation, domain shift, intensity jitter).",
    "Error: is a ferrite-martensite boundary error of about 0.29 within 2 px a label floor? Papers on annotation uncertainty or inter-annotator agreement at phase boundaries in steel micrograph segmentation (label noise, boundary band, annotation agreement).",
    "Method: effect of training patch size versus full-image training on segmentation accuracy under a fixed compute budget (patch size ablation, context, U-Net)."
  ]
}
```
