```json
{
  "card_set": {
    "cards": [
      {
        "changes": [
          {"key": "arch", "value": "unetplusplus"},
          {"key": "lr", "value": 0.001}
        ],
        "hypothesis": "If the decoder is switched to U-Net++ and the start learning rate is raised to 1e-3 together (ResNet-34, ce+dice, weight 1, flips, crop 512, no postprocess), then martensite IoU rises by about 0.004 over the B0 mean (to about 0.807), because each change separately gave the two largest gains in the record (run 1 U-Net++ +0.0017 with frac_mae_pp 1.09; run 2 lr 1e-3 +0.0021, verdict confirmed) and they act on different limits: U-Net++ adds multi-depth skip fusion for edge placement, while the higher rate lets the slower U-Net++ (only 148 epochs in 8 minutes against 266-271 for U-Net) get further along its loss curve in the fixed budget. U-Net++ contributes about +0.002 (decoder), lr 1e-3 about +0.002 (convergence, likely larger on the epoch-starved U-Net++ than on U-Net). My honest sum, about +0.004, is below the +0.005 keep threshold; this is still the change in the record with the best chance of a keep, and a keep needs a positive draw of about one noise band.",
        "metric": "iou_martensite",
        "direction": "up",
        "expected_size": 0.004,
        "expected_iou_gain": 0.004,
        "falsified_if": "Martensite IoU at or below 0.8054 (no better than lr 1e-3 alone in run 2), or frac_mae_pp above 1.9 pp. That result would favour the rival: the run 1 and run 2 gains were seed noise at the edge of the 0.002 band, not real effects that add, and boundary error (0.288) is a label-ambiguity floor no menu change moves.",
        "evidence": [],
        "own_reasoning": "Last run: learning has no value, so I pick the change the logged numbers give most reason to expect kept. Only two runs moved IoU in the right direction at or beyond the noise band: run 2 (lr 1e-3, +0.0021, confirmed) and run 1 (U-Net++, +0.0017, and the best frac_mae_pp of any run, 1.09 against 1.41). Both ran without errors, so the combination is close to configurations that ran. Epoch count is the key interaction: U-Net++ trained 148 epochs against 263-266 for B0 and its end training loss (0.0653) sat above run 2's (0.0598), so it was the more under-trained of the two; a 3.3x higher start rate under the same cosine schedule is the menu's only lever to buy back convergence in fixed time. Run 3 shows that changes acting on input statistics do nothing here, so I stay with capacity and optimisation. martensite_weight 2 is untested and risks the frac_mae guard, since low and mid tercile fields already over-predict by about +0.9 pp. From my own knowledge, Zhou et al. 2018 'UNet++: A Nested U-Net Architecture for Medical Image Segmentation' reports gains of U-Net++ over U-Net in IoU of roughly one to a few points on medical datasets with longer training than ours; I take only the direction from it, not the size.",
        "interactions": "Additive in the good case: U-Net++ improves edge fusion, lr 1e-3 compensates for its fewer epochs. Risk: without warm-up, a 1e-3 start rate on the deeper nested decoder (random init) under mixed precision could be unstable early; run 2 at 1e-3 on U-Net trained smoothly (loss at 25%: 0.178), so I judge the risk low. If the higher rate mainly helps by reaching convergence and U-Net++ was already near its floor, the gains overlap and the sum falls to about +0.002.",
        "outside_menu": ["learning-rate warm-up for the first 5% of the budget", "longer training budget for U-Net++ to match U-Net epochs", "test-time augmentation with flips"]
      },
      {
        "changes": [
          {"key": "martensite_weight", "value": 2}
        ],
        "hypothesis": "If the martensite class weight in the cross-entropy term is raised from 1 to 2 (all else B0), then martensite IoU rises by about 0.002, because under-prediction in high-martensite fields (high tercile -1.3 to -2.2 pp in runs 2 and 3) is a recall shortfall that a heavier weight on martensite pixels pushes back. The gain is below the keep threshold and could only be kept on a lucky draw.",
        "metric": "recall_martensite",
        "direction": "up",
        "expected_size": 0.008,
        "expected_iou_gain": 0.002,
        "falsified_if": "recall_martensite rises by less than 0.0026 (the noise band), or it rises but precision falls more and frac_mae_pp worsens by more than 0.5 pp. That would favour the rival: the high-tercile under-prediction is field content (dense, connected martensite that the model reads as ferrite) and not a class-balance effect, so a uniform weight only shifts low and mid fields further into over-prediction.",
        "evidence": [],
        "own_reasoning": "Direct test of the open question in the run 3 notes. Against it: Dice already balances the two classes, B0 precision and recall are equal (0.892 / 0.890) and the overall signed bias is about 0, so a uniform weight should mainly add martensite everywhere, worsening low and mid tercile fields that already over-predict by about +0.9 pp. That is why it does not go first on the last run.",
        "interactions": null,
        "outside_menu": ["per-field adaptive threshold on the martensite probability", "boundary-weighted loss"]
      },
      {
        "changes": [
          {"key": "crop", "value": 256}
        ],
        "hypothesis": "If training uses random 256 x 256 windows instead of whole fields (all else B0), then martensite IoU changes by about +0.001, because each step costs about a quarter of the compute, so the 8 minutes give several times more epochs, and new random windows every epoch act as a translation augmentation on only 143 fields. Against this, each step sees only a quarter of the pixels and less context, so per-pixel training signal in the budget is about the same.",
        "metric": "iou_martensite",
        "direction": "up",
        "expected_size": 0.003,
        "expected_iou_gain": 0.001,
        "falsified_if": "Martensite IoU below 0.8013 (more than one noise band below B0), or small_regions_missed and boundary_err_rate unchanged within noise while IoU drops. That would favour the rival: the model is limited by context and label ambiguity at phase edges, not by data variety or the number of epochs.",
        "evidence": [],
        "own_reasoning": "Opens a part of the menu no run has touched. The pixel throughput per second is roughly the same as with crop 512, so the main new effect is more varied windows; I expect a small change of either sign. A poor last-run choice, listed for strategy contrast.",
        "interactions": null,
        "outside_menu": ["random 90-degree rotations", "multi-scale inference"]
      }
    ],
    "strategy_notes": "Card 0 is the best-chance keep: it combines the only two changes that moved IoU at or beyond the noise band and that both ran cleanly, with a mechanism for why they add (lr 1e-3 buys back the epochs U-Net++ loses). Card 1 separates explanations for the high-tercile under-prediction (class balance against field content) but risks the fraction guard and cannot be kept on an honest estimate. Card 2 opens an untouched setting (crop) with an uncertain sign. On the last run only card 0 has a fair chance of a keep."
  },
  "run_first": 0,
  "why": "Last run: card 0 combines the two clean runs with the largest logged IoU gains (+0.0021 confirmed, +0.0017) whose mechanisms should add, giving the best chance of clearing +0.005 without hurting frac_mae_pp.",
  "literature_wanted": [
    "Under a fixed training-time budget, how does a nested or densely connected decoder compare with a plain U-Net decoder when the learning rate is also changed? Method words: UNet++ ablation, learning rate, training budget, segmentation IoU.",
    "In binary segmentation of microscopy images, does class-weighted cross-entropy combined with Dice change the per-image area fraction bias, and in which direction for images with a high minority-class share? Method words: class weighting, Dice loss, area fraction error, phase fraction.",
    "How large is the boundary error floor from annotation uncertainty at phase edges in SEM segmentation of dual-phase steel? Method words: inter-annotator agreement, boundary band error, ferrite martensite labels."
  ]
}
```
