# Task 1.2 · Fill the Gaps

Approved worker brief. Run on Karla using Claude Fable 5.2 High, the Claude API (promo) Agent SDK provider and Fast mode. The organizer’s objective is to reconstruct missing measurements faithfully, estimate their uncertainty and determine which lines to measure in the next frame.

## Inputs

Use the complete organizer SICM release at /home/fpitlovic/Documents/mic-hackathon-3/recon-a/data12/Images.zip (590 image entries, MD5 cc497b621a5a376f8034efb9854403f6) and the [organizer starter kit](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/1.%20Data%20Analysis%20%26%20Reconstruction/1.2_Fill%20the%20Gaps%3A%20Probabilistic%20Microscopy%20Inpainting%20and%20Scan%20Prediction/starter_kit). All training, calibration and evaluation images come from this archive. Start learned models from scratch. Use the organizer’s masks to simulate missing measurements on the real images. The release supports SICM claims. Account for each entry, identify duplicates and keep related frames together across splits. Use reliable chronological series for next-frame experiments. Single images and frames with uncertain ordering remain useful for reconstruction. Document historical exposure and the grouping information the archive actually provides.

## Work

1. Reconstruct damaged images with measured pixels preserved exactly. Return a per-pixel uncertainty map. Use the organizer masking code for multiple damage amounts and patterns, including missing rows, contiguous bands and damaged patches. Compare methods on identical masks with fixed linear interpolation. The archived full-release reference is 37.88 dB for linear interpolation at 25% random missing rows. Compare new methods against a rerun on their actual evaluation split.
2. Replay consecutive real frames. Choose the next frame’s lines from previous measurements, reconstructions and uncertainty before revealing the new measurements. Count any initial full scan or calibration rows in scan cost. Compare adaptive and fixed schedules at equal row counts using the same reconstruction method. Include the previous-frame method, since the earlier replay showed that the choice of reconstructor can reverse the result.
3. Use the organizer evaluator on missing pixels for MSE, PSNR, SSIM and Pearson correlation. Report texture preservation, uncertainty versus actual error, interval coverage and width. Show quality versus fraction of lines measured, with results by acquisition as well as overall. Document where each policy wins and loses.
4. Use be-delusional and Hillclimb to target the largest real loss against a fixed baseline. Use hillclimb verify with the organizer metrics, save split and mask identifiers, and independently replay the selected method on acquisitions held out from this restart. Keep any historical exposure explicit. Old run caps, the 250 ms target, the 87–93% coverage band and synthetic improvement targets belong to earlier experiments.

## First review and final delivery

Show real examples of a missing band and a damaged patch, plus a short moving sequence with the chosen rows overlaid. Show the original, observed values and mask, reconstruction, uncertainty and actual error on a shared scale where applicable. Include a case where interpolation wins if observed, and an initial quality-versus-scan-cost curve for fixed and adaptive sampling. Identify the acquisition, mask and measured fraction for each example.

Deliver runnable reconstruction and scheduling software, replay instructions, results and figures. Completion is an independently reproducible end-to-end comparison on the organizer archive showing when adaptive scanning helps, by how much, and where fixed scanning works better. A reproducible negative result also satisfies this criterion.
