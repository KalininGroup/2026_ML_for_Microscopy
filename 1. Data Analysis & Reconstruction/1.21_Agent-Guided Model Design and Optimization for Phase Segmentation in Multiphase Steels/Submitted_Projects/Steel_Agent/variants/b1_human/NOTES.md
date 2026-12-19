# B1 notes (one block per try)

Rules: B1 was done by 3 team members WITH AI assistance (Claude: paper search and checking, implementing the hypotheses, notebook). Every hypothesis must be justified by a cited paper and our problem; the humans chose which hypotheses to run and decided keep/discard. Time in logs/b1/time_log.csv.

## Plan (ranked, updated after tries 1-3: three input/loss changes lost, so representation first)
| Rank | | Hypothesis | Paper basis | Status |
|---|---|---|---|---|
| 1 | H5 | Encoder pretrained ImageNet → MicroNet (microscopy) instead of ImageNet | Stuckner et al. 2022, npj Comput Mater 8, 200, doi:10.1038/s41524-022-00878-5: ImageNet→MicroNet pretraining "often provided the best results"; same ResNet34 + U-Net, same runtime. Caveat: with full training data the gain there was ~0 | try 4: kept (+0.00001, within noise) |
| 2 | H6 | TopK + Dice loss (CE only on the hardest pixels) | Medghalchi et al. 2024 Sec. 2.1.1 / Fig. 4d (tested on our dataset); Ma et al. 2021, Med Image Anal 71, 102035, doi:10.1016/j.media.2021.102035 (Dice + TopK among the most robust). Caveat: Medghalchi found no significant difference between losses | try 5: discarded (−0.0488) |
| 3 | H8 | 50 % dropout before the segmentation head (from teammate) | C. Shen et al., "A generic high-throughput microstructure classification and quantification method for regular SEM images of complex steel microstructures combining EBSD labeling and deep learning", J. Mater. Sci. Technol. 93, 191–204 (2021), doi:10.1016/j.jmst.2021.04.009, Sec. 2.2.1: U-Net on DP-steel SEM, "batch normalization and dropout regularization with a rate of 50%" against overfitting. Caveats: no ablation (setup found by trial and error), placement of dropout not specified, their U-Net is trained from scratch on 248 128-px patches; B0 shows little overfitting (best epoch 41/50) | try 6: discarded (−0.0028) |
| 4 | C | Boundary-weighted cross-entropy | Ronneberger et al. 2015, Eq. 2 border term; our band version is an approximation. Similar reweighting idea as H1, which lost | try 7: discarded (−0.0009) |
| 5 | H9 | Test-time augmentation by mirroring (val/test prediction averaged over 4 mirrors) | Isensee et al. 2021, nnU-Net, Nature Methods 18, 203–211, doi:10.1038/s41592-020-01008-z, Methods/Inference (fixed default); used by Medghalchi et al. 2024 on our dataset. Overlap: B2 also kept a TTA (its try 2), found without a paper | try 8: kept (+0.0021) |
| 6 | H7 | Elastic deformation augmentation | Ronneberger et al. 2015 Sec. 3.1; Medghalchi Sec. 2.1.1 (geometric aug, no significant difference). Related to B2's kept affine aug | planned |
| – | A | CLAHE | Zuiderveld 1994 | try 1: discarded (−0.0085) |
| – | H4 | nnU-Net intensity augmentation | Medghalchi et al. 2024 | try 2: discarded (−0.0021) |
| – | H1 | Class-weighted CE | Ronneberger et al. 2015 Eq. 2 | try 3: discarded (−0.0052) |
Removed (no solid paper basis for our problem, team rule: every change must be justified by a paper and our problem):
- H3 ResNet50: Azimi's "depth matters" is not isolated in their tables; Stuckner et al. 2022 compare encoder families, not depths, and find no clearly better family in-distribution (Table 4).
- H2 lr 1e-4: Azimi's 1e-4 is for their object-classification CNN, not segmentation; no segmentation paper found that shows a lower lr helps here.
- D morphological post-processing: Medghalchi et al. 2024 (p. 3) deliberately use none, so small martensite islands are not removed.
- E Sobel edge channel: no paper found.

Sequential: keep a try only if val mIoU beats the best so far (B0: 0.8589).

## Try 1: CLAHE (hypothesis A)
- Change: CLAHE on every image before the U-Net (clip limit 2.0, 8×8 tiles), in `model.py` forward(), so train, val and test get the same preprocessing. Everything else = B0.
- Hypothesis: normalising local contrast per image makes the martensite/ferrite contrast more uniform across images, so val mIoU and martensite IoU go up.
- Source: K. Zuiderveld, "Contrast Limited Adaptive Histogram Equalization", in P. S. Heckbert (ed.), *Graphics Gems IV*, Academic Press / Morgan Kaufmann, 1994, pp. 474–485, ISBN 0-12-336155-9.
  Background: S. M. Pizer et al., "Adaptive Histogram Equalization and Its Variations", *Computer Vision, Graphics, and Image Processing* 39, 355–368 (1987).
  (No DOI could be verified for either; no SEM/steel paper using CLAHE verified yet: add one here if you find it.)
- Result: val mIoU 0.8504 (B0 0.8589, −0.0085) → DISCARDED (worse than B0). Reverted to B0 state for try 2.

## Try 2: nnU-Net intensity augmentation (hypothesis H4)
- Change: B0 (CLAHE removed) + `train_transform`: B0's flips/90° rotations, then the intensity part of the nnU-Net default augmentation with its probabilities and ranges: Gaussian noise (p 0.1, variance 0–0.1), Gaussian blur (p 0.1, sigma 0.5–1), brightness ×0.75–1.25 (p 0.15), contrast 0.75–1.25 (p 0.15), low resolution 0.5–1 (p 0.125), gamma 0.7–1.5 (p 0.1 inverted, p 0.3 normal). Applied on the z-scored image, mapped back to [0,1]. Training only.
- Hypothesis: SEM images vary in brightness, contrast and noise (etching, preparation, imaging); training with this variation improves generalisation, so val mIoU goes up.
- Source: S. Medghalchi et al., "Automated segmentation of large image datasets using artificial intelligence for microstructure characterisation and damage analysis", *Materials & Design* 243, 113031 (2024), Sec. 2.1.1 (nnU-Net default augmentation). Parameters from nnU-Net v2 code (nnUNetTrainer.get_training_transforms). Background: Ronneberger et al. 2015, Sec. 3.1.
  Note: Azimi et al. 2018 only used rotations (+~2–3 pp, Table 2) and tested noise robustness (Fig. 8b), but never augmented grey values.
- Result: val mIoU 0.8568 (best so far B0 0.8589, −0.0021) → DISCARDED. Reverted to B0 state for try 3.

## Try 3: class-weighted cross-entropy (hypothesis H1)
- Change: B0 (tries 1 and 2 removed) + `build_loss`: cross-entropy weighted per class with inverse pixel frequency of the 144 train masks (ferrite 0.573, martensite 1.427; mean 1), soft Dice unchanged.
- Hypothesis: martensite is the minority class (28.6 % of train pixels) and has the lower IoU in B0 (val 0.793 vs 0.925); weighting it up makes the model miss fewer martensite pixels, so martensite IoU and val mIoU go up.
- Source: O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation", MICCAI 2015, LNCS 9351, doi:10.1007/978-3-319-24574-4_28, Sec. 3, Eq. 2 (w_c: weight map that balances class frequencies). Related: Azimi et al. 2018, Sci Rep 8, 2128, Table 2 (class balancing 87.98 → 90.97 %, done by sampling, not by loss weights).
- Result: val mIoU 0.8537 (best so far B0 0.8589, −0.0052) → DISCARDED.

## Try 4: microscopy-pretrained encoder (hypothesis H5)
- Change: B0 (tries 1-3 removed), but the ResNet34 encoder starts from ImageNet → MicroNet weights (NASA, MIT licence, github.com/nasa/pretrained-microscopy-models) instead of ImageNet. First conv summed from 3 to 1 channel (as smp does for ImageNet). Everything else = B0.
- Hypothesis: features learned on >100k micrographs (incl. steel) fit SEM phase contrast better than natural-image features, so val mIoU goes up.
- Source: J. Stuckner, B. Harder, T. M. Smith, "Microstructure segmentation with deep learning encoders pre-trained on a large microscopy dataset", *npj Computational Materials* 8, 200 (2022), doi:10.1038/s41524-022-00878-5.
- Result: val mIoU 0.85887 (best so far B0 0.85885, +0.00001) → KEPT by the rule (higher than best), but the difference is far inside seed noise (B0 std ≈ 0.002–0.003): practically equal to B0. Later tries build on this state.

## Try 5: TopK + Dice loss (hypothesis H6)
- Change: kept state of try 4 (MicroNet encoder) + `build_loss`: cross-entropy averaged only over the hardest 10 % of pixels (TopK10 as in nnU-Net) + B0's soft Dice.
- Hypothesis: the remaining errors sit on hard pixels (thin martensite, phase boundaries); concentrating the CE on them raises martensite IoU and val mIoU.
- Source: S. Medghalchi et al., *Materials & Design* 243, 113031 (2024), Sec. 2.1.1 / Fig. 4d (TopK + Dice tested on this dataset); J. Ma et al., "Loss odyssey in medical image segmentation", *Medical Image Analysis* 71, 102035 (2021), doi:10.1016/j.media.2021.102035.
- Result: val mIoU 0.8101 (best so far try 4: 0.8589, −0.0488) → DISCARDED. Clearly worse, far outside seed noise. Back to the try-4 state.

## Try 6: 50 % dropout before the segmentation head (hypothesis H8)
- Change: kept state of try 4 (MicroNet encoder; try 5 TopK removed, default loss again) + `nn.Dropout(0.5)` on the decoder output right before the segmentation head (training only).
- Hypothesis: dropout reduces overfitting on 144 training images, so val mIoU goes up.
- Source: C. Shen et al., "A generic high-throughput microstructure classification and quantification method for regular SEM images of complex steel microstructures combining EBSD labeling and deep learning", *J. Mater. Sci. Technol.* 93, 191–204 (2021), doi:10.1016/j.jmst.2021.04.009, Sec. 2.2.1 ("batch normalization and dropout regularization with a rate of 50%"). Placement before the head is our choice (the paper does not specify it).
- Result: val mIoU 0.8561 (best so far try 4: 0.8589, −0.0028) → DISCARDED (slightly worse, about seed-noise size). Back to the try-4 state.

## Try 7: boundary-weighted cross-entropy (hypothesis C)
- Change: kept state of try 4 (MicroNet encoder; try 6 dropout removed) + `build_loss`: CE weighted ×3 in a band of 5 px (2 px each side) around ferrite/martensite boundaries, ×1 elsewhere, + B0's soft Dice.
- Hypothesis: many remaining errors sit at phase boundaries; weighting them more sharpens boundaries, so martensite IoU and val mIoU go up.
- Source: O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation", MICCAI 2015, LNCS 9351, doi:10.1007/978-3-319-24574-4_28, Sec. 3, Eq. 2 (border term of the weight map). Approximation: the paper weights thin gaps between touching objects (w0 = 10, sigma ≈ 5 px via distances d1, d2); we use a simpler band around all phase boundaries.
- Result: val mIoU 0.8579 (best so far try 4: 0.8589, −0.0009) → DISCARDED (within seed noise). Back to the try-4 state.

## Try 8: mirror test-time augmentation (hypothesis H9)
- Change: kept state of try 4 (MicroNet encoder; try 7 boundary loss removed), training unchanged. In eval mode (val and test) the prediction is the mean softmax over the image and its 3 mirrored versions (flip x, flip y, both), each flipped back.
- Hypothesis: SEM microstructures have no preferred orientation, so mirrored images are equally valid inputs; averaging the 4 predictions smooths random errors at phase boundaries and raises val mIoU.
- Source: F. Isensee, P. F. Jaeger, S. A. A. Kohl, J. Petersen, K. H. Maier-Hein, "nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation", *Nature Methods* 18, 203–211 (2021), doi:10.1038/s41592-020-01008-z, Methods, Inference: "Test time augmentation by mirroring along all axes is applied". Medghalchi et al. 2024 used nnU-Net on this dataset.
- Caveats: the model is retrained for this try, so the result also contains seed noise (~0.002); expected effect small. B2 also kept a TTA (its try 2), reached by the agent's own reasoning; B1 reached it via the nnU-Net paper.
- Result: val mIoU 0.8610 (best so far try 4: 0.8589, +0.0021) → KEPT. Gain is about the size of seed noise; the 3-seed final eval will show whether it holds.

## Final B1 configuration
B0 + ImageNet→MicroNet ResNet34 encoder (H5, try 4) + mirror test-time augmentation (H9, try 8). Best val mIoU 0.8610 (B0 0.8589). 8 tries: 2 kept, 6 discarded. Final eval: 3 seeds + test (report/final_eval.py).

