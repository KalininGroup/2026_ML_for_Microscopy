# Sparse STEM Defect Detection · 1.25

**When can an analyst skip image completion?** The [organizer’s task](https://raw.githubusercontent.com/KalininGroup/2026_ML_for_Microscopy/1f534a229ef7a149782220b2094428c85e434ff6/1.%20Data%20Analysis%20%26%20Reconstruction/1.25_Reconstruction-Free%20Defect%20Detection%20from%20Sparse%20STEM%20Measurements/1.25_README.md) fixes the measured positions across methods. For a laboratory decision, also match the number of inspections and time the software. Direct detection still estimates structure. It avoids filling every unobserved pixel.

## What already exists

- [Davenport et al. (2010)](https://mdav.ece.gatech.edu/publications/dbwb-jstsp-2010.pdf) study detection from compressed measurements. Their random projections differ from selecting pixels. [Roccapriore et al. (2025)](https://onlinelibrary.wiley.com/doi/pdfdirect/10.1002/advs.202502551#page=2) infer a lattice from sparse annular scans for atomic targeting. Locating unknown vacancies adds a detection and false-alarm problem.
- [He et al., FSHNet (2021)](https://openaccess.thecvf.com/content/ICCV2021/papers/He_A_Hybrid_Frequency-Spatial_Domain_Model_for_Sparse_Image_Reconstruction_in_ICCV_2021_paper.pdf#page=5) reconstruct from multiple frames and report image-quality metrics. The [reference implementation](https://github.com/icthrm/Sparse-Sampling-Reconstruction) does not itself rank vacancies. Earlier adaptations used different masks and downstream readers. No comparison with published FSHNet establishes superiority on this interleave.
- The project’s provenance audit matched all 107 [EMSeek WSe₂](https://huggingface.co/datasets/gary23ai/EMSeek) images to scaled simulations from the [Khan et al. CycleGAN study](https://arxiv.org/abs/2301.07743). The split groups views by original image. Related simulation families may remain.

## Which comparison answers the question?

**Historical replay, 21 reused EMSeek fields.** At 20% sampling, two equally sized convolutional networks received the same 209,715 measured positions and mask. The reconstruction control used normalized 5×5 interpolation and restored observed values. Direct and completed detectors scored 0.86656 and 0.86313 pooled F1, with a paired difference of +0.34 percentage points (95% interval −0.04 to +0.73). Warm CPU medians on one Mac were 52.34 versus 71.48 ms. Under added noise, direct found 2,527 of 3,133 annotations with 291 false calls. Completion found 2,512 with 296 false calls. Both fell below the local 90% precision target. Fourier completion gave smaller mean location error on matches, 0.526 versus 0.581 pixels for direct.

**Separate physical readers.** Across 48 other simulated fields, median software time was 38.83 ms for optimized direct analysis versus 59.51 ms after optimized completion. On the EMSeek replay, physical readers recalled only 28.6% and 19.1% at calibrated thresholds. At 40 inspections per view both readers found 1,570 annotation appearances with 110 false calls each. A silent list cannot rule out vacancies. No minimum dose, microscope speedup or experimental accuracy follows.

## An untested WSe₂ comparison

[Obrero et al. (2026 proceedings)](https://academic.oup.com/mam/article/32/Supplement_1/ozag053.1002/8742663) report drift-corrected stacks, local intensity normalization and thresholds from Gaussian fits in their [WSe₂ study](https://mm2026.eventscribe.net/fsPopup.asp?PresentationID=1820872&mode=presInfo). A sparse adaptation would estimate intensities only from measured pixels. Freeze thresholds on separate calibration fields. Charge registration, include intact and single-vacancy fields, and compare true and false inspections at equal list budgets. This would test whether the network earns its cost over a familiar site-intensity workflow.
