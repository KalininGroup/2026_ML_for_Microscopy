# Narration for the 1:50 video (synthetic voice reads exactly this)

**Title.** Hi, I'm Sakibul Islam Sazzad. For challenge one point five, I predict perovskite photoluminescence below the diffraction limit from correlated AFM, with error bars.

**Problem.** The same region was measured with AFM, time-resolved EFM, Kelvin probe and PL. AFM resolves single wrinkles; the PL is blurred into half-micron pixels.

**Registration.** I register the raw PL onto the AFM frame: a flip, a two hundred seventy five degree rotation, and unit scale. Each PL pixel becomes a known footprint, with a PSF of point six microns.

**Method.** That footprint is a forward operator. True PL is AFM features plus a smooth residual, and it must reproduce the measured PL once blurred. The mean and uncertainty are exact.

**Result.** Deconvolution alone gives a smooth map. The AFM guided reconstruction resolves one-micron bright bands on individual wrinkle ridges, and passes through the measured pixels.

**Validation.** On held-out blocks, R squared is point seven one, versus point four one without AFM, and the error bars are calibrated.

**Physics.** PL is brighter on ridges, where EFM photo-charging is faster and deeper. Lifetimes of eleven to fourteen nanoseconds, and the slow ion-like recovery, are uniform. So ridges generate or emit more light.

**Robustness.** It is robust. Nested cross-validation gives the same score, quarter-micron registration errors barely change it, and synthetic tests recover sub-diffraction detail at point nine eight.

**Takeaways.** A physics-first pipeline: seventy one percent of held-out PL from AFM, with honest uncertainty, on a laptop. The code is on GitHub. Thanks!

