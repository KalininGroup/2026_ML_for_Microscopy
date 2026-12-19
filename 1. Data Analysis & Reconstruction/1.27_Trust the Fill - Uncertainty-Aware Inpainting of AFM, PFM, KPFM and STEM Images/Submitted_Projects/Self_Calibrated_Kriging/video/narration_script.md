# Narration for the 1:28 video (synthetic voice reads exactly this)

**Title.** Hi, I'm Sakibul Islam Sazzad. For challenge one point two seven, I fill in missing parts of AFM, PFM, KPFM and STEM images, and give an uncertainty you can trust.

**Problem.** Each image teaches its own model. Scan lines, streaks, holes, dropped pixels and stopped scans: the middle row is my fill, and the bottom row shows where I am guessing.

**Method.** I measure each image's spatial covariance from its known pixels only, so scan-line anisotropy and the STEM lattice come for free. Kriging then gives a fill and a variance for every pixel. For a stopped scan, the fill relaxes to the mean at the image's own decorrelation rate.

**Scores.** On the official server, against a harmonic fill, the CRPS drops by ten to forty one percent, and the ninety percent intervals now cover eighty eight to ninety one percent of the truth.

**Calibration.** The calibration never saw the answers. I hide known pixels with the same mask, fill them, and set the error bars so their coverage is honest. It held on the hidden truth.

**Failures.** The server's error maps show where it fails: large holes and stopped scans stay hardest, and STEM is limited by shot noise. But the error bars stay honest.

**Takeaways.** Each image's own covariance, plus honest calibration, beats a smooth fill. Everything reruns with one command. The code is on GitHub. Thanks!

