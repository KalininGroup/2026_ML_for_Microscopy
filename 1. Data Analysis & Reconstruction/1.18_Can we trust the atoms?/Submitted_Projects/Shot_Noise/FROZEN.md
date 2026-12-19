# Frozen settings (chosen on ladder-30 validation split only, before any test run)

Date frozen: 2026-12-15

- Noise model: Poisson-Gaussian var(mu) = a*mu + b, fit per image (Immerkaer operator, 20 intensity bins, top-25% curvature pixels excluded).
- Detection test: PSF-weighted matched filter, psf_sigma = 2.0 px; background = 10th percentile of the PSF-smoothed image in a 15 px window.
- Image confidence: estimated precision = fraction of detections with z > 5.
- Detection filter ("raw+z"): drop raw detections with z <= 5. Not applied to Gaussian (hurt recall on validation).
- Dropped: lattice-spacing term (no consistent gain on validation).

Validation evidence (108 images, 9 scenes, 31 raw failures):
- Raw: Spearman(conf, F1) 0.38 -> 0.94; AURC 0.241 -> 0.051 (oracle 0.047); failures in top 50% 18.5% -> 0%.
- Per-detection AUROC TP vs FP: raw 0.711 -> 0.956; Gaussian 0.593 -> 0.924.
- Raw pooled F1 with z filter: 0.810 -> 0.910.
- Noise-model a vs true 1/dose: ratio 0.91-1.04 across noise levels 01-11.
