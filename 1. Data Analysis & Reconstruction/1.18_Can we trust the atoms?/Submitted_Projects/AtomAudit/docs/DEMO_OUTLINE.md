# Two-minute demo outline

Total ~2:00. Every number below is in `outputs/report/` and the README.

| Time | Show | Say |
|---|---|---|
| 0:00–0:15 | Title: "Sharper is not always truer" | Enhancement makes STEM images look better. We asked whether the atom columns measured from them can be trusted, using the starter's fixed atom finder for every method. |
| 0:15–0:40 | `fig5_failure_overlay.png`, top row | On real ParticleLocSeg images, Gaussian smoothing erases columns on the nanoparticle. Recall at 8–10 px spacing drops from 0.97 to 0.90 (σ=1) and 0.65 (σ=2). Matched-only error *improves*, because the hard columns are gone, so it is potentially affected by selection bias. |
| 0:40–1:05 | Same figure, magenta crosses; audit table in the README | AtomAudit asks the raw image what the enhanced read-out dropped. Fitted only on synthetic validation and frozen: 48 of 50 review candidates sit on a lost column, recovering 47 of 51 lost columns one-to-one. |
| 1:05–1:30 | `fig3_error_vs_coverage.png` / Wei ablation table | On 94 Wei images (25 materials), ranking by estimated F1 accepts 4 failures among the top half instead of 16 for the starter confidence. The ablation shows the audit term drives this (ΔAURC −0.21 vs trust-only, CI excludes 0). |
| 1:30–1:45 | Terminal: `python -m trustatoms.infer image.npy` → `overlay.png`, `report.json` | One command per image: coordinates, a trust ranking score, a short review list, and a scale warning when the lattice is outside the validated 7.7–16 px. |
| 1:45–2:00 | Limits slide | Honest negatives: on Wei most lost columns get no candidate (6% recovered), the audit fails above 14 px, scores are rankings rather than calibrated probabilities, and references are not physical truth. Prior denoising work (Vincent et al. 2021) builds better denoisers; we audit any denoiser without a new network. |
