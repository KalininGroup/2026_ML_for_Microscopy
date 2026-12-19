# Slide plan (8 slides)

**1. Fill the Gaps: measure fewer lines, know what you can trust**
- Scanning is slow, and the cell moves between frames
- We reconstruct the skipped lines, with a confidence for each pixel
- That confidence then chooses the lines of the next frame
- *Figure: one row of `figures/03_reconstructions_and_uncertainty.png`*

**2. The data, and a fair test**
- 7 SICM time-lapse scenes, 1 separate neuron dataset, 1 graphene STEM video
- Split by scene: neighbouring frames are 99 % alike
- Official masks and official metrics, on missing pixels only
- *Figure: `figures/01_datasets_and_masks.png`*

**3. Approach: start from physics-like interpolation, learn the correction**
- Biharmonic fill, then a small U-Net predicts a correction and its uncertainty
- Measured pixels are never changed
- Trained in about 2 hours on a laptop (3 SICM networks)
- *Figure: `figures/05_method.png`*

**4. Better than every classical method on unseen scenes**
- SICM: 41.1 dB against 40.1 dB, better in 95 % of cases
- New dataset: 32.0 dB against 31.4 dB
- STEM: 23.7 dB against 23.4 dB, after fixing a failure on an unseen Si cluster
- *Figure: `figures/02_accuracy_by_mask.png`*

**5. An uncertainty you can use**
- 90 % intervals contain the truth 92 % of the time on SICM test
- Removing the 20 % least certain pixels halves the error
- On a new dataset it drops to 82 %: our calibration does not transfer. Raw network: 90 %. Recalibrated on one full scan: 87 % on average (74 to 98 %), on three: 89 %
- *Figure: `figures/04_calibration_sparsification.png`*

**6. How few lines do we need?**
- SICM: 10 % of regular lines already give SSIM above 0.95
- New dataset: 20 % for 0.90, 33 % for 0.95
- Spread the gaps: at low budgets, random lines are the worst choice
- *Figure: top row of `figures/06_budget_curves.png`*

**7. Choosing the lines of the next frame**
- Two real sequences, closed loop, 20 % of lines: +0.8 and +1.6 dB over regular lines
- 20 % guided lines are worth about 25 to 27 % regular lines
- If the network also sees the previous frame: +1.2 and +1.9 dB (0.35 and 0.64 dB of it from that frame itself). At 10 % on S4, regular lines are then better by 0.4 dB
- The lines follow the moving cell edge on their own
- *Figures: `figures/07b_next_frame_lines.png` (main), `figures/07_next_frame_gain.png`*

**8. More realistic fills, and the limits** (updated 18 Dec)
- SICM: a stochastic network draws several plausible fills. Texture error (official spectrum metric) 0.18 to 0.09, but the values are slightly off, and each sample is 3 dB less accurate than the average
- Graphene: the average damps the lattice to 0.69 of the truth. A light periodic constraint, chosen on validation, brings it to 0.79 for 0.005 dB and is now the default (retraining with a lattice loss gives 1.06 but costs 0.11 dB)
- Few independent samples, and only one STEM material; line skipping simulated
- Next: a generative model that also gets the SICM values right, more STEM materials, a live microscope test
- *Figures: `figures/10_sicm_samples.png`, `figures/08_stem_lattice.png`; slide images from `src/slide_figs.py samples_ lattice_`*

## Questions to expect
- **Is +1 dB a lot?** It is about 20 % less squared error. The image is already smooth, so the gain is concentrated on cell edges.
- **Did you tune on the test set?** Not for SICM accuracy or the line rule. The STEM fix and the calibration floor came after a first test run. We show both runs.
- **Why not random lines, as in compressed sensing?** They leave wide gaps. Regular lines were better at almost every budget.
- **Why no diffusion model?** One night on a laptop. A lighter stochastic network, trained with an energy score, gets the SICM texture closer but not yet the distribution of values. A diffusion model is the first next step.
