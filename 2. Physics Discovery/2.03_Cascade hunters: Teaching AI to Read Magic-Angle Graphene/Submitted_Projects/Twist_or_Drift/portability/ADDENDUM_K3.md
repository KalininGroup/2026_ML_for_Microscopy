# Addendum K3: off-centre solver-swap controls (written after the freeze, before any K3 fit)

Codex supplied, at 23:27:48Z, HF and HF2 solutions at 11.6 K for eight materials away from the grid centre:
(1.00 | 1.02 | 1.08 | 1.10, 6, 0.8), (1.00 | 1.10, 4, 0.8), (1.02 | 1.08, 8, 0.8); 16 spectra, CPU-checked by Codex,
listed with hashes in its `list.json`. They were not opened before the main protocol was frozen (23:32:47Z) and are
not used to build or select anything. This addendum fixes how they are used; `k3.py` only calls the frozen
`portfit.py`.

Why: K2 has its target at the grid centre, so a collapse to the centre could pass for cancellation. K3 has known
targets on both sides of the centre under a real solver change. The direction fields stay those of the single
reference material (1.05, 6, 0.8).

Design. Each of the 16 spectra is rendered once per scan geometry with total spectral weight and the distortions of
`scripts/real_synth.py`; HF and HF2 of the same material share instrument and noise; seed sequence
[912703, geometry, material index]; bootstrap 500 resamples, seed 912702, top-8. Fits: plain, projected with
D = {CT-QMC, HF, HF2} (the frozen real-scan setting: same solver family, other materials), its energy-reflected
placebo, projected with D = {CT-QMC} only (other solver family and other materials) and its placebo.

Statistics over all maps of the geometries that finish: MAE, signed bias on the low side (1.00, 1.02) and on the
high side (1.08, 1.10), slope of estimate against true angle, and the constant 1.05 (MAE 0.040 on these targets).

Gate G4 (frozen D): MAE(projected) < MAE(plain), MAE(projected) < MAE(placebo), MAE(projected) < 0.040 and
slope(projected) >= 0.75. If K3 finishes in at least two geometries, TRANSPORTABLE also requires G4. The D = {CT-QMC}
results are reported with the same statistics and no gate.

Coverage. Geometries are run in the order Wong low resolution, Oh fig. 1d, Wong high resolution, Oh fig. 1c (fastest
first); any geometry not finished by the hand-off is reported as missing. Rows that Codex marked as failed fillings
are absent from the spectra and are bridged by the forward model up to a filling gap of 0.151, as in the other
controls.
