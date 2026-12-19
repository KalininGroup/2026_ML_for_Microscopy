# TrustField: know when to trust an electron-holography phase map
**Challenge 3.20, Trust the field | Microscopy Hackathon 3 | Author: Hammam Abu Saleh**

Reconstructs phase from off-axis holograms, attaches calibrated per-pixel intervals and decides
for each scene: **accept**, **acquire more**, or **flag**.

## Run
    pip install -r requirements.txt
    python study.py            # about 4 min on one CPU; writes results/
    python run_experimental.py object.tif reference.tif
`TrustField.ipynb` walks through one scene and the headline table.

## Method
1. Fourier sideband reconstruction with a fixed aperture (same resolution for every method).
2. Per-frame fringe-drift removal, then coherent averaging of complex waves.
3. Uncertainty from shot noise estimated in empty Fourier space; drift/charging test from frame scatter.
4. Calibration on 300 scenes (seeds 1000-1299); test on 600 unseen scenes (5000-5599) and
   300 shifted-domain scenes (9000-9299).
5. Policy: 2, 4, 8, 16 pairs; stop when the predicted bound is below 0.12 rad, flag on inconsistency
   or when 16 pairs could not suffice.

## Limitations
- Synthetic data only. Experimental accuracy is **not** validated.
- A stale reference (instrument distortion changed between object and reference) is **not detected**;
  it causes every confidently wrong decision in the study. Re-verify references experimentally.
- Replay uses simulated repeated frames. Phase gradients are not interpreted as magnetic fields.

*AI assistance: code and text were drafted with Claude (Anthropic).*
License: MIT
