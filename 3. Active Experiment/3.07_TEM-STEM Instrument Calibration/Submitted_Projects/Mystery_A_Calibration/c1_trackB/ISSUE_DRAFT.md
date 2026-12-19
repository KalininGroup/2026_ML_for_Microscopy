# Draft TEM-view issue ("Twin vs. reality discrepancy" template). Not posted; for the user to review and post.

**Title:** Diffraction mode: no double diffraction, high-order intensities 50-280x too weak, no diffuse background (real Si [011], 300 kV)

**Instrument / data:** FEI Titan, 300 kV, Schottky FEG, SAED, nominal camera length 478 mm, Ceta (binned 8x, 512 px), Si single crystal on [011]. 2 frames, 52.6 ms. Fitted profile: camLCal 1.0196 +- 0.0007, ellip 0.0150 +- 0.0012, ellipAng 46.0 +- 1.4 deg (spot-position fit, 62 spots, 0.19 px RMS).

**Twin settings:** `tem.set(mode="diff", specimen="si", kV=300, camera_length_mm=478, zone_axis=[0,1,1], dose=1e6)` with the fitted profile (TEM-view commit pinned in the hackathon kit).

**Discrepancies (all reproducible with `python c1_trackB/compare.py`):**
1. Kinematically forbidden 002-type spots (002, 222, 442, 600, 622) carry 28 % of the indexed intensity in the real pattern (16 of 62 spots); the twin shows none. In [011] these are reached by double diffraction (e.g. 111 + 1-11), present in any crystal of realistic thickness.
2. Per-family intensity (share of the indexed total) agrees in rank (Spearman 0.98, 13 families), but real/twin = 0.55 (111), 3.3 (440), 46-279 (533, 444, 711, 551; g > 1.2 1/A).
3. Background between spots relative to the 111 peak: real 2.4 % (g 0.33 1/A) to 0.2 % (1.5 1/A); twin 1e-4 to 1e-10.
4. Spot rms radius: real 0.011 1/A; twin sub-pixel.

**Why (my interpretation):** the diffraction pattern is computed kinematically per reflection (two-beam excitation-error factor), so it cannot create intensity at zero-structure-factor positions or redistribute intensity to high orders as multiple scattering does; inelastic and thermal diffuse scattering are not modelled. The electron scattering factor is also low at high s (separate finding, `c4_audit/findings.md` F1).

**Suggested fix:** for `mode="diff"` on crystals, an optional multislice/Bloch-wave pattern (or at least a second-order term coupling pairs of strong beams), a thickness-dependent diffuse background (TDS + plasmon), and a detector point-spread option.

**Also:** camLCal is modelled as one instrument constant, but a MnTe pattern taken 5 min later at the same nominal L needs camLCal about 1.004 instead of 1.0196 (specimen height / objective excitation, or a non-bulk lattice). The twin cannot simulate MnTe at all.
