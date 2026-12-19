Method trusted: parallax (tilt-corrected bright field), with the unmirrored convention (mirror False). It agrees between the two recordings to within 1 nm.

Valid measurements:
- ring_segments: not valid. At about 5 counts per pixel the segment spectra show no Thon rings, only a diffuse central blob. The four corner tiles show streaks, probably from the edge of the bright-field disc, not rings. Nothing can be fitted.
- probe_shift: only partly valid. It gives C1 of about 70–75 nm, which roughly agrees with parallax. The higher orders vary between blocks by more than their size: A2 6–97 nm, B2 3–49 nm, C3 -1.8 to +0.4 µm. Its detected disc radius also changes between recordings (60.4 vs 57.3 mrad), while parallax gives 97.6 px for both. So it only bounds C1.
- parallax: valid. The full field and four quadrants agree, and the two recordings agree closely.

Mirror choice: unmirrored is the physical one. The two conventions fit equally well; mirroring just swaps round defocus for two-fold astigmatism of the same size (about 66 nm). The probe was deliberately defocused on a corrected instrument, so the result should be a large C1 with little A1, not 66 nm of A1 at zero defocus. The fitted detector rotation also supports this:
- Unmirrored: about 87.4° in both probe_shift recordings and about 267.1–267.8° in both parallax recordings, i.e. 87° plus a 180° flip, which is likely just a sign-convention difference between the methods.
- Mirrored: 21°, 170° and 40°, which disagree.

Aberrations (parallax, unmirrored; full-field value from both recordings, ± from the quadrant spread):
- C1 = 65.6 ± 1.5 nm. Quadrants q00/q01/q10 give 65–68 nm; quadrant q11 gives 57–59 nm.
- A1 = 0.7 ± 1 nm, angle about 150–170°. q11 gives up to 3–5 nm.
- B2 = 1 ± 1.5 nm. Its angle is random, so it is consistent with zero (under 3 nm).
- A2 = 0.4 ± 2 nm. Consistent with zero (under 4 nm).
- C3 = 0.17 ± 0.15 µm. Quadrants range from 0.02 to 0.53 µm.
- Probe_shift cross-check: C1 = 70–75 ± 6 nm. Its other orders are not usable.

Specimen:
- Quadrant q11 has about 8 nm less defocus (57–59 vs 66 nm) and a small extra A1, the same in both recordings, so it comes from the specimen, not noise. It likely means a height step or tilt (about 8 nm) or local contamination in that part of the field. Its weaker image match (0.26–0.33) fits a more strongly scattering area there.
- Zero-loss filtering raises the image match (median 0.32 to 0.40) and lowers the fit residuals. This means a noticeable share of the signal is inelastically scattered, so the carbon is not negligibly thin. Use zero-loss data for best precision.