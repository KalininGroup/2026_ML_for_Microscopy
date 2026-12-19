**Hypothesis.** On single SrTiO3 frames, Gaussian smoothing does not raise the U-Net's usable 10 pm displacement yield by 3 points or more over raw.

**Split.** Reference: even frames 2–24. Test: odd frames 1–25, scored singly. Interleaving balances drift and beam damage. Sensitivity: reference 1–12, test 14–25.

**Alignment and reference.** Rigid shifts from cross-correlating each raw frame with its predecessor. Reject steps above 8 px, under half the nearest-column spacing (about 17.7 px if [001]), so registration cannot lock onto the wrong column. Average the aligned reference frames, fit Gaussian peaks, index a two-vector lattice. Centre is the dimmer sublattice, with no elemental claim. Keep cells whose five sites lie 32 px inside the common area. Freeze detectors, sigma, 2 px matching and the centre-minus-corner-mean vector from the cell study. Seal test detections before fitting the reference.

**Gates.** Hash, scale and frame axis confirmed. Common area at least 384 px square with at least 150 complete cells. Split-half reference displacements (frames 2, 6, … versus 4, 8, …) agree within 5 pm at the 90th percentile. Raw yield between 3% and 97%. Any failure means inconclusive.

**Metrics.** Per test frame, usable yield over all reference cells (exact five sites, error at most 10 pm), raw and filtered, then mean and range across 13 frames. Also missing and extra columns, 5 and 20 pm, and the starter. One acquisition, so no cell-level significance tests.

**Falsifier.** Filtered minus raw of +3 points or more, positive in at least 10 of 13 frames, same sign in the block split.

**Limits.** This measures repeatability against a frame average. Distortion shared by all frames stays invisible.

**Inspected:** only the text in this request. **Not verified:** file contents, hash, frame order, zone axis, prior registration, detector training overlap with SrTiO3, literature full texts.