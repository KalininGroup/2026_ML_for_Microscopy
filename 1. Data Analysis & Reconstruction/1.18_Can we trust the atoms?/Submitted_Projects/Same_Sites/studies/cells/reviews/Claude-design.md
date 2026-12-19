**Claim.** A strict nearest-neighbour failure at a cell centre harms P only when it changes the four-corner shell.

**Measurement.** P = mean of corner slots 1–4 minus centre slot 5 (publisher's sign), as (x, y) = (column, row), y down, in pm (px × 15.625, × 31.25 for sm_7_0).

**Cases.** All 5,615 full cells in the 13 interiors, fixed denominator. U-Net raw read primary; filtered must agree in direction. Nothing is fitted. The held-out unit is the composition: average windows within it, weight the five equally, leave each out in turn.

**Algorithms.** NN4 uses the centre detection's four nearest detections. Indexed baseline: per window, bin four-nearest offset vectors into 90° sectors about their circular-mean orientation (angles mod 90°); sector medians give v1–v4. Take the detection nearest centre + v_k within 0.25|v_k|; an empty or reused slot returns no cell. Seal every P̂ before opening references.

**Coverage.** Classes: centre unassigned, shell failure (NN4 set differs from the four corner-assigned detections), flipped (shell intact, but the centre's nearest detection is not the one assigned to its nearest reference site), or pass. Report all counts per window, plus each algorithm's within-tolerance cells per 100 eligible.

**Metric.** Harm is |P̂ − P_ref| > 10 pm, a fifth of sm_0_0's implied 48 pm (my arithmetic). D is the NN4 harm rate of flipped cells minus that of pass cells. Both arms need the same five 2 px assignments, so matching favours neither.

**Threshold.** The claim survives if D ≤ 5 points overall and in every leave-one-out, and shell failures exceed pass by ≥ 30 points. D > 5 falsifies it. Under three active compositions with 20 flipped cells means insufficient.

**Negative control and veto.** A relaxed rule accepting any four of the five nearest must fail. In each pass cell, recompute P̂ with the fifth-nearest detection replacing the fourth. Under 90% harmed in any composition voids the test. A composition with pass harm above 50% is inactive (ceiling).

**Rival.** Flips need localization error comparable to the corner-distance gap, so flipped cells may be noisier. Report D by reference gap.

**Limits.** References were fitted on these images. Five groups give no useful interval. Reference assignment selects centres, so role classification is untested.

**I'd reconsider if** flipped cells are under 10% of all strict failures, or a 10% distance band matches indexing.

**Read.** Only the embedded packet. No files opened; no checks, code or citations verified.
