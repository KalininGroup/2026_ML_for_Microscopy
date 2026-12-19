Lock the signed-change primary after the repairs below.

## Codex's proposal

**Confounder.** Column overlap acts on both flag and reference. A contraction c is harmful exactly when the raw spacing's signed error (raw minus reference) is at most (c − 0.5)/2. Wei and Sm-BFO references are fits to the images, and overlap can pull a fit as smoothing pulls a centroid, so a reference a few tenths of a pixel short could reverse the sign.

**Rival.** Yes. Above 4 px the score equals min(c_a, c_b), the order of "peak score within that warning", so fields with ten or more warned pairs nearly tie, which defeats the claim. With fewer, that rival's unstated fill rule decides. Below 4 px the linear ramp lets confidence outrank D, and 292 of the 511 losses have a label distance of 2 to 3 px, so pure D can win.

**Bugs.** None found in `bottleneck` or `near_pairs`. In `external.py`:

- `origin` takes the larger contrast with no margin or half-pixel candidate.
- `np.unique(labels,axis=0)` matches exact float rows, so refitted copies of a shared corner would stop the run or become reference pairs.
- Coverage is only `len(inside)>=50`, and column pitch is unchecked.

**Repair.** Write and fixture the 1 px linker and harm scorer, which no file shown implements. Estimate the harm rate among contracted minus expanded spacings at one |change| threshold, with a minimum expanded count. State the fill rule for thresholded rivals.

**Refuse novelty and validation.** Datta et al. test Sm-BFO under corruption and how localization error changes nearest-neighbour spacing, and Geometry.md calls the D rule elementary. The Sm-BFO positions are fits from one composition library, and Wei is retrospective.

## Codex's objections

- 3 px: accepted. Only a turnover of at least 27 of 538 is certain.
- Proxy needed, review only: accepted. I withdraw "report the raw value".
- Equal-Gaussian limit as fixture only, credit rule, gates: accepted.
- Eligible pool: the inequality is right. If expansions are rare, the unsigned and random controls collapse onto the contracted set and nearly tie. Keep the unrestricted shortest control too, since the restricted one uses the second readout.
- Pooled hits per flag: I disagree. Heavy fields would set it, so make the equal-group mean primary.

I inspected the embedded files, `Writing.md` and the first 60 lines of `External/Datta.txt`. `study/base.py` was blocked by the directory restriction, so `dirs`, `group`, `lock` and the `SM_10_0_HAADF.h5` case mismatch are unchecked, as are the matcher, detector, HDF5 contents and outputs. I cannot see the effort setting and ran nothing.