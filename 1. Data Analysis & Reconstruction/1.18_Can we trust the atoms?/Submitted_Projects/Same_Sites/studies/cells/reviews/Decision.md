# Decisions before testing

Both proposals ask about a relative shift between a central site and the mean of four surrounding sites. The provider's five-slot tables make the identity check independent of the order of the four distances. The reference itself is fitted to the same image. All results test agreement with that reference.

## What we kept

I retained the original queue ranking as the primary experiment. I added Claude's stronger directional baseline and separate contrast between a change of nearest site and a broken set of four. All five-site proposals and raw features are sealed before evaluating assignments. I rejected the initial claim that only a wrong corner set can cause a bad displacement. Moving only the centre by 0.8 pixel changes the displacement by 12.5 pm at the finer scale. A constructed check shows this without changing the set.

Our vector is the negative of Pxy in the source coordinates. The sign check was exact in all files. The 10 pm threshold is a design choice. Claude's 48 pm estimate does not calibrate that threshold.

## Calibration changed the comparison

Claude flagged a plausible bias. A template learned from offsets in both directions could reject the most displaced units. I used the registration-only field and known artificial shifts to test the concern. The original pooled template at a quarter of the offset length recovered 35 of 354 complete calibration units from the fitted points. Symmetrizing opposite direction vectors recovered 339 at the same radius. Radii of 40% and 50% recovered all 354. Both also recovered every ideal test cell at shifts up to six pixels, while 25% failed at five and six. I chose the smaller of the two radii that passed all these checks. This is a geometry calibration using fitted points. It does not report performance on detector output and it does not prove that the two-mode explanation was the cause.

## Review scope

Both completed reviews requested Claude Fable 5.2 at xhigh through the verified personal API profile. The CLI confirmed the returned model and did not echo the reasoning level. A previous attempt ended during a workspace refresh with no usable answer and was not counted as a review. The successful independent pass received the calibration metadata and the same earlier records via a common inventory. Both Claude responses used the embedded evidence and did not open additional files. Claude did not inspect the binary files, execute tests or check the final results. Codex inspected the HDF5 tables, implemented the experiments and ran the checks.
