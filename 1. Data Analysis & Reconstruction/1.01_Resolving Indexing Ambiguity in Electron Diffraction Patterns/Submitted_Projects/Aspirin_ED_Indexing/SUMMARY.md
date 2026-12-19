# Consistent indexing of aspirin serial PED frames from the cell metric and intensity consistency

## Problem
Aspirin is monoclinic (a = 11.429, b = 6.597, c = 11.395 A, beta = 95.75 deg). Because a and c are nearly equal, every frame can also be indexed with the axes exchanged. We searched all integer operators (entries -1, 0, 1; det +1) that keep every |g| within 0.5%. Besides the true symmetry (identity and the 2-fold about b) there is exactly one pseudo-operator class, (h,k,l) -> (l,-k,h), and it changes no |g| by more than 0.299%. The task: index every usable frame of 664 in one consistent setting from the metric alone, with no atoms and no space group, and return h,k,l with intensities.

## Idea and isomorphic source
Serial crystallography has the same indexing ambiguity. Brehm and Diederichs (2014) sorted snapshots into indexing modes by their mutual intensity correlations, without a reference. Gildea and Winter (2018) extended this to lattice pseudo-symmetry (DIALS cosym). With two settings the problem reduces to one sign per frame. Each frame gives a sparse vector d = y(hkl) - y(lkh) over swap mates (hkl <-> lkh), where y is a normalised amplitude. Frames in the same setting correlate positively and frames in opposite settings negatively, and the signs that maximise the summed correlation give consistent indexing. The method uses only the metric (which fixes the operator and the lattice point group 2/m), Friedel's law and the measured intensities. Relative to cosym, this entry adds: a detector scale that depends on beam position (1.55%, about five times the a/c difference), calibrated from the metric; an application to precession electron diffraction; and validation on simulated frames with known answers.

## Two findings on the metric itself
1. **The detector scale moves with the beam.** The per-frame scale correction grows with the direct-beam offset; its robust standard deviation, 1.55% (n=319 frames), is five times the 0.30% a/c difference. A cubic map in beam and spot position, fitted from the metric only, cuts it to 0.47% (n=321) (Fig. 1b).
2. **Even after this, the metric does not decide the setting.** On real frames the per-frame metric choice agrees with the intensity solution on 172 of 321 frames (54%). Pooled over all 321 frames, a profile of the a/c length ratio peaks at (a-c)/mean = 0.0%; the bootstrap gives -0.11 +- 0.18%, against the +-0.30% that separates the two labels (Fig. 3c). We therefore provide both global labels.

## Evidence
Terms. *Planted truth*: simulated frames with known orientation and setting. *Usable rule*: indexing score > 60 and at least 30 above the score with a wrong cell of equal volume. *Sealed check*: the comparison with the CIF, run only after the code and parameters were frozen (md5 recorded).

**Planted truth (before real data).** Spots from random fake molecules (never the CIF) were placed on 49 real blank frames with the measured distortion and passed through the same code. Across noise levels the intensity method put 93.9-98.5% of correctly indexed frames in the right setting; the per-frame metric choice got 55.9-60.8% (212-260 frames scored per run; Fig. 2a). With the usable rule: 99.6% vs 61.3% (noise sigma 0.6, n=240) and 94.4% vs 60.6% (sigma 2.0, n=198). With swap-symmetric intensities the method scores 51.5%, close to the 50% expected by chance. Frames indexed on a wrong lattice: 7-21 of 223-269 per 300-frame non-null run without the decoy margin, and 1-4 of 202-243 with the usable rule (null included).

**Real data, no CIF.** 321 of 664 frames pass the usable rule. A wrong cell of equal volume, used in place of the true one, passes the same rule on 59-71 frames.
- The swap-mate correlation CC(I(hkl), I(lkh)) falls from 0.81 (no resolution) and 0.78-0.89 (random settings, 5 draws) to 0.51 after resolution. The true 2-fold stays at 0.92 (Fig. 3a).
- Held-out test: we solve two random halves of the frames separately, then correlate their swap-mate differences. CC = 0.64 +- 0.04 (5 splits), against 0.16 +- 0.09 for the swap-symmetric simulation.
- A glide absence appears that was never used: h0l with l odd has mean normalised intensity 0.18 (n=112) vs 0.73 for h odd (n=110). Without resolution both are 0.44-0.46 (Fig. 3b).

**Sealed check (CIF, after freezing).** The kinematic electron |F|^2 from the CIF atoms correlates with the merged list at CC = 0.893 in setting A and 0.594 in setting B (n = 1,131 reflections measured at least twice). Per frame, the assignment agrees with the CIF-preferred setting on 96.9% of the 224 frames the CIF can decide (|delta CC| >= 0.2, of 321), and on 99.5% of 205 such frames with z > 3. The metric-only choice agrees on 51.8%. Setting A carries the published labelling. Permuting the reference 200 times gives CC -0.001 on average (max 0.18).

**Output.** 33,722 observations; 1,148 unique reflections in 2/m to 0.95 A; 99.8% complete; median multiplicity 19; HKLF4 and CSV.

## Limits
- Half-set CC1/2 cannot see the a/c assignment: resolved 0.81, unresolved 0.84, random settings 0.81. We report the swap-sensitive tests instead. For the same reason, choosing the frame rule among six by CC1/2 (logged) cannot favour the resolution, and the sealed check came after that choice.
- The held-out swap test is weak at high noise (simulation with sigma 2.0: 0.05).
- The merged CC to the CIF rises only from 0.862 (unresolved) to 0.893, because swap mates are partly correlated (0.51). The gain is in per-frame consistency.
- Our method does not decide the global label (A vs B). Setting A is the label the pooled metric weakly favoured (bootstrap 0.74), fixed before the CIF was opened. In simulation the pooled metric chose correctly in all 8 non-null data sets with at least 202 usable frames, but failed with 51 frames. A and B describe the same structure with a and c renamed, so the choice matters little for solution.
- Our list did not solve. Charge flipping in P1 (SHELXT is not installed here) gave single-peak maps from it, with map CC to the CIF density of 0.065-0.085 against a random-phase null of 0.105. The same code solves the same reflection set from exact CIF amplitudes (map CC 0.68 and 0.67). Through the E-normalised path used for our list, exact CIF intensities give only 0.25, and noisy copies with CC 0.93 and 0.81 give 0.26 and 0.11. Our list (CC 0.89) does worse than these copies, which points to structured errors (dynamical scattering, partiality) that we did not correct. A judge's structure solution is not assured.
- Twinning within a crystal was not tested. The simulation reproduces the metric baseline only roughly (56-61% vs 54% on real data). The 200 kV wavelength is assumed; datainfo.txt names the microscope but not the voltage.

## Sources
Brehm & Diederichs, Acta Cryst. D70 (2014) 101-109, doi:10.1107/S1399004713025431. Gildea & Winter, Acta Cryst. D74 (2018) 405-410, doi:10.1107/S2059798318002978. Reference structure (sealed check only): CCDC 2164673; Muthusamy & Karuppannan, CrystEngComm 25 (2023) 6611-6621, doi:10.1039/D3CE00611E.
