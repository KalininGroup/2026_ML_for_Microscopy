# Prior art for exp37-41 (searched Dec 15, three web searches, snippets only, papers not read in full)

**Established, cite, don't claim:**
- Tilt-corrected bright field / parallax: bright-field images from each detector pixel, shifts undone and summed; the shift field fitted with an aberration function gives the probe aberrations. py4DSTEM's parallax reconstruction does it. Nature Methods 2025 (tcBF cryo-STEM, s41592-025-02834-9); Ma, Muller, Zeltmann, "Using aberrations to improve dose-efficient tilt-corrected 4D-STEM imaging", arXiv 2510.01493 / M&M 2026; Ma, "Information in 4D-STEM", arXiv 2507.21034; automated session workflow running tcBF per dataset, arXiv 2608.13752.
- Partial coherence envelopes for tcBF (source size, detector pixel size; peak coherence drops 20% at beta/alpha = 0.25): Ma et al. above, Nellist and Rodenburg.
- Ronchigram aberration measurement with partial coherence in the local CTF: Lupini et al., ORNL (osti 983558). Source size from Ronchigrams: Monash conference abstract.
- Scan-to-detector calibration from a defocused 4D-STEM dataset with a digital twin: arXiv 2403.08538. Scan rotation/scale as a linear map of probe positions absorbed in ptychography fits: arXiv 2611.24776. Orthogonal scan pairs for slow-scan distortion: Ophus et al. 2016.

**Not found (what we can say is ours, phrased as "we found no prior"):**
- A head-to-head of Ronchigram-based autoalignment and scan-based (parallax) alignment as a function of source size, from raw random states. Ours: Ronchigram methods fail between 0.5 and 1 A source sd, the scan pipeline holds to 5 A (12/12), fails at 10 A.
- Calibrating the scan map inside the alignment loop from the difference of two parallax fits at a known corrector defocus step (cancels the unknown aberrations, leaves the scan map). Closest: the defocus-method scan calibration (2403.08538), which calibrates rotation and scale from one defocused dataset assuming known optics.

Framing: "an established 4D-STEM measurement, made into a closed alignment loop and stress-tested against the realistic-gun failure that breaks Ronchigram methods."
