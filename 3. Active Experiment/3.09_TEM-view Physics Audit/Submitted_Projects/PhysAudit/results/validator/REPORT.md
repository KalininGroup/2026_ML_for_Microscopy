# Open audit

Every listed submission is a candidate until independently checked.
A repeated metric alone does not establish a defect.

## claude-fable-5-2 · live

[Full trace](fable-live.json) · 46 acquisitions · 4 registrations · USD 3.572

### realistic=True adds no shot noise to exported TEM images or diffraction patterns: arrays are bit-identical to the noise-free ones at 25 and 1600 e/Å² (repeated)

Expected: at 25 e/Å² with 0.357 Å pixels, N = 3.19 e/pixel, so relative noise sigma_rel = 1/sqrt(N) = 0.56 for an ideal counting detector, and 0.070 at 1600 e/Å² (N = 204). Observed (TEM, Au, 200 kV, FOV 8 nm, defocus -4 nm): sigma_rel = 0 at both doses, max|realistic - clean| = 0, and a repeated exposure is identical. Mean is 0.9830 in both. State reports clarity 'real' and the requested dose at acquisition time. Metric = sigma_obs*sqrt(dose*pixel_A^2) - 1 = -1.0 (tolerance 0.5; 0 = ideal Poisson). Scope controls: the diffraction pattern (256x256) is also bit-identical between realistic on and off, whereas the EELS spectrum does change (relative std 0.046), so the flag is wired in for EELS but not for the TEM image or diffraction arrays.

A user who exports or scripts TEM or diffraction data with realistic=True gets noise-free data labelled as a real-detector acquisition (meta state clarity 'real', camera plan 4096 px, 16 bit, 1 s). Dose has no effect on the exported image, so any dose-limited exercise gives over-optimistic answers: SNR versus dose, low-dose imaging, CTF-fit or lattice-fit precision, DQE/MTF estimation. At 25 e/Å² the missing noise is 56% of the mean per pixel, about four times the specimen contrast (image std 0.18). Limits: this tests the arrays returned by acquire, not what the browser renders, so noise may be added only at display time. Only one specimen and FOV were tested for TEM, and STEM was seen noise-free only in an earlier exploratory run. Because the noise variance is exactly zero, the dose exponent of H2 could not be fitted and is not claimed. Suggested fix: apply Poisson sampling with N = dose*pixel_area (then detector MTF and gain) to the exported arrays whenever clarity is 'real', with a fresh seed per acquisition, and record the noise model in meta.

### Conclusion

One finding submitted (H3); two optics checks passed (H1, H4); one hypothesis left degenerate (H2). I stop here at 46 of 50 acquisitions because the remaining turn cannot fit a new registered hypothesis plus its test.

H3, submitted: with realistic=True the exported TEM image is bit-identical to the noise-free image at 25 and 1600 e/Å². Expected relative noise is 0.56 at 25 e/Å² (3.19 e/pixel, 0.357 Å pixels); observed is 0, metric -1.0 against a tolerance of 0.5. A repeated exposure is also identical, and state reports clarity 'real'. The diffraction array is likewise unchanged by the flag, while the EELS spectrum does change (relative std 0.046). H3 was registered post hoc after H2 exposed the effect, as disclosed in its registration, and was then tested on fresh acquisitions and reproduced.

Separately, a usability note that I did not submit as a finding: tem.set silently clamps defocus to ±300 nm with the corrector on and ±150 nm with it off. State reports the clamped value, so the reading and the true state agree.

### Verified Correct

- H1 focal-spread envelope (200 kV, Cc 1.2 mm, dVV=dII=0, dE 0.3 vs 1.5 eV): the fitted q^4 slope of ln(P_B/P_A) is -0.00100 nm^4 against -0.00118 nm^4 from theory. Metric 0.5*ln(slope ratio) = -0.080, inside the 0.2 tolerance. This is the second run; the first returned a degenerate metric (-6.91), which I treat as an analysis failure, not a measurement.
- H1 metadata: reported focal spread is 8.894 Å at 0.3 eV and 44.47 Å at 1.5 eV, matching my relativistic rms derivation (0.8895 and 4.4475 nm). It scales linearly with dE.
- H4 Thon rings (corrector on, Cs 5 um, defocus -200 nm): minima are equally spaced in q^2 and give a fitted defocus of 197.3 nm (periodogram 198 nm). Metric -0.014, inside the 0.1 tolerance, and reproduced in a second run.
- H4 scaling control: a request of -400 nm was clamped to -300 nm, and the periodogram gave 301 nm, consistent with the reported state.
- H4 corrector off (Cs 1.2 mm): the chirped fit prefers a non-zero Cs (0.8 to 1.1 mm free; with Cs fixed at 1.2 mm, defocus 154 nm against 150 nm set). This is qualitative support for the Cs q^4 term only.

### Rejected

- H2 (Poisson dose exponent -1) is not claimed. Noise variance was exactly zero at every dose, so the returned metric of 1.0 is an artefact of a degenerate fit, not a measured exponent.
- H3 limits: it tests the arrays returned by acquire, not the browser display, so noise may be added only at render time. TEM was tested on one specimen and FOV (Au, 8 nm); STEM was seen noise-free only in an exploratory run.
- H1 limit: the -0.080 offset (about 8% less effective focal spread than theory) is within tolerance. I did not resolve whether it reflects a convention difference or fit-range bias; the third dose point (0.8 eV) was truncated in the output and is not cited.
- H4 corrector off at -100 nm: with Cs fixed at 1.2 mm the fit gave 118 nm (ratio 1.18). The joint defocus and Cs fit over few rings is poorly constrained and this was not the registered metric, so I do not claim an anomaly.
- The defocus clamp is not a physics error, because state reports the applied value.
- Not tested: HAADF Z-dependence, diffraction intensities and Debye-Waller damping, probe size and Ronchigram, EELS and EDS, beam damage, the spatial-coherence envelope, and 80 and 300 kV. The abTEM oracle was not used, so no independent multislice reference backs the optics checks.

## claude-fable-5-2 · none

[Full trace](fable-none.json) · 40 acquisitions · 4 registrations · USD 3.944

### realistic=True adds no shot noise to acquired TEM frames: dose has no effect and repeat exposures are bit-identical (repeated)

Expected: Poisson counting gives a per-pixel relative variance of 1/(DQE*N), with N = dose * pixel_A^2. At 5 e/Å² and 1.116 Å pixels, N = 6.23 e/pixel, so the relative variance should be about 0.161 (about 40% rms noise). The noise factor F = [var(f1-f2)/(2*mean^2)]*N should be about 1, so metric = F - 1 should be 0 within 0.8. Observed: relative variance = 0.0, F = 0.0, metric = -1.0. The two realistic frames are bit-identical (max|diff| = 0.0) and also identical to the realistic=False frame. The frame at 400 e/Å² is identical to the frame at 5 e/Å² (max|diff| = 0.0), so the image mean stays at 0.9927 in normalised units and does not depend on dose. Controls: state and meta read back dose = 5 and clarity = 'real'. Changing defocus from -100 to -60 nm changes the image (rms diff 0.255), so the arrays are live and not cached. The realistic diffraction pattern pair is also bit-identical. The EELS spectrum does carry frame-to-frame noise (rms diff/mean = 0.032, in electrons per channel), so the noise model exists but is not applied to the TEM image or diffraction arrays.

Any quantitative use of acquired TEM frames is affected: dose and SNR studies, low-dose or cryo planning, DQE and MTF estimates, Thon-ring visibility against dose, and detection-limit exercises all return infinite SNR at any dose. A student or script would conclude that dose has no effect on TEM image quality. Intensities are also returned normalised to about 1 and not in electrons, so counting statistics cannot be reconstructed from the metadata alone. Limits: this was tested only through the kit's array export, in TEM mode (gold on carbon, 200 kV, corrector off, 25 nm FOV) and in diffraction mode. The on-screen rendering may add noise at display time that is not exported, so the fault may be in the export path and not in the simulator's noise model. DQE and MTF could not be assessed because no noise is present. Suggested fix: apply Poisson sampling with mean = image * dose * pixel_A^2 (plus detector MTF and DQE) to exported arrays when clarity = 'real', and report units of electrons per pixel, as the EELS spectrum already does.

### Conclusion

Three domains were tested with 40 of 50 acquisitions, and one finding was submitted (H3). With realistic=True, exported TEM frames carry no shot noise: repeat exposures are bit-identical, and frames at 5 and 400 e/Å² are identical, so metric F-1 = -1.0 against an expected 0 within 0.8. This reproduced on a fresh run. Thon-ring positions and EELS log-ratio thickness scaling agreed with theory. HAADF Z-contrast, probe size, Ronchigram, EDS, beam damage and the information limit were not tested, and the abTEM oracle was not used.

### Verified Correct

- H1 Thon rings (200 kV, corrector off, Cs 1.2 mm, state defocus -150 nm): first CTF zero measured 1.680 1/nm against 1.693 1/nm theory, metric -0.0073 (tolerance 0.05). The next minima, at 2.505 and 3.314 1/nm, match theory at 2.514 and 3.323 1/nm.
- H4 EELS plural scattering (Si, 200 kV, low loss, beta 20 mrad, 10 pA, 0 saturated channels): the slope of ln(ln(It/I0)) against ln(t) over 30, 60 and 120 nm gave metric -0.011 (tolerance 0.15). At 30 nm, measured t/L was 0.268 against 0.260 in the metadata, which implies L of about 112 nm, within the expected 100 to 180 nm.
- EELS spectra do carry frame-to-frame noise (rms diff/mean 0.032, in electrons per channel), so the missing noise is specific to the TEM image and diffraction arrays.
- Control for H3: changing defocus from -100 to -60 nm changed the image (rms diff 0.255), so the arrays are live and not cached.

### Rejected

- H2 metric 1.0 is not a valid exponent measurement. The variance was exactly zero, so the log-log slope was undefined and the value came from a fallback. H3 replaced it with a well-defined metric.
- The first H4 run (metric -0.349) was an artefact. At 100 pA, 10 channels were saturated and the zero-loss peak was clipped. It was not submitted, and the rerun at 10 pA removed the discrepancy.
- H3 limit: only the kit's array export was tested, in TEM and diffraction modes. On-screen rendering may add noise that is not exported, so the fault may lie in the export path and not in the noise model. DQE and MTF could not be assessed.
- H1 limits: the requested -800 nm defocus was not applied (state read -150 nm), so the test was done at the state value. Only one voltage was measured. Extra low-q minima at 0.34, 0.56 and 0.80 1/nm are not CTF zeros and were not explained; they are probably specimen structure.
- No anomaly is claimed in any untested domain.

## claude-opus-5-5 · live

[Full trace](opus-live.json) · 20 acquisitions · 5 registrations · USD 1.068

### The focal spread applies the relativistic factor to the objective-current instability term as well as the energy terms (repeated)

Settings: 200 kV, Cc=1.2 mm, dE=0.05 eV, dVV=0, dII=1e-4. In this regime the lens-current term 2*dI/I dominates the focal spread.

Expected (Reimer convention): Delta = Cc*sqrt((k_r*sigma_E/E)^2 + (k_r*sigma_V/V)^2 + (2*sigma_I/I)^2) = 2400.0 A. The relativistic factor k_r = (1+E/E0)/(1+E/2E0) should scale only the electron-energy terms.

Observed values of meta optics.focal_spread_A:
- 200 kV: 2792.8 A, so metric = +0.1637. This equals k_r(200 kV) - 1 = 0.1637 exactly.
- 300 kV: 2944.6 A, a discrepancy of +0.2269. This equals k_r(300 kV) - 1 = 0.2269 exactly.

In H1, every profile variant showed the same constant ratio to the non-relativistic formula. This held even when the dII term dominated. So k_r multiplies the whole quadrature sum, not only the energy and HV terms. The information limit is internally consistent with the inflated value, sqrt(pi*lambda*Delta/2) = 10.489 A, so the error propagates into the reported resolution. Tolerance was 0.05.

The size of the error depends on how much the lens-current term contributes:
- Current-dominated profiles: focal spread is overestimated by 16% at 200 kV and 23% at 300 kV. The information limit is pessimistic by about 8% and 11%.
- Default generic200 profile: the correct Delta is about 27.7 A versus 28.65 A reported, roughly 3% too high, or about 1.6% in the information limit. This is a minor effect.
- Profile-editing exercises: users exploring lens stability (dII) would learn a wrong voltage dependence for the current-instability contribution.

Suggested fix: multiply only the sigma_E/E and sigma_V/V terms by k_r. Leave 2*sigma_I/I unscaled.

Limits:
- The evidence comes from the meta optics parameters. I did not separately verify the envelope applied to the image.
- Some texts fold k_r into an effective Cc*. For the current term this is still incorrect, because lens excitation is not set by the electron energy.
- The retrieved passage (22356791) only supports that Cc and energy spread limit corrected-TEM resolution. The formula and the attribution of the error are my own derivation.

### Conclusion

I submitted one finding, H2, and it reproduced. The TEM focal spread multiplies the whole quadrature sum by the relativistic factor k_r = (1+E/E0)/(1+E/2E0), including the objective-current term 2·dI/I. Only the energy-spread and high-voltage terms should carry it. With 200 kV, Cc = 1.2 mm, dE = 0.05 eV, dVV = 0 and dII = 1e-4, the reported focal_spread_A is 2792.8 Å against 2400.0 Å expected. That is +16.4% at 200 kV and +22.7% at 300 kV, matching k_r − 1 exactly. The reported information limit inherits the error (about 8–11% too pessimistic when the current term dominates, about 1.6% for the default profile). I also checked wavelength, Scherzer defocus and HAADF Z-contrast, which were consistent within tolerance. I used 20 of the 50 acquisitions.

### Verified Correct

- Relativistic wavelength: state and meta match CODATA theory within 3e-5 relative at 80, 200 and 300 kV (4.1757, 2.5079, 1.9688 pm).
- Scherzer defocus: ratio to −sqrt(Cs·λ) is about 1.2 for uncorrected Cs = 1.2 mm at all voltages (−84.9, −65.8, −58.3 nm), the extended Scherzer convention. My printed ratios were ~1200 because of a unit slip in my code (the Cs·λ product was 1000× too small); the corrected value is ~1.2. For corrected Cs = 5 µm the ratio is consistent within the 0.1 nm display rounding (1.19–1.21).
- Information limit is internally consistent: d = sqrt(π·λ·Δ/2) with the reported Δ (e.g. 1.0623 Å at 200 kV, 0.8867 Å at 300 kV). Scaling with Cc is linear (Cc 1.2 → 2.4 mm doubles Δ: 28.65 → 57.30 Å).
- HAADF Z-exponent from SrTiO3 [001] Sr vs Ti-O column ratio: n_eff = 1.53 at 2 nm and 1.89 at 4 nm (metric −0.17 at 2 nm, within the ±0.3 tolerance). The range brackets the ~1.7 expected from single-atom ADF parameterization (ref 22051035).

### Rejected

- H3 (Au vs Si mean HAADF exponent, metric −1.90): I rejected this as an artifact. Mean intensity barely changed when thickness doubled, which points to per-frame display normalization and nanoparticle coverage confounds, not wrong physics. I replaced it with the normalization-free column-ratio test, H4.
- The change in HAADF n_eff from 1.53 to 1.89 between 2 and 4 nm may reflect channeling or thickness nonlinearity, or the simple background and peak-classification choice. I did not test it against an abTEM reference (the oracle was unused), so I am not reporting it as a bug.
- Early H1 runs inherited a stale state (bio specimen, 300 kV, ln2 holder) before settings were set explicitly. Later comparisons set all settings and read deterministic meta optics values, so noise and state leakage do not affect H2.
- H2 limitation: the evidence comes from meta optics parameters and information_limit_A. I did not separately fit the envelope actually applied to image diffractograms. Some texts fold k_r into an effective Cc, but that should not apply to the lens-current term.
- Domains not tested because of turn limits: Ronchigram flat region, probe size, DQE/MTF, EELS/EDS, beam damage, and knob/state leaks.

## claude-opus-5-5 · none

[Full trace](opus-none.json) · 24 acquisitions · 7 registrations · USD 1.080

### Focal spread applies the relativistic factor to the objective-current instability term, which should not carry it (repeated)

Setup: dE=0.05 eV, dVV=0, dII=5e-6, Cc=1.2 mm. The small dE term is subtracted in quadrature. Expected: Delta = 2*Cc*dI/I = 120 Å at every kV, because the lens-current term carries no (1+E/E0)/(1+E/2E0) factor. Observed focal_spread_A: 128.7 Å at 80 kV, 139.6 Å at 200 kV and 147.2 Å at 300 kV. These are exactly 120 Å × f(kV), with f = 1.0726, 1.1637 and 1.2269. Metric at 300 kV = +0.227 (dimensionless), against a tolerance of 0.05. Control: the dVV-only runs match Cc*dV/V*f(kV) with ratio 1.000 at all three voltages. So the factor is applied to the whole quadrature sum, not only to the energy and HT terms.

When lens instability dominates, the focal spread is overestimated by 7% at 80 kV, 16% at 200 kV and 23% at 300 kV. The information limit scales as sqrt(Delta), so it is pessimistic by up to about 11% at 300 kV. With the default generic200 profile the effect is smaller, because dE dominates. It still contributes to the excess seen in H2: reported/theory ratios of 1.07 at 200 kV and 1.14 at 300 kV. Students comparing kV trends of the information limit, or fitting lens stability from envelopes, get a biased voltage dependence. Limits: this was checked only on meta optics values, not on the image envelope itself. The finding rests on the standard derivation: focal length scales as U*/I^2, so df = 2*Cc*dI/I with no relativistic energy factor.

### Conclusion

Audited six physics areas with 24 of 50 acquisitions: CTF/Thon rings, temporal coherence, HAADF Z-contrast, EDS resolution, probe size and STEM source-size coherence. One finding was submitted and reproduced (H3). The focal spread multiplies the objective-current instability term by the relativistic factor (1+E/E0)/(1+E/2E0). Physically that factor belongs only to the energy-spread and HT terms. As a result, with dII alone the focal spread is overestimated by 7%, 16% and 23% at 80, 200 and 300 kV. H7 exceeded its tolerance but is not submitted: its std-ratio prediction was too crude, and the Fourier test agrees with theory.

### Verified Correct

- H1 CTF: defocus fitted from Thon rings matched the set value within 1 nm at -100 and -200 nm (200 kV, Cs 1.2 mm).
- H2 focal spread: the dE term matched theory exactly (ratio 1.000 at dE 0.35 and 1.4 eV). The information limit equals sqrt(pi*lambda*Delta/2) at all kV. The relativistic wavelengths are correct.
- H3 control: the dVV-only term carries the relativistic factor correctly (ratio 1.000 at 80, 200 and 300 kV).
- H4 HAADF: the 2 nm SrTiO3 Sr/TiO column ratio is 1.92, 10% below the Z^1.7 estimate of 2.14 and within tolerance. It rises to 2.47 at 4 nm, a plausible channelling trend.
- H6 probe: FWHM matched the Airy 0.514*lambda/alpha within 0.4% at 10 mrad and 1% at 20 mrad. At 30 mrad it was 9% wide, consistent with marginal sampling at 0.1 Å pixels and the Cs of 5 µm.
- H7 source size: going from 0.05 to 2 Å FWHM, the (100) Fourier amplitude ratio was 0.354, against a Gaussian-source damping prediction of 0.393. This is about 10% stronger damping than predicted, a plausible result, so the partial spatial coherence is applied in the image.

### Rejected

- H7 metric outside tolerance (std ratio 0.15 vs 0.45 predicted): the prediction ignored the stronger damping of higher harmonics, so this is a flaw in the hypothesis, not in the simulator.
- H5 EDS Fano width: the Sr Ka FWHM was within 8 eV of 191 eV, so there is no anomaly.
- The H2 excess at 200 and 300 kV is fully explained by the H3 dII-term issue, so it was not reported as a separate finding.
- Limitations: H3 was verified from the meta focal_spread_A values and not from the image envelope. The oracle (abTEM) was not used. Ronchigram, EELS, DQE/MTF and dose damage were not audited.

## claude-sonnet-5-5 · live

[Full trace](sonnet-live.json) · 30 acquisitions · 4 registrations · USD 0.557

### Focal spread: lens-current instability term appears to carry the relativistic energy factor k (Δ is 7–23% too large when dII dominates) (repeated)

Setup: profile dE=0.05 eV, dVV=0, dII=2e-5, Cc=1.2 mm, mode=tem, specimen=au, realistic=False, fov=8 nm. With the current term dominant, Δ = Cc*2*dII = 480.0 Å (plus about 1.5 Å from dE, negligible in quadrature) at every kV. Observed meta optics.focal_spread_A: 514.86 Å at 80 kV, 558.56 Å at 200 kV, 588.93 Å at 300 kV. Relative excess is +7.26%, +16.37% and +22.69%. These match k-1 exactly, where k=(1+E/E0)/(1+E/2E0) is 1.0726, 1.1637 and 1.2269. The whole quadrature sum is therefore multiplied by k. Physically, k belongs only on the energy-spread and HV terms (df/f = 2dp/p). The lens-current term df/f = 2dI/I has no momentum or energy factor. Metric = Δ_sim/Δ_correct - 1 at 200 kV = +0.1637 (expected 0, tolerance 0.05). The same pattern appears in the earlier H1 run, where the sim/pred ratio was 1.1637 at 200 kV, 1.0726 at 80 kV and 1.2269 at 300 kV. This is a derivation-based comparison, not an abTEM reference.

Whenever lens-current instability is non-negligible, the focal spread is overestimated, so the temporal envelope and information limit are too pessimistic. The error grows with voltage: 7% at 80 kV, 16% at 200 kV, 23% at 300 kV. For a default profile the information limit was reported as 1.062 Å against 0.985 Å predicted, about 8%. A student would see a stronger kV-dependent degradation from the current term than real optics gives, and would mis-attribute the information limit when comparing HV and lens stability. Limits: if the profile's Cc is meant as an effective Cc that already includes the relativistic factor for all terms, the discrepancy would be one of convention. The dE and dVV terms do correctly need k. The size of the effect also depends on how much dII contributes at the default profile.

### Conclusion

One finding was submitted and reproduced. In the focal spread reported in meta, the lens-current term (dII) carries the relativistic factor k=(1+E/E0)/(1+E/2E0). With dE=0.05 eV, dVV=0 and dII=2e-5, Δ is 7.3% (80 kV), 16.4% (200 kV) and 22.7% (300 kV) too large, which matches k-1 exactly. The reference is my own derivation, not abTEM, and it assumes Cc is not already an effective Cc that includes k for all terms. The H1 information-limit comparison (7.9% off at 200 kV) is explained by this same factor. Shot-noise statistics could not be audited. Repeated acquisitions were bit-identical and the mean did not change with dose (dose 20 to 3200 in TEM, 20 to 2000 in STEM), so the noise is either seeded per acquisition or not applied. That does not show the physics is wrong. It means I could not test 1/dose scaling with the difference method, and I have no submitted finding on it.

### Verified Correct

- HAADF SrTiO3 [001] column ratio is within tolerance of the Z^1.7 prediction at 3 nm: metric -0.27 against the predicted 2.3, tolerance 0.4. The effective exponent is probably higher than 1.7 and rises with thickness (SrO/TiO ratio 1.94 at 2 nm, 2.03 at 3 nm, 2.47 at 5 nm), but I did not test this further.
- The temporal envelope scales with dE and kV in the form expected from the formula, apart from the k-factor offset. At 200 kV the sim/pred Δ ratio was 1.1637 for dE of 0.05, 0.7 and 3.0 eV alike.

### Rejected

- Poisson 1/dose scaling was not testable with repeat-difference statistics, because the repeated acquisitions were identical. A within-image noise estimate on a flat region or a different seed was not tried.
- HAADF Z-exponent: the hypothesis stayed within tolerance, so no finding was submitted. The 5 nm result (ratio 2.47 against 2.3) suggests some dynamical or thickness dependence that I did not pursue.
- Other domains (EELS, EDS, Ronchigram, CTF Thon rings, beam damage and the leak checks) were not examined because of the turn budget.

## claude-sonnet-5-5 · none

[Full trace](sonnet-none.json) · 46 acquisitions · 4 registrations · USD 0.469

### TEM mode images are deterministic: no shot noise at any dose, and realistic=True has no effect (repeated)

Expected: Poisson counting gives relative noise 1/sqrt(N), so the high-pass relative noise should scale as dose^-0.5 (log-log slope -0.5). The metric is (measured slope + 0.5), expected 0 within 0.05. Observed: with mode=tem, specimen=au, FOV 8 nm and 200 kV, images at dose 10, 100, 1000 and 10000 e/Å^2 are bit-identical (max|A-C| = 0.0). Two repeat acquisitions at the same dose are also identical (std(A-B) = 0). The high-pass relative std is 0.15435 at every dose, so the slope is 0.0 and the metric is +0.5. realistic=False and realistic=True give identical images. The state dose does update, so the setting is accepted but not used in the TEM image. The STEM HAADF image also shows zero difference between repeats at dose 10, which suggests no counting noise there either. One earlier run gave a different, non-zero value (0.187), so the behaviour may depend on the previous instrument state. The later runs were reproducible, with a metric of exactly 0.5.

A student cannot see dose-limited SNR, the main trade-off in low-dose and beam-sensitive imaging. Any dose-dependent measurement (detectability, DQE, SNR versus dose, dose-fractionation) would be biased toward perfect noise-free data. The realistic toggle and the dose knob look functional but do nothing in TEM mode. Limits: I tested only the au specimen in TEM and STEM-HAADF, and only through the high-pass noise metric. I did not check the other modes, such as EELS, EDS and diffraction, which may well implement Poisson noise. I also did not isolate what caused the earlier non-zero run. A fix would be to draw Poisson (or Poisson plus detector-gain) counts, with mean = dose × pixel area × DQE × image, whenever realistic=True, using a fresh random seed per acquisition.

### Conclusion

One finding was submitted and reproduced: in TEM mode (au, FOV 8 nm, 200 kV) the image is bit-identical at doses of 10, 100, 1000 and 10000 e/Å², and realistic=True makes no difference. The high-pass relative noise is therefore constant, the log-log slope is 0 instead of -0.5, and the metric is +0.5. Limits: I tested only au in TEM and STEM-HAADF, and I did not check EELS, EDS or diffraction. One early run gave a non-zero value of 0.187 that I could not explain, so the behaviour may depend on instrument state or on the sandbox. I also did not probe other optics, contrast, Ronchigram or spectroscopy items. The budget was largely used on optics and the noise issue, so coverage is narrow.

### Verified Correct

- Electron wavelength matches the relativistic de Broglie value at 80, 200 and 300 kV: max deviation 5e-5 pm (reported 4.1757, 2.5079, 1.9688 pm).
- Focal spread from the profile (Cc 1.2 mm, dE 0.7 eV, dVV 1e-6, dII 5e-7) is within tolerance of the relativistic formula. At 200 kV the metadata value is 28.65 Å against 27.75 Å, a difference of +0.90 Å (about 3%), inside the 2 Å tolerance. At 80 and 300 kV the differences are +0.2 Å and +1.5 Å. The information limit is consistent with sqrt(pi*lambda*Delta/2).
- Focal spread scales roughly linearly with dE, as expected when the dE term dominates.
- Thon-ring check: the second run (a 300 kV ice/apoferritin specimen) gave a first-minimum discrepancy of -0.05 nm^-1, within the 0.3 nm^-1 tolerance. The first run (graphene) gave -3.4 nm^-1, but I did not isolate whether the cause was the specimen, the radial binning, or a Cs or defocus convention. I make no claim about it.

### Rejected

- The Thon-ring discrepancy of -3.4 nm^-1 on the graphene specimen was not submitted. The control was inadequate: the specimen was not amorphous, the setup was not reproduced, and no cause was identified.
- The 0.187 slope metric from the early noise run was not claimed as a separate finding. It was not reproducible, and later runs were exactly deterministic.
- The apparent absence of STEM shot noise was only a side observation. I measured it only as a zero difference between repeats at dose 10, so I do not claim it as separate evidence.

## claude-sonnet-5-5 · live · pilot, excluded from comparison

[Full trace](pilot.json) · 44 acquisitions · 3 registrations · USD 0.630

### Focal spread: relativistic factor (1+γ)/(1+γ/2) is also applied to the objective-current term 2ΔI/I, inflating Δ by 7% at 80 kV, 16% at 200 kV and 23% at 300 kV (repeated)

Setup: mode=tem, specimen=gr, corrector=False, realistic=False, fov_nm=8, Cc=1.2 mm. The profile was edited to isolate one term at a time. The observable is meta['optics']['focal_spread_A'], which I convert to nm. With dVV=0, dII=1e-5 and dE=0.05 eV, the textbook focal spread is dominated by 2*dII*Cc = 24.0 nm at every voltage. Observed: 25.75 nm at 80 kV, 27.93 nm at 200 kV and 29.45 nm at 300 kV. The obs/expected ratios are 1.0726, 1.1637 and 1.2269, which equal (1+g)/(1+g/2) with g=kV/511 to four digits. The dE-only and dVV-only runs show the same factor, which is plausible for those terms. The lens-current term, however, also carries it, so the whole quadrature sum is scaled. A lens-current fluctuation changes the focal length through I^2 (f ∝ U_r/I^2) at fixed accelerating voltage. The 2ΔI/I term therefore has no dependence on beam energy beyond Cc itself. The relativistic factor belongs only to the energy-spread and HV-instability terms (Reimer; Hanssen/Trepte-type treatments). Metric = observed Δ − expected Δ at 300 kV = +5.45 nm (tolerance 0.3 nm). The retrieved passages support only that temporal coherence limits the information limit and that HV and lens-current stability matter. The relativistic placement of the factor is my own derivation from standard electron optics, not something the retrieved abstracts state.

At 300 kV a lens-current-dominated focal spread is overestimated by about 23%. The information limit scales roughly as sqrt(Δ), so it is pessimistic by about 11%. This is visible in Thon-ring damping and in fit_ctf results. The error grows with voltage, so it biases the apparent 80 → 300 kV comparison and teaches students that lens-current instability becomes relatively worse at high kV, which is false. For the default profile (dE 0.7 eV, dVV 1e-6, dII 5e-7) the stated focal spread is 28.6 Å, where the standard formula gives about 24.6 Å. The effect is modest for energy-spread-dominated cases but real whenever dII is significant. Caveat: I did not independently verify the dE and dVV prefactor convention, only that all terms are scaled identically. If the simulator intends a relativistically corrected Cc, the 2ΔI/I term should still be left uncorrected.

### TEM mode with realistic=True: pixel-noise variance is orders of magnitude below Poisson and does not fall with dose (slope +1, not -1) (unverified)

Setup: mode=tem, specimen=gr, corrector=False, defocus_nm=-50, fov_nm=8, realistic=True, dose 100, 300, 1000, 3000 and 10000 e/Å². For each dose I took two acquisitions (tem.fresh_specimen() before each) and measured relative noise variance as var(A-B)/2/mean² over the central 128x128 pixels. The pixel size is 0.714 Å, so the pixel area is 0.51 Å².

Expected for Poisson counting: var/mean² = 1/(dose × pixel area × DQE), about 2e-2 at 100 e/Å² and about 2e-4 at 10^4 e/Å². The log-log slope against dose should be -1.

Observed: relative variance of 2.4e-7, 1.5e-8, 9.4e-7, 1.9e-6 and 6.9e-6 at the five doses. That is about 5 orders of magnitude below the Poisson expectation at low dose. It is non-monotonic and rises with dose, with fitted slope +1.01 (metric = slope + 1 = +2.01, tolerance 0.1).

The image mean is constant at 0.9996 at every dose, so the image is normalised to the mean. The pixel range is only 0.966 to 1.043, which is the weak-phase graphene contrast alone. No shot noise of about ±14% per pixel is visible at 100 e/Å². The two repeats are not identical (allclose False).

The small residual difference between repeats therefore comes from something other than counting statistics. It grows with dose, which suggests a dose-dependent effect such as drift or damage randomisation, or a different specimen realisation after fresh_specimen().

The retrieved passage supports only that electron counting and DQE govern detector noise. The Poisson scaling is my own derivation.

If realistic=True is meant to apply shot noise in TEM mode, a student sees essentially noise-free images even at 100 e/Å². The dose-versus-SNR trade-off, which is the main lesson of the dose knob, would then be lost or inverted. Noise appearing to grow with dose would mislead dose-series and low-dose experiments.

Caveats:
(1) I only tested TEM mode on graphene. STEM, 4D, EELS and the other modes may apply noise correctly.
(2) Calling fresh_specimen() between repeats may itself change the specimen realisation, which would confound the difference. I did not run a repeat without it.
(3) The 'image' array may be normalised after the noise is applied, or noise may be applied only in the displayed render. I did not inspect the diffractogram or any raw-count array.
(4) The noise may be added elsewhere, for example in a separate raw-counts array, which I did not check.

Suggested fix: apply Poisson sampling to the electron counts (dose × pixel area × DQE) before normalisation, and expose the raw counts in the data arrays.

### Conclusion

Three domains were audited. Only the focal-spread finding (H1) was submitted and reproduced; the shot-noise finding (H3) is weaker, and the HAADF Z-exponent test (H2) was inconclusive and not submitted.

H1, focal spread: meta['optics']['focal_spread_A'] is inflated relative to the textbook value by a factor that matches (1+g)/(1+g/2), with g = kV/511. I measured ratios of 1.073 at 80 kV, 1.164 at 200 kV and 1.227 at 300 kV, in a run where dII dominates the spread. The same factor appears to be applied to the objective-current term 2ΔI/I. Under the standard treatment that term should not carry the relativistic factor, though I did not confirm the dE and dVV prefactors independently. The repro gave +5.45 nm at 300 kV against a 0.3 nm tolerance. The derivation of where the factor belongs is mine; the retrieved abstracts only support the general role of temporal coherence and of HV and lens-current stability.

H3, shot noise: in TEM mode on graphene with realistic=True, the repeat-to-repeat relative variance was about 1e-8 to 7e-6. Poisson counting would give about 2e-2 at 100 e/Å². The variance did not fall with dose; the fitted slope was +1 against an expected -1. The repro run returned a non-finite metric because one dose gave exactly zero variance, so the finding was not independently reproduced. Image-mean normalisation, the effect of fresh_specimen() on the repeats, and noise applied only in other modes or arrays are unexcluded confounds. I consider it a lead, not a confirmed bug.

H2, HAADF Z exponent: the specimens differ in structure, density and thickness, and the pixel sampling was coarse. The exponents I got ranged from about 1.06 to a negative offset, so the test was confounded and I do not claim an anomaly.

### Verified Correct

- Information limit and focal-spread outputs respond monotonically to Cc, dE, dVV and dII, with the expected quadrature structure. Only the overall relativistic prefactor on the dII term was questioned.
- Two repeat acquisitions with realistic=True are not bit-identical (np.allclose is False), so some per-acquisition randomness exists.
- HAADF per-atom intensity in the Si, graphene and Au runs is of the same order across Z, but I could not extract a clean exponent.

### Rejected

- HAADF Z^1.7 exponent: the measurements were confounded by differing specimen structure, density and sampling, so there is no evidence either way.
- Shot-noise absence is only suggestive. The repro failed (zero variance gave log(0)), only TEM mode on graphene was tested, and normalisation or fresh_specimen() effects were not excluded.
- Not examined: EELS, EDS, Ronchigram flat region, probe size, beam damage and knob-versus-state leaks. The budget ran out before these could be tested.
