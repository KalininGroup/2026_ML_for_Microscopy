# Research: AFM image-quality score (challenge 1.12) and noise injection

Correction 2026-12-15: some novelty claims here are refuted or softened; see [novelty claims re-check](novelty-claims-recheck.md) (FRC on AFM exists, channel capacity predates Pruchnik, joint speed+gain adaptation exists commercially).

Updated: 2026-12-15. Agent research (about 20 min web search), not independently verified. Tags in text: [V] page read, [S] snippet only, [D] derivation.

Date: 2026-12-15, about 20 min of searching. Tags: [V] I fetched and read the page; [S] search snippet or abstract
only; [D] my own derivation or general control/physics knowledge, not taken from a source.

## 0. What the challenge data probably is
- The Miro challenge text (knowledge_base/raw/2026-12-14-miro-challenges.csv) links a Nanosurf dataset folder named
  "Roughness silicon". So the sample is most likely a flat Si wafer (roughness), not a Si(111) 7x7 lattice.
  Lattice-peak metrics are therefore secondary.
- Si roughness vs. instrument noise, both measured, so the challenge is real:
  - Epitaxial Si wafer: Sa = 0.785 to 0.902 Angstrom (79 to 90 pm). AFM noise floor 0.25 Angstrom (25 pm). [V]
    https://afm.oxinst.com/learning/view/article/the-applicability-of-atomic-force-microscopy-in-the-semiconductor-industry
  - Native-oxide wafer: about 0.18 nm RMS; after HF, 0.08 to 0.09 nm (patent US5533387, 1 um^2). [S]
  - Signal RMS is only 3 to 4 times the noise floor, so the power SNR is about 10 to 15. With per-pixel noise above
    the floor, roughness and noise become hard to tell apart.

## 1. Quality / SNR metrics (no reference)
1. **Wavelet-based information channel capacity (ICC)**. Pruchnik, Putek, Gotszalk, Sci. Rep. 14 (2024).
   https://pmc.ncbi.nlm.nih.gov/articles/PMC10874965/ [V]
   - C = integral over 0..W of log2 F[S_N(xi)/N] d(xi) on the radially averaged PSD, in bits/um.
     F clips values below 1. N is the white-noise level, read as the mean of the flat high-frequency plateau after a
     visually chosen cutoff.
   - Wavelet (Morlet/Fan) spectra are used because a periodogram PSD makes the estimate biased.
   - Validated on a synthetic sawtooth at 10/1/0.1 dB SNR: ICC falls from about 3.2 to 3.9 down to about 0.4 to
     0.9 b/um. Also validated on a SiC step sample with injected white noise and music: ICC falls monotonically
     with the white-noise level.
   - It assumes the noise is white along the slow axis.
   - Limitations: picking the noise floor is manual, only white noise and music were tested, and narrowband
     mechanical noise was excluded.
   - This is the only AFM-specific no-reference quality metric I found. It is close to what 1.12 asks for.
2. **Fourier ring correlation (FRC)** between two independent noise realisations of the same area:
   resolution = the frequency where the FRC falls below the 1/7 or half-bit threshold.
   - Single-image variants: checkerboard split, and Rieger et al., Opt. Express 32(12) 21767 (2024), "same resolution
     as two images". [S] https://pure.tudelft.nl/ws/portalfiles/portal/210600879/oe-32-12-21767.pdf
   - A 2022 preprint argues FRC is more sensitive than SSIM to differences that matter scientifically. [S]
     https://arxiv.org/abs/2201.03992
   - I found NO AFM-specific FRC paper (two searches). [S]
   - For AFM [D]: a checkerboard split is invalid, because noise along the fast axis is correlated by the feedback
     bandwidth. Use these splits instead:
     - even and odd lines (independent noise, signal correlated if the line spacing is below the correlation length);
     - trace vs. retrace;
     - two consecutive frames.
3. **Single-image SNR from the autocorrelation zero-lag excess ("nugget")**. Thong et al., Scanning 23 (2001), for SEM:
   - The signal is correlated over a few pixels and the noise is not. Extrapolate the ACF to lag 0: the gap between
     the measured ACF(0) and the extrapolated value is the noise variance. [S]
     https://www.ece.nus.edu.sg/stfpage/elettl/PDF%20files/E-publications/2001-Scanning-23-ThongJTL-Single-image%20signal-to-noise%20ratio%20estimation.pdf
   - The AFM equivalent is the HHCF intercept, H(tau->0) = 2 sigma_noise^2.
   - Gwyddion offers 1D/2D ACF, HHCF and PSDF, computed along the fast axis. It warns that scan-line levelling biases
     sigma and T. [V] https://gwyddion.net/documentation/user-guide-en/statistical-analysis.html
4. **Slow-vs-fast-axis statistics**. A gel-surface AFM study used H_slow(r): at low SNR it measures only noise, and on
   an isotropic surface it should equal H_fast. [S] https://arxiv.org/pdf/cond-mat/0112255
   - For isotropic Si roughness [D], excess slow-axis power at high k is a direct measure of line noise and drift.
5. **Noise sigma estimators**:
   - Immerkaer (1996), "Fast Noise Variance Estimation", CVIU 64(2):300-302: a Laplacian-difference kernel [1,-2,1]
     per axis, almost insensitive to structure. It underestimates at low noise. [S]
     https://loli.github.io/medpy/generated/medpy.filter.noise.immerkaer.html
   - Wavelet MAD (Donoho-Johnstone): sigma = median(|HH1|)/0.6745. [D, standard; not fetched]
   - Both assume white pixel noise. For AFM, apply them along the slow axis or to the trace-retrace difference.
6. **Autonomous-SPM practice**:
   - Rashidi & Wolkow (2018), arXiv:1803.07059: a CNN classifies tip state (sharp/double) on H:Si(100) dangling
     bonds, 97% per image and >99% with majority voting. [S] https://arxiv.org/abs/1803.07059
   - Krull et al., DeepSPM, Commun. Phys. (2020): a CNN rates image quality and a reinforcement-learning agent
     conditions the probe. [S] https://www.nature.com/articles/s42005-020-0317-3
   - Liu, Proksch, ..., Kalinin, arXiv:2408.04055 (ACS Nano 2025): a sample-agnostic reward built from height and
     phase trace/retrace, used to tune tapping-mode parameters. [V abstract; the reward formula itself is not verified]
   - MOBO follow-up arXiv:2504.06525: one reward is trace/retrace alignment, combined with other objectives. [S]
   - LLM-agent study arXiv:2501.10385: tunes the PID with a genetic algorithm, fitness = SSIM(forward, backward). [S]
   - All of these rely on trace/retrace or on learned classifiers. None found uses a spectral-SNR reward. This is a
     gap our score can fill.
   - Fechner ... Scheuring, Biophys. J. 96:3822 (2009): AFM topograph noise of about 1 Angstrom per pixel, and a
     feature-based resolution of 10 to 20 Angstrom. [S] https://pmc.ncbi.nlm.nih.gov/articles/PMC2711429

## 2. Noise sources and where they enter the loop
- **Deflection/detector noise** (optical lever: shot and Johnson noise):
  - About 150 fm/sqrtHz typical [S] (Beilstein J. Nanotechnol. 4 (2013),
    https://www.beilstein-journals.org/bjnano/content/pdf/2190-4286-4-4.pdf).
  - 0.2 pm/sqrtHz for a standard cantilever [V] (Diesinger et al., BJNANO 5:1 (2014),
    https://pmc.ncbi.nlm.nih.gov/articles/PMC3896264). White.
  - It enters at the sensor, BEFORE the controller, so the loop drives z to follow it [D]:
    - z_noise = -T(s) * n_sensor (T is the complementary sensitivity, about 1 inside the closed-loop bandwidth);
    - error = S(s) * n_sensor (S is the sensitivity, about 1 above the bandwidth).
  - So the height image carries sensor noise up to the bandwidth f_cl. The error/deflection image carries it above.
  - Order of magnitude [D]: 0.2 pm/sqrtHz over 1 kHz is about 6 pm RMS in height.
  - A patent on fast-scanning SPM says the same: lowering the bandwidth from 70 Hz to 0.1 Hz cuts the sensor-noise
    effect on actuator position by sqrt(700), about 26. [S] US9523707 family
  - A Bruker/Cypher note says the measured noise floor "could be made arbitrarily small simply by lowering the
    imaging gains or bandwidth"; Cypher height noise <15 pm. [S, not fetched]
  - Consequence: a noise-only reward is gamed by low gains. The score must also penalise tracking error or
    resolution loss.
- **Cantilever thermal noise** [D, equipartition]: sqrt(kB*T/k).
  - 0.2 N/m (contact): about 0.14 nm RMS. 40 N/m (tapping): about 10 pm.
  - It sits mostly near the (contact) resonance, at tens to hundreds of kHz, far above the z-loop bandwidth. So it
    reaches the height image only weakly and through aliasing, but it adds to the deflection/error channel.
  - Diesinger gives the crossover between thermal-noise and detector-noise dominance. [V]
- **Mechanical/acoustic vibration**: a tip-sample distance disturbance d.
  - It enters the height as T(s)*d, exactly like topography, so it cannot be told apart within one line.
  - It is narrowband: building modes 10 to 100 Hz, 50/60 Hz mains, acoustic.
  - Pruchnik injected music to test it. [V]
  - A digital-feedback rig showed about 3 nm peak-to-peak residual from hysteresis and acoustics (arXiv:1502.03305). [S]
- **1/f noise and thermal drift**: very low frequency, so along the slow axis it shows as per-line offsets and tilt.
  - Gwyddion analyses along the fast axis for this reason. [V]
  - Line offsets uncorrelated with the structure (Starink/Jovin 1996). [S]
  - Trace and retrace of the same line share most of this drift, so it is "consistent in both directions" and invisible
    to trace/retrace agreement. [D]
- **Piezo/DAC/HV-amplifier noise**: an actuator disturbance, also shaped by the loop. Quantisation is about 16-bit
  over the z range. [D]
- **Height readout noise**: the z-sensor or ADC on the recorded height, AFTER the loop.
  - With a closed-loop z sensor this is a separate white term, independent between trace and retrace.
  - With "height = z command" it is absent. [D]
  - Instrument floors: 15 to 25 pm total. [V Oxford 25 pm; S Cypher <15 pm]

## 3. Validating a score on simulation (no source found that does exactly this; plan [D])
1. **Sweeps**: noise level (sensor sigma in 4 to 5 steps, 0 to 3x Si roughness), gains (Kp, Ki on a log grid
   including under- and over-gain/ringing), line rate, and tip radius. Several seeds and surfaces per class.
2. **Truth metrics per scan**:
   - RMSE and SSIM against (a) the true surface and (b) the true surface dilated with the true tip (separates
     feedback and noise effects from tip effects);
   - two-image FRC against truth (the spectral SNR with truth), which gives a "true resolution".
3. **Score checks**:
   - Spearman rho of each candidate score against each truth metric over the full sweep, and within each sweep axis.
   - Monotonicity in noise level at fixed gains, and in tip radius at fixed noise (the tip-degradation criterion).
4. **Anti-gaming test**:
   - argmax over gains of the score should match argmax of SSIM/FRC against truth.
   - A smoothed (low-gain) image must not score better than a well-tracked one. Low gain is the known failure mode
     of noise-only metrics.
5. **Correlated-noise test**: inject a vibration or drift common to trace and retrace. Trace/retrace agreement
   stays high, and the candidate score must drop.
6. **Transfer check** on the Nanosurf Si data: the noise floor from the score, compared with the instrument
   specification (15 to 25 pm), and with repeat frames if the dataset has any.

## 4. Recommendations
**Noise injection in our simulator (scripts/dt_feedback.py)**:
- (1) White sensor noise added to the measured deflection before the error computation. This is the main term:
  - sqrt(PSD) about 0.1 to 1 pm/sqrtHz, times the sample rate, so it is gain-dependent in the height image.
- (2) A distance disturbance d(t) added to the true tip-sample gap:
  - 1/f drift and random-walk per-line offset;
  - plus one or two sinusoids at 20 to 120 Hz.
  - This produces the "consistent in both directions" noise.
- (3) Optional white readout noise of a few pm on the recorded height, independent per pass.
- Record both channels, height and error, so that every metric can use both.

**Metrics, ranked**:
1. **Line-split spectral SNR / FRC**: even vs. odd lines, plus trace vs. retrace.
   - Report the cutoff frequency (half-bit) and the integrated log2(1+SNR(k)) in bits/um.
   - No reference needed, works at low SNR, and ties to Pruchnik's ICC.
2. **Automated-floor ICC** on the fast-axis or radial PSD: fit signal model + white plateau. Single image; sees
   resolution loss from low gain or a blunt tip.
3. **Slow/fast anisotropy plus HHCF nugget**: the excess high-k power along the slow axis catches drift and
   vibration; the lag-0 excess gives sigma_noise. Cheap, explainable.
4. **Immerkaer / wavelet-MAD sigma** on the trace-retrace difference and on the slow-axis derivative, as a quick
   noise-level readout (not as a reward on its own).
- Combine one SNR or resolution term with a tracking-error penalty taken from the error channel, so that low gain
  cannot win.
- Lattice-peak strength is only for periodic samples, so it is out of scope for the roughness dataset.
