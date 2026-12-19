# Re-check of novelty claims and silicon numbers

Updated: 2026-12-15. Source: one verification subagent on PC 2 (2026-12-15, about 14:20), asked to confirm or refute
claims from [quality score and noise research](quality-score-noise-research.md) and [prior work](prior-work.md)
against primary sources. **[V]** = the agent read the page or PDF; **[S]** = snippet only. Agent output, not
re-read by us. Where this page and the two earlier pages disagree, this page is the later check.

## Verdicts
1. **Silicon numbers: confirmed [V].** Oxford Instruments note "The Applicability of AFM in the Semiconductor
   Industry", Fig. 4: Sa = 0.785, 0.833 and 0.902 Angstrom at three positions on one wafer; noise floor 0.25
   Angstrom (Jupiter). It is a vendor note, Sa not Sq, one wafer. Other numbers, all [S]: Park noise floor
   < 0.5 Angstrom; **Nanosurf NaioAFM brochure: dynamic Z-noise typically 0.3 nm, at most 0.8 nm**, which is above
   wafer roughness (about 0.1 nm); mirror-polished Si about 0.1 nm rms. Which instrument made the 1.12 data is not
   known.
2. **"Nobody applies FRC to AFM": refuted [V].** Fechner ... Scheuring, Biophys. J. 96:3822 (2009) tested DPR, FRC
   and SSNR on AFM topographs of membrane-protein crystals, called the results problematic and proposed a
   feature-based resolution. Heath ... Scheuring, Nature 594:385 (2021), localization AFM: FRC on half-maps. Both
   average biological particles. Nothing found that uses FRC on repeat or trace/retrace scans of flat surfaces.
3. **"Pruchnik 2024 is the only AFM no-reference metric": refuted as worded [V].** The channel-capacity metric is
   older (Jozwiak 2012, Sens. Actuators B 170:201; Kopiec 2018, Ultramicroscopy 194:100; Szeloch 2012); Pruchnik's
   new part is the wavelet spectrum estimate. No code released. Other metrics: Liu's reward (4); DeepSPM quality
   classifier (Krull 2020, STM) [S]; NIQE / Perceptual Index on AFM (Beilstein J. Nanotechnol. 16:83) [S]; an AFM
   defect classifier (Zhang, IEEE NANO 2023) [S]; hackathon project H-061 "IQ-X" [V listing only].
4. **Liu, Proksch, ..., Kalinin, arXiv:2408.04055: confirmed [V, PDF].** Reward per trace/retrace line pair:
   -log(normalised height trace-retrace mismatch) x log(phase pixels below / above the free-air phase) x
   log(normalised probe distance above the global minimum) + log(sigma of height / height range). No explicit noise
   or SNR term. Bayesian optimisation tuned drive amplitude and setpoint only, not gains or speed. `spmsimu`: MIT
   [V]; `aespm`: MIT in the PyPI metadata, no LICENSE file in the repository [V].
5. **Causal per-line tip-change detector with damage classes: partly.** Gordon, Junqueira, Moriarty, MLST 1:015001
   (2020) [V]: rolling scan-line window plus a temporal network, real time, but STM on H:Si(100) with resolution
   states plus "tip change", not damage types. Killgore 2011 (contact resonance wear, no classes) [S]; Zhang 2023
   (contamination class, whole images, offline) [S]. No causal per-line AFM detector with the four classes found.
6. **Speed and gains.** Actuators 14(6):262 (2025), Nguyen, Juma, Otieno, Nguyen, Lee, "A Preemptive Scan Speed
   Control Strategy Based on Topographic Data for Optimized Atomic Force Microscopy Imaging" [V]: the previous line
   sets the next line's speed with a 12-pixel look-ahead; PI gains constant. Earlier per-line speed adaptation:
   Wang, Ruppert, Manzie, Nesic, Yong, arXiv:1902.04209 [V]. "Joint speed and gain adaptation is new" must be
   softened: Bruker ScanAsyst adjusts gains, setpoint and scan rate continuously (method undisclosed) [V]; an LLM
   "AFM Pilot" (Ayar ... Fantner, arXiv:2608.26198) adapts imaging parameters [V abstract].
7. **MicHack-2 H-025: partly [V].** "Integrating AFM and STEM Digital Twins with LLMs for Automated Data
   Interpretation" (Cruanes Giner, Su; github.com/JosepCru/Hackathon-2025_MCP-Server-With-Claude). Claude Desktop
   with three MCP servers; FastMCP only for STEM and segmentation, the AFM server uses the standard MCP SDK. Tools:
   full scan, single line, arbitrary path, with `broken_tip` / `bad_pid` options. No quality score, tip detection
   or tuning. No licence.

## Wording for the write-up
Safe:
- "To our knowledge, no published AFM tip-change detector is causal, per line, and distinguishes blunting,
  fracture, double tip and contamination." Cite Gordon 2020 as the STM precedent.
- "Liu et al.'s reward has no explicit noise term."
- "Actuators 14:262 adapts the speed only, with fixed gains."

Soften:
- FRC: "FRC has been used in AFM for averaged biomolecule maps (Fechner 2009, Heath 2021); we apply it to repeat
  scans of flat surfaces near the noise level."
- Channel capacity: "one of few AFM-specific no-reference metrics, building on ICC (Jozwiak 2012); no code released."
- Speed and gains: "we found no published per-line law that adapts both; commercial auto-tuning adjusts both, with
  an undisclosed method."
- H-025: "Claude Desktop with MCP servers on the organisers' AFM twin; scan access only."

## Consequences for the plan (inferred)
- Fechner 2009 reports that FRC and SSNR were problematic on AFM topographs: read why before the 1.12 experiment
  relies on a line-split FRC, and include their feature-based resolution as a candidate.
- If the 1.12 data came from a NaioAFM-class instrument, the noise is above the wafer roughness. The score must
  then be able to say "mostly noise" (signal-to-noise below 1), not only rank good images.
- H-061 "IQ-X" from an earlier hackathon is an image-quality project: look at it before the 1.12 experiment.

## Follow-up 2026-12-15 about 14:25: speed papers, FRC objections, alternatives
Same subagent, second pass. [V] = read, [S] = snippet; "inference" = the agent's own reasoning.

### Adaptive scan speed: what exists
- **Nguyen et al., Actuators 14:262 (2025) [V].** The speed changes **within a line, per pixel**. Input: height
  gradient of the previous line, |G| > 3.5 nm marks "rough". Pixels k to k+12 of the previous line decide pixel k:
  step down by 1.5 Hz if a rough part lies ahead, else step up; range 5-20 Hz. The error signal is used only for
  evaluation. Trace and retrace are not treated separately. Line time varies. PI gains constant. One 200 nm
  grating, tapping mode: 22.5 s against 52 s (fixed 5 Hz) and 26 s (fixed 10 Hz); error MSE 14.49 against 13.56 and
  42.82 mV.
- **Wang et al., arXiv:1902.04209 (2019) [V].** One scan-rate multiplier that drifts slowly across lines
  (extremum seeking holds the per-line maximum regulation error at 4 nm); not feature-dependent. Contact mode,
  spiral scan.
- **Ahmad, Schuh, Rangelow, RSI 85:103706 (2014) [V].** Within a line, purely reactive: the speed drops while the
  amplitude error exceeds a threshold. No look-ahead.
- **Consequence:** a per-pixel speed profile for the next line planned from the previous line is not new. What
  differs in our plan: the previous line's error signal as planning input, a fixed total line time (all three vary
  it), a continuous profile, and the link to the tip state and the quality score. Use Nguyen's rule as the baseline
  next to the best constant speed.

### Why Fechner 2009 found FRC, SSNR and DPR problematic [V, via page extraction]
- Their raw AFM images had a very high signal-to-noise ratio, so these criteria reported information out to
  Nyquist: "the limiting factor is not noise but the effects of tip-contouring and tip-sample interaction". Tip
  contouring creates high-frequency content that is not structure; the transfer function is unknown.
- They did not name correlated fast-axis noise, alignment or non-additive noise as reasons.
- Their feature-based resolution: low-pass the image ring by ring, correlate each version with the original, and
  take the frequency where the correlation drops sharply. Works on single images.
- Inference: on self-affine roughness there is no sharp drop, and noise counts as "feature", so it does not fit
  flat silicon.
- Inference for our pairs: the high-SNR objection vanishes at SNR near 1. The tip objection stays for all pairs,
  so a cutoff from trace/retrace, even/odd lines or two frames measures **reproducibility, not resolution**. Also:
  trace and retrace share feedback lag; even and odd lines sample different places; frames need drift registration.

### Alternatives to FRC for signal against noise
- Spectral SNR (Unser 1987) [S]: per-ring signal and noise variance from aligned repeats; additive independent noise.
- Two-image SNR (Frank and Al-Ali 1975) [S]: SNR = rho / (1 - rho) from the cross-correlation (formula from the
  agent's memory); drift lowers it, shared artefacts raise it.
- Autocorrelation extrapolation (Thong 2001) [S]: assumes pixel-uncorrelated noise, which AFM fast-axis noise
  violates.
- PSD plateau / channel capacity (Jozwiak 2012, Pruchnik 2024) [V]: fails with 1/f noise or when roughness reaches
  Nyquist. No code.
- Decorrelation analysis (Descloux 2019) [S]: single-image cutoff, no SNR; assumes a band-limited instrument. Code:
  pyres (MIT), NanoPyx.
- One-image FRC: Koho 2019 needs oversampling and independent pixels (miplib, BSD) [V]; Rieger 2024 needs Poisson
  counts, unsuitable for heights [S].
- Noise2Void residual [S]: assumes pixel-independent noise and removes fine roughness too.
- HHCF / ACF (Gwyddion) [V]: along fast-axis profiles; the ACF is biased after scan-line levelling.
- ISO 25178-600/-700 [S, secondary]: measurement noise from the difference of two successive measurements or from
  averaging repeats; assumes no drift.
- Hackathon H-061 "IQ-X" [V README]: reference-based (AFM metrics against paired SEM), so not reference-free.

### Agent's ranking for flat silicon near the noise level
1. Trace/retrace (and frame-pair) subtraction with cross-covariance (the ISO subtraction method, Frank and Al-Ali).
2. The same pair per spatial frequency (SSNR / FRC), reported as a reproducibility cutoff.
3. Single-channel ACF / HHCF zero-lag extrapolation as a cross-check; the error channel flags tracking error shared
   by trace and retrace.
