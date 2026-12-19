# Prior work: adaptive scan speed, automatic gain tuning, sparse scanning (Control)

Updated: 2026-12-15. Prior-work scout agent (PC 1, about 13:08-13:20, short web search). [V] = agent read the page, [U] = snippet only; not re-checked by us. Licences must be re-read before reuse in the public repo. Overview: [prior work](prior-work.md).

Scout run 2026-12-15, 13:08-13:15. [V] = the abstract plus methods, or the code, was read. [U] = search snippet or abstract page only.
Effort is in hours to bring the idea into scripts/afm_loop.py (Controller/Gains, scan_line) or dt_feedback.py.
Note: afm_loop v2 samples at constant speed. Every speed item below needs a variable time-per-pixel
(or pixel-dwell) path in scan_line first: about 1-2 h, done once and shared by all of them.

## A. Code that exists

| # | What | URL | Licence | Verdict | h | |
|---|------|-----|---------|---------|---|---|
| 1 | spmsimu (Liu, Proksch et al.): SPM scan simulator, tip-kernel dilation, PI loop with P, I, buffer length, scan_speed, z_speed, double tip, phase channel; notebook `TM_BO_Benchmarking_SpmSimu_v1.ipynb` runs GP-BO (UCB/EI) over drive and setpoint | github.com/RichardLiuCoding/spmsimu | MIT | ADAPT: lift the BO loop and benchmark protocol, not the physics (its PI is discrete with dt=1 and has no piezo resonance; ours is better) | 2-3 | [V] |
| 2 | Reward function of the same paper, Eq. 1: -log(normalised sum of trace-retrace height gap) x log(N_repulsive/N_attractive phase) x log(height-above-global-min) + log(contrast sigma). Per line, background-removed, log terms floored at e | arXiv 2408.04055 (paper CC BY-NC-ND), code in #1 | MIT (code) | ADAPT: the trace/retrace alignment term is our gain-tuning objective. The phase term applies only to tapping mode, so drop it for contact/STM | 1 | [V] |
| 3 | aespm: Python wrapper for Asylum (Igor) AFMs, used for the real-instrument BO runs | github.com/RichardLiuCoding/aespm | none stated | SKIP (no hardware, no licence) | - | [V] tree |
| 4 | AILA gain tuning: pymoo GA over (P,I,D), bounds P 0-500, I 500-9000, D 0-100, population 3, 15 generations = 45 full images on a real Nanosurf (`nanosurf.SPM().application.ZController.PGain`). Paper fitness = forward/backward SSIM; the code actually optimises (1-MSE)*1e4 after a 5th-order polynomial background fit | github.com/M3RG-IITD/AILA (app/AILA_4.0.py, `MyProblem`) | MIT | IDEA ONLY: a baseline to beat. 45 frames is the cost; our per-line tuning should need far fewer lines. Copy the fw/bw objective and the poly-detrend | 1 | [V] |
| 5 | Magni (Aalborg): compressed sensing and AFM reconstruction toolbox, spiral and raster undersampling, IHT/AMP | github.com/SIP-AAU/Magni | BSD-2 | IDEA ONLY / SKIP: last push 2019, Python 2/3-era; too heavy for the hackathon | 4+ | [V] meta |
| 6 | SparseC-AFM: deep-learning reconstruction of conductive-AFM maps from sparse scans, >11x less acquisition time | github.com/UNITES-Lab/sparse-cafm, arXiv 2507.13527 | none stated | SKIP (C-AFM-specific, needs training data, no licence) | - | [U] abstract |

No public code found for: PICTS (RL), the extremum-seeking scan rate, Ahmad 2014, the MDPI preemptive speed controller,
Kohl auto-tune, Kodera dynamic PID, mu-path sub-sampling (Andersson/Braker). gh repo search for "AFM PID tuning",
"adaptive scan AFM" and "scanning probe reinforcement learning" returned nothing.

## B. Control laws worth copying (no code, simple enough to write ourselves)

| # | What | Source | Verdict | h | |
|---|------|--------|---------|---|---|
| 7 | Reactive speed law: V = kd*V0 if E >= E+, ku*V0 if E <= E-, else V0 (kd,ku<1, thresholds on the error E = A - Aset). 4-6x faster imaging at equal step resolution, up to 17x at large setpoint | Ahmad, Schuh, Rangelow, RSI 85, 103706 (2014) doi 10.1063/1.4897141 | USE AS-IS as the "reactive" baseline in the variable-speed demo | 1 | [V] |
| 8 | Preemptive speed law from the previous line: gradient G = h_k - h_{k+1} on the previous line; if any of the next 12 pixels has abs(G) > 3.5 nm, slow by dV, else speed up by dV; V in [5, 20] Hz, dV 1.5 Hz; first line at Vmin; PI fixed. 22.5 s vs 52 s at 5 Hz (-57%), MSE 14.5 vs 13.6 mV (10 Hz: 42.8). One grating sample only | MDPI Actuators 14(6):262 (2025), CC BY | USE AS-IS: this is almost exactly our plan ("per-pixel plan for the next line from previous line's slope"). Cite it; our addition is the error term and the tilt/angle | 1-2 | [V] |
| 9 | Extremum seeking on scan rate: online ES maximises a per-line metric trading speed against accuracy; SGPAS proof; sim + experiment | Wang, Ruppert, Manzie, Nesic, Yong, IEEE TCST, arXiv 1902.04209 | IDEA ONLY: per-line metric J = time + lambda*error is the right framing for our "scan time vs image error" plot | - | [U] abstract |
| 10 | Real-time speed set linearly from the per-pixel error (AM-AFM), no hardware change | Zhang et al. 2018 (BUAA), research.buaa.edu.cn | IDEA ONLY (variant of #7, continuous instead of 3-level) | 0.5 | [U] |
| 11 | Dynamic PID (Kodera, Sakashita, Ando, RSI 2006): gains raised when the amplitude error exceeds a threshold on the free-amplitude side, against parachuting; equivalent to a temporary gain boost | RSI 77, 043703 (2006) | ADAPT: a one-line asymmetric gain in Controller (boost Ki when the tip is off the surface). Pairs well with #7 | 1 | [U] |
| 12 | Switching-gain PID driven by a "reliability index" (probe-loss detector) | RSI 2009, experts.umn.edu (Real time reduction of probe-loss...) | IDEA ONLY (same family as #11) | - | [U] |
| 13 | Adaptive Drive: an error-dependent boost of the drive amplitude when the error drops below threshold (parachuting); 4 Hz with AD = 1 Hz error without; FPGA add-on on a Nanosurf DriveAFM | Gelli et al., Sensors 25(3):860 (2025), PMC11821051, CC BY | SKIP for us (tapping drive physics not modelled); cite as the commercial-compatible alternative to variable speed | - | [V] |
| 14 | Heuristic auto-tune (Kohl, Riel, Saathof, Steininger, Schitter, ACC 2016): raise gains stepwise until spectral ringing appears, stop by a 1/f criterion | repository.tudelft.nl uuid:99e7ce6d | ADAPT: this is our "small change per line, guard against ringing". Ringing detector = FFT peak of e(t) near the piezo resonance | 2 | [U] abstract |
| 15 | Loop-shaping auto-tune: measure P(w) with a sine sweep, fit PID + biquad notches so L(w) approximates an integrator under GM >= 3 dB, PM >= 60 deg | US9678103 (Abramovitch, Moon; Agilent/Keysight; expired fee-related) | IDEA ONLY: in the twin we know the piezo model, so compute Ki_max from GM directly as the guard ceiling | 1 | [V] claims |
| 16 | Bruker PeakForce/ScanAsyst: auto gain via an oscillation detector on the height signal resampled at the peak-force point (spectral amplitude at a set frequency, RMS or std); setpoint = minimum force above the noise background; parachute detection by thresholds; automatic scan-rate and Z-limit control | US8646109B2 (Bruker Nano, active to ~2031) | IDEA ONLY. Patent active: a hackathon demo is fine, a product would need checking. Its oscillation-detector metrics match #14 | - | [V] part |

## C. RL / BO / LLM tuning

| # | What | Source | Verdict | |
|---|------|--------|---------|---|
| 17 | PICTS: SAC agent adjusts dP, dI incrementally (not z directly, since direct RL gives jagged z). State = error, control output, history of z, current P/I. Reward = -e^2, overshoot penalty (FPGA zero-crossing detector), oscillation-ratio penalty, disengagement penalty. 26-90 % lower deflection error than fixed commercial PI. NUS (Zeng group); no code | arXiv 2502.07326 (2025) | IDEA ONLY: copy the reward terms into our per-line gain score; the training is out of scope | [V] |
| 18 | Hybrid AI-PID (PTB, euspen 2025): a DQN controller was 4x better RMS than PID in simulation but occasionally lost control; fix = hybrid AI+PID | Degenhardt, Jiao, Kuhlmann, Tutsch, Dai, euspen ICE25204 | IDEA ONLY: a citable argument to keep PID in the loop and let the agent tune only gains | [V] abstract |
| 19 | AILA / AFMBench (Mandal ... Krishnan, Nat. Commun. 16:9104, 2025): LLM agents on a real Nanosurf; GPT-4o 65 % success, 29 % errors; "sleepwalking" (agents act beyond instructions) | PMC12521570, CC BY | IDEA ONLY: supports keeping the LLM out of the fast loop (the critique's point) | [V] |
| 20 | Relay-feedback tuning beat an LLM tuner on a single-loop process | arXiv 2606.11015 | IDEA ONLY (same argument as #19) | [U] |
| 21 | DART / PFM reward-driven BO (Kalinin group); multi-objective BO for SPM | arXiv 2504.06525; pure.psu.edu "reward based optimization of resonance enhanced piezoresponse" | SKIP (spectroscopy, not z-feedback) | [U] |

## D. Sparse / compressive scanning

| # | What | Source | Verdict | |
|---|------|--------|---------|---|
| 22 | mu-path sub-sampling (short random line segments) + CS/inpainting reconstruction; 20 % of pixels on 256x256 | Braker, Luo, Pao, Andersson ACC 2012 (bu.edu/anderssonlab); Luo thesis hdl 2144/34919 | IDEA ONLY: a slide-level alternative to variable speed; no time to build it | [U] |
| 23 | Spiral + CS / GP reconstruction, factor 5.8 less data, <6 % error | Kelley et al. 2020, OSTI 1649231 | SKIP | [U] |
| 24 | Raster vs spiral undersampling with sparse approximation (Aalborg) | Arildsen et al., vbn.aau.dk, sip-aau.github.io/FastAFM | SKIP | [U] |

## Literature (key papers, 2022-2026 first)

- Liu, Proksch et al., "Machine learning-based reward-driven tuning of scanning probe microscopy", arXiv 2408.04055 (2024). Trace/retrace line reward + GP-BO; open MIT simulator. Use: reward Eq. 1, BO benchmark protocol. [V]
- Wei, Wei, Zeng et al., "PICTS: deep RL for dynamic P-I control in SPM", arXiv 2502.07326 (2025). RL tunes the gains, not z; reward shaping for overshoot and oscillation. Use: reward terms. [V]
- Mandal et al., "Evaluating LLM agents for automation of AFM", Nat. Commun. 16:9104 (2025). GA PID tuning on SSIM/MSE of fw/bw; agent failure modes. Use: baseline + safety argument. [V]
- "A preemptive scan speed control strategy based on topographic data", Actuators 14(6):262 (2025). Previous-line gradient lookahead. Use: direct template for our speed planner. [V]
- Gelli et al., "Adaptive Drive ... fast scanning in dynamic mode AFM", Sensors 25:860 (2025). Error-dependent drive boost. Use: related-work slide. [V]
- Degenhardt et al., "Novel hybrid AI-PID controller", euspen 2025. AI alone is unreliable; hybrid wins. Use: argument. [V abstract]
- SparseC-AFM, arXiv 2507.13527 (2025). DL reconstruction from sparse C-AFM. Use: none. [U]
- Ahmad, Schuh, Rangelow, RSI 85:103706 (2014). Three-level error-triggered speed. Use: baseline law. [V]
- Wang, Ruppert et al., IEEE TCST, arXiv 1902.04209 (2019). Extremum seeking on scan rate with a per-line metric. Use: objective framing. [U]
- Kohl, Schitter et al., ACC 2016. Ringing-guarded heuristic gain auto-tune. Use: gain guard. [U]
- Kodera, Sakashita, Ando, RSI 77:043703 (2006). Dynamic PID against parachuting. Use: asymmetric gain. [U]
- Abramovitch et al. (Agilent), loop-shaping auto-tune, US9678103 / AbramovitchH_08.pdf. Use: GM/PM ceiling. [V claims]
- Braker, Luo, Pao, Andersson, ACC 2012, mu-path sub-sampling. Use: alternative to mention. [U]

## Bottom line for the plan

- Speed: our planned planner = #8 (preemptive, previous line) + #7 (reactive error override) + #11 (gain boost when off-surface).
  All three are a few lines on top of a variable-dwell scan_line. Literature reports 2x (#8) to 4-6x (#7), which sets expectations for the demo.
- Gains: our per-line keep-if-better rule = a cheap online version of #14/#17, scored with the #2 trace/retrace term
  and guarded by a ringing FFT check (#14/#16) and a model-based Ki ceiling (#15). AILA's 45-frame GA (#4) is the baseline to beat on cost.
- No existing open code does per-line speed plus gain co-adaptation; that combination plus the twin is our novelty claim (confidence medium: search was 7 min).
