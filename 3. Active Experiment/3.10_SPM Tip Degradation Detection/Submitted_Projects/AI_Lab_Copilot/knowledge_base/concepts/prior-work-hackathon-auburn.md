# Prior work scout: Auburn reuse, earlier Mic-hackathons, literature (2026-12-15, ~13:16)

Updated: 2026-12-15. Prior-work scout agent (PC 1, about 13:08-13:20, short web search). [V] = agent read the page, [U] = snippet only; not re-checked by us. Licences must be re-read before reuse in the public repo. Overview: [prior work](prior-work.md).

Legend: [V] read (file or page fetched), [U] snippet/search summary only. Effort = hours for us.

## (a) Auburn package: reusable parts (path root USER\PycharmG\HackathonNSF_ext\auburn\src)
No LICENCE file and no licence text anywhere in the package [V]; treat as challenge-provided code,
fine to use and modify for the hackathon, cite it, do not republish verbatim in the public repo
without asking the organisers (Mohtadin Hashemi, Auburn).

| # | What | Path | Verdict | h | |
|---|---|---|---|---|---|
| 1 | Data generator: `generate_surface(kind, seed)`, `tip_schedule`/`sample_tip_schedule(kind, seed)`, `simulate_scan`, `sample_confounders`, `sample_line_rate_hz` -> unlimited labelled scans incl. true R(y) and surface (bit-exact replay already verified in KB) | code/simulator/{surfaces,tips,twin}.py | USE AS-IS (training-set factory, with our numba patch scripts/auburn_fast.py) | 1-2 | [V] |
| 2 | `tip_kernel(state, px, hw)`, `support_radius_nm`, 10-entry debris catalog (`debris_shape_id`) | code/simulator/tips.py, WP2 NOTE_tip_models.md | USE AS-IS for tip-library / template matching of double-tip and debris lobes | 1 | [V] |
| 3 | `rescan_perpendicular` (90 deg rescan) | twin.py | IDEA ONLY for 3.10 scoring (no action channel), USE for the agent/1.12 demo story | 1 | [V] |
| 4 | Baseline feature extractor: `combine_channels` (min of trace/retrace kills parachuting), `upsample`, `cap_profile`, `opening_1d`, `apparent_log_radius` (per-line smallest non-fitting spherical cap, 3-54 nm ladder) | code/evaluation/baseline.py | USE AS-IS as one feature among many; replace `opening_1d` with numba (85 % of detector time) | 1 | [V] |
| 5 | `RiseTracker` (rolling q25 over 96 lines vs q90 of lagged history), `class_features()` (peak rise, rise/peak, rise speed, frac. lines w/o sharp top) | baseline.py | ADAPT: window 96 costs ~70 lines latency; swap for CUSUM/BOCPD on the same signal | 2 | [V] |
| 6 | Reconstruction helpers: `cone_sphere_kernel`, `erode_rows` (per-line Villarrubia erosion), `level_image`, `isotonic_increasing`, `radius_per_line`, `finalize` | baseline.py | USE AS-IS for the radius/surface RMSE outputs; only tune gains | 1 | [V] |
| 7 | Metrics: `predicted_onset`, `latency`, `false_alarm_rate`, `calibrate_threshold(target_far=0.05)`, `macro_f1`, `radius_rmse`, `surface_rmse`, `score_scans` | code/evaluation/metrics.py | USE AS-IS for in-process scoring/HPO loops | 0.5 | [V] |
| 8 | Harness: `run_scan`, `audit_causality`, `decoy_after`, `LineStream`; `NullDetector`, `PeekingDetector` (negative controls) | harness.py, reference_detectors.py | USE AS-IS in our test suite (causality audit is a judged property) | 0.5 | [V] |
| 9 | `blind_submit.py` -> predictions.csv (scan_id, file, sha256, degraded, predicted_class, onset_line, p_deg_max, p_class_0..4) | code/evaluation/blind_submit.py | USE AS-IS for final submission | 0.5 | [V] |
| 10 | Organiser baseline scores | workstreams/WP4_validation/baseline_t009_scores.json | USE as the comparison bar in slides | 0 | [V] |

Load-bearing findings:
- Blind-test branch strips `metrics.py`, `score.py` AND the simulator [V, README]. Our detector must not import
  `simulator.*` or `evaluation.metrics` at inference; vendor any kernel code we need (e.g. tip catalog) into our package.
- Baseline's documented failure modes [V, NOTE_evaluation_harness.md]: double tips 0/10 val triggered (same-sharpness
  second apex leaves apparent radius unchanged), smooth scenes (bacteria) certify no radius, scene features blunter
  down the image cause false alarms, 96-line window adds ~70 lines latency. Each is a concrete target for us.
- Class weights fitted on 61 triggered train scans with only 3 double tips -> class head gains from generated data.
- Fit script referenced (`agents/eval-1/checks/fit_baseline.py`) is NOT in the zip [V]; organiser governance docs
  (PLAN.md, DECISIONS.md, CLAIMS.md) are also absent.

## (b) Previous Microscopy Hackathons (Kalinin group, UTK/ORNL/PNNL)
- 2024 edition, Dec 16-17 2024, ~70-80 participants, ~20 submissions. Paper: Pratiush et al., "Mic-hackathon 2024",
  arXiv:2506.08423, also Mach. Learn.: Sci. Technol. (doi 10.1088/2632-2153/ae1f5d) [V abstract]. Code:
  https://github.com/KalininGroup/Mic-hackathon-2024-codes-publication, Zenodo 15579940 [U].
  1st: GANder (pix2pix AFM topography -> PFM domains) [U]; 2nd: AutoScriptCopilot (TEM automation, LLM) [U];
  one 2024 project: DL removal of tip-shape artifacts in AFM [U]. DTMicroscope digital twin was the key resource [U].
- 2025 edition (mic_hackathon_2, multi-site hybrid; organisers Kalinin, Duscher, Vasudevan, Y. Liu, Spurgeon et al.)
  https://kaliningroup.github.io/mic_hackathon_2/ awards [V]: Overall H-051 "Interpretable Digital Twins for
  Autonomous STEM Aberration Correction" (LLM log parsing + symbolic regression + RL, github.com/tyh0123/RL_STEM);
  2nd H-065 autonomous EBSD via latent-space mapping; H-068 TwinSpec (digital twin GIWAXS); H-064 RONIN;
  Best AFM/SPM (Asylum) H-035 ferroelectric domain walls; Best Interactivity (TRI) H-022 DeepScan Pro agent.
  Judging criteria not published; awards "based on judging scores and sponsor selections" [V].
  Pattern of earlier winning entries: digital twin + closed-loop autonomy + interpretability; physics-informed > black box;
  submissions = code repo + short video [V submissions page].
- 2025 AFM/SPM/agent submissions worth a look [V titles/links, U content]:
  - H-010 SmartScan (DTMicroscope + drift/PID-error model, LightGBM picks speed/res/force, claims 37 % faster);
    github.com/syedahmedkhaderi/smartscan-microscopy-hackathon-2025, no licence. IDEA ONLY (1.12 scan-param angle). [V]
  - H-061 IQ-X: AFM image-quality metrics tracked over time against SEM reference, flags double tip / HF loss;
    github.com/adityaraghavan98/IQ-X, no licence. IDEA ONLY for 1.12 metric list, 0.5 h to skim notebook. [V README]
  - H-025 Claude + MCP servers for AFM/STEM digital twins (github.com/JosepCru/Hackathon-2025_MCP-Server-With-Claude),
    H-016 MCP for FerroSIM + AFM twin, H-018 uStack multi-agent STM/AFM sim (github.com/blaiszik/microstack). ADAPT
    if we expose detector/sim as an MCP tool for the agent demo, 2-3 h. [U]
  - H-053 drift vs dynamics separation in AFM (github.com/yevhenbrych-blip/Aadershy-and-Yevling-Hackathon). IDEA ONLY. [U]
  - H-055 uncertainty-driven AFM line sampling with LLM guidance (Colab). IDEA ONLY. [U]
  - H-017 MARVL VLM reasoning dataset (MIT), claims tip/instrument artifacts; contents not confirmed. SKIP unless time. [V]
  - H-004 "Alexa for AFM" by Team Nanosurf (github.com/Corteleo/TeamNanosurf_AFM_STT) - 1.12 challenge owner
    Hector Corte-Leon's group; shows a direction Nanosurf works on (instrument API + natural-language control). IDEA ONLY. [U]
- No tip-degradation project in either edition [V 2025 list]; 3.10 is new ground, so a clear win over the
  organiser baseline is itself the story.
- KalininGroup/ofdspm (github): RF on 22 stats from height/amp/phase/ZSensor trace+retrace, ResNet18 and Barlow
  Twins on height; 5-level ordinal tip-wear labels; reward = trace/retrace consistency + sharpness + SNR. Authors
  call it incomplete, small data. No licence. IDEA ONLY: feature list (trace-retrace residual, entropy, skew)
  for our per-line feature vector, 1 h. [V README]

## (c) Public solutions or discussions of 3.10 / Auburn / Nanosurf 1.12
- None found (searches for Auburn tip-degradation digital twin, Nanosurf data-quality challenge) [U]. Nanosurf
  public tooling: `nanosurf` PyPI (instrument control) and `NSFopen` (.nid reader), Hector Corte-Leon fridayAFM
  data-mining post, 70k-image internal DB, no quality labels [V]. NSFopen: USE AS-IS if 1.12 gives .nid files.

## Literature
- Barker, Blowey, Brown, Sweetman, "Automated Scanning Probe Tip State Classification without Machine Learning",
  ACS Nano 18 (2024) 2384-2394, doi 10.1021/acsnano.3c10597, CC-BY, PMC10811750. Template matching: cross-correlation
  ratio (CCR) of the image vs a template of the ideal feature; Good/Bad threshold set on ~20 images; matches CNN
  accuracy without large labelled sets; needs repeating features. Use: CCR against kernel-dilated templates as a
  label-free feature; argument for physics/template over deep nets in slides. [V abstract+method snippets]
- Matsunaga, Fuchigami, Ogane, Takada, "End-to-end differentiable blind tip reconstruction for noisy AFM images",
  Sci. Rep. 13 (2023) 129 (bioRxiv 2022.09.24.509314, CC-BY-NC-ND preprint). Villarrubia BTR as a loss + regulariser,
  tip optimised by autodiff; robust to noise, detects double tips. Code github.com/matsunagalab/differentiable_BTR
  (Julia?, licence unchecked). Use: windowed tip estimate (last N lines) for class 3 double tip and radius RMSE;
  ADAPT 4-6 h, likely too slow per line, IDEA ONLY for finalize(). [V abstract]
- Villarrubia, "Algorithms for scanned probe microscope image simulation, surface reconstruction, and tip estimation",
  J. Res. NIST 102 (1997) 425; Tian, Qian, Villarrubia, Ultramicroscopy (2008) blind general tip shape. Basis of
  the Auburn baseline (cap certainty test = 1D BTR). Use: the full 2D certainty/outer-bound tip estimate on a
  rolling block of lines catches double tips that the 1D cap test misses. [U]
- Rashidi & Wolkow, "Autonomous SPM in situ tip conditioning through machine learning", ACS Nano 12 (2018) 5185
  (arXiv:1803.07059): CNN flags double tips on H:Si, 97 % on test, triggers conditioning. Closest "detect then act"
  precedent for the agent framing. [U]
- Gordon et al., "Scanning probe state recognition with multi-class neural network ensembles", arXiv:1903.09101
  (2019): ensemble CNNs for tip states incl. double tip; ambiguity persists even with agreed labels. [U]
- Sotres, Boyd, Gonzalez-Martinez, "Enabling autonomous SPM imaging of single molecules with deep learning",
  Nanoscale 13 (2021) 9193: judges image quality from a few scan lines rather than the whole image -> direct
  precedent for causal line-level quality (3.10 and 1.12). [U]
- Kocur, Hegrova, Patocka, Neuman, Herout, "Correction of AFM data artifacts using a CNN trained with synthetically
  generated data", Ultramicroscopy 246 (2023) 113666: synthetic-to-real training like ours (Auburn twin as generator). [U]
- Vekinis & Constantoudis, Micro Nano Eng 8 (2020) 100057: NN estimates tip-geometry effects using a certainty map. [U]
- Masud, Rade, Hasib, Krishnamurthy, Sarkar, "ML approaches for improving AFM instrumentation and data analytics",
  Front. Phys. 12 (2024) 1347648: review; source of the refs above. [V partial]
- Boonpuek & Felts, Beilstein J. Nanotechnol. 14 (2023) 1200: tip radius from circle fit at grating edges; fit
  RMSE rises with contamination. IDEA ONLY (grating surface scans: edge-curvature feature). [V]

## Suggested reuse order
1 simulator as data factory (+auburn_fast) -> 4/5 baseline features + change-point head -> 7/8 metrics+audit in CI ->
2 tip catalog templates (Barker-style CCR, double-tip lobe test) -> 6 reconstruction as-is -> 9 blind_submit.
