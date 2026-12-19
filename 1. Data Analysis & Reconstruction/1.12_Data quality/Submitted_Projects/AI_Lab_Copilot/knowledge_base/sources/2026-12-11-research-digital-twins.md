# Source summary: AFM/STM digital twins, build or adopt

- Origin: web research by a Claude subagent, accessed 2026-12-11. Secondary summary;
  claims are Not verified by us unless stated. Items the agent itself marked unverified are flagged.

## Hackathon-provided material
- Digital twins page (https://kaliningroup.github.io/mic_hackathon_3/digital_twins/) lists four twins; only one covers SPM:
  DTMicroscope (UTK, "SPM and STEM libraries", notebooks), TEM-view (Northwestern, TEM/STEM, Python + MCP),
  EDMORE (HU Berlin, TEM/SEM), Virtual SEM Simulator (INL, API-driven challenges, automated scoring).
  Nothing says use is mandatory.
- Main page (https://kaliningroup.github.io/mic_hackathon_3/): hackathon 15-17 Dec 2026, challenges released 14 Dec,
  hybrid. Nanosurf is a sponsor and a Swiss site. No mention of AFM/STM or judging criteria.
- EDMORE v0.4.1 (https://github.com/ben-mengz/EDMORE, released 2026-12-06): desktop app with LLM assistant, twins for
  Thermo Fisher Titan 300 / Talos F200X TEM and ZEISS GeminiSEM 500 SEM; driven via per-twin MCP servers,
  AutoScript / SmartSEM-style APIs, Python workbench, GUI. Apache-2.0 (twin "has its own terms"). Unsigned Windows
  installer. Not relevant to SPM.

## Survey of SPM simulators

| Tool | Models | API | Install | Licence / state |
|---|---|---|---|---|
| [DTMicroscope](https://github.com/pycroscopy/DTMicroscope) | Replays a real dataset: scans, lines, arbitrary paths, point spectra. Artefacts: tip shape, double tip, PI feedback trace, scan-rate resampling | Python class `AFM_Microscope`; `run_server_afm` | Pure Python; not tested | MIT; last commit 2025-12-17 |
| [spmsimu](https://github.com/RichardLiuCoding/spmsimu) | Tip kernel, double tip, P/I gains, z and scan speed, drive/setpoint amplitude, phase map, trace/retrace; parachuting, oscillation. No noise/drift mentioned | Plain functions (`scan(...)`) | `pip install spmsimu` | MIT; last push Dec 2024 |
| [ppafm](https://github.com/Probe-Particle/ppafm) | Atomic-resolution HR-AFM with CO tips; also STM, IETS, TERS. No feedback or instrument behaviour | Python, CLI, GUI | `pip install ppafm` (CPU); Windows/OpenCL unverified | MIT; last push Oct 2026 |
| Gwyddion | Synthetic surfaces, tip dilation; static images | GUI; Python scripting unverified | Installer (unverified) | GPL (unverified) |
| [stm-sim](https://pypi.org/project/stm-sim/) | STM images from VASP charge densities, CC or CH; no feedback | Python | pip | MIT (unverified) |
| [PyAtoms](https://arxiv.org/abs/2412.18332) | STM images of 2D and moire lattices | PyQt GUI | Unverified | Unverified |
| Nanosurf Naio simulation | Naio 3.7 manual has section "Running the microscope simulation" | [nanosurf](https://pypi.org/project/nanosurf/) drives control software via COM (`nsf.SPM()`) | Already owned | Proprietary |

Caveats (from the agent):
- DTMicroscope README could not be fetched; details from source files. No noise or drift in `afm_artefacts.py`;
  synthetic data generation marked TODO. `base/stm.py` is a 30-byte stub: no STM twin.
- Naio manual PDF exceeded fetch limit; simulation section known only from a search snippet. Whether scripts can
  drive the simulation is unverified. Cheap to test locally.
- No open simulator combining feedback, noise and drift for STM was found; absence in a brief search, not proof.

## Recommendation (proposal, not a decision)
- AFM: adopt DTMicroscope (organisers' twin); spmsimu for a small hackable PI/tapping model. Do not build from scratch.
- STM: no adoptable closed-loop twin.
- First check: is the Naio software's simulation mode scriptable through `nanosurf`? If yes, instrument-identical API for free.
- Gaps a Naio owner could fill: (1) STM twin: exponential I(z), log-amp PI loop, tip crashes/changes, I-V and I-z
  spectroscopy; (2) noise, thermal drift, piezo creep/hysteresis calibrated on real Naio data; (3) adapter exposing
  the twin through the same `nanosurf` calls as the instrument; (4) sim-versus-real validation on HOPG, gold or a grid.
