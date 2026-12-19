# Prior work: what exists, what to use, what to adapt

Correction 2026-12-15: some novelty claims here are refuted or softened; see [novelty claims re-check](novelty-claims-recheck.md) (FRC on AFM exists, channel capacity predates Pruchnik, joint speed+gain adaptation exists commercially).

Updated: 2026-12-15. Summary of seven prior-work scouts (PC 1, short web and code search, papers and READMEs read
where marked [V]). Not re-checked by us; licences to be re-read before anything enters the public repo. Context:
[overview](../plans/2026-12-15-scan-copilot-overview.md), [critique](../plans/2026-12-15-overview-critique.md).

| Topic | Page | Bottom line |
|---|---|---|
| Tip reconstruction | [tip reconstruction](prior-work-tip-reconstruction.md) | No Python Villarrubia port exists; original is US-gov public domain, Gwyddion copy GPL, so reimplement (numba, about 6 h: partial estimate plus certainty map). ColabBTR (MIT, torch) usable as-is on crops for val figures. Vorselen 2016 peak-parabola radius = cheap per-line feature. No learned tip estimator with code exists. |
| Tip-change detection | [tip-change detection](prior-work-tip-change-detection.md) | No causal line-by-line tip-change detector with damage classes exists (code or paper). Own numba CUSUM on z-scored per-line features, reference lines 0..102. ruptures (BSD-2) offline only: label checks, finalize(). BOCPD reference: hildensia (MIT, now torch). Gordon 2020: 20-line windows + LSTM, AUROC 0.96. |
| Quality metrics | [quality metrics](prior-work-quality-metrics.md) | Closest prior art: Liu/Proksch/Kalinin arXiv 2408.04055 (BO tuning, per-line trace/retrace reward, MIT code spmsimu/aespm); lacks an SNR/information term. scipy covers PSD, coherence, FRC, HHCF. `frc` package (two_frc) usable. Pruchnik ICC has no code. No AFM FRC paper found. NIQE/BRISQUE: skip. Nanosurf has no image-quality optimiser. |
| Control | [control](prior-work-control.md) | Preemptive speed law (Actuators 14:262, 2025) is almost our planned planner; reactive law Ahmad 2014 as baseline; Kohl/Schitter ringing-guarded auto-tune; dynamic PID (Ando). AILA GA gain tuning needs 45 frames. No code adapts speed and gains together per line (novelty, medium confidence). |
| Simulators | [simulators](prior-work-simulators.md) | No open package combines dilation, time-domain PID and artefacts; ours already covers more. Write own spectral rough-silicon generator (1 h). Reimplement Gwyddion line-noise recipes. SimuScan (Nat. Commun. 2026) supports sim-to-real training. Noise floors 30-350 pm. |
| LLM agents, MCP | [LLM agents](prior-work-llm-agents.md) | MCP SDK 2.x moved FastMCP (`mcp.server.mcpserver.MCPServer`); pin `mcp<2` or use the new import. MicHack-2 H-025 (Claude + FastMCP on DTMicroscope AFM) is the template. TEM Agent rules: predefined tools only, text metrics, glossary resource. No prior project closes detect-decide-act on an event. |
| Hackathon, Auburn | [hackathon and Auburn](prior-work-hackathon-auburn.md) | Blind-test branch has no simulator or metrics: the detector must not import `simulator.*`/`evaluation.metrics`. Reuse baseline features (`apparent_log_radius`, `RiseTracker`), helpers and `audit_causality`; numba `opening_1d` (85 % of time). Auburn has no licence: ask before republishing. 2025 winners: digital twin + closed loop + interpretability. No earlier tip-degradation project. |

## Consequences proposed for the plan (not decided)
- Guaranteed 3.10 path: Auburn baseline features + Vorselen radius + autocorrelation ghost feature into own CUSUM;
  numba Villarrubia per segment for radius and certainty; ColabBTR on crops for figures. No transformer needed for
  a first strong number.
- 1.12 score: Liu/Proksch per-line reward as baseline, plus FRC / PSD information term (own scipy code).
- Control: implement preemptive and reactive speed laws as baselines; claim only joint per-line speed+gain.
- Agent demo: adapt H-025, close the loop on tip events.
