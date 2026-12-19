# PotentialPilot

**Phase- and drift-aware autonomous 3D interaction mapping in dynamic FM-AFM**

Microscopy Hackathon 3 · Challenge 3.5 · CoPc on Au(111)

At matched 54.72 simulated seconds (4,364 commands vs 4,392 for fast raster), a fast serpentine raster produced 2.173 meV local interaction energy RMSE. PotentialPilot reached **0.514 meV (−76.3%)**, and beat a 155.16 s slow raster under a 180 s cap (0.986 meV) in just **27.07 s (0.620 meV)**. Across 5-seed stress tests at a 120 s cap, PotentialPilot ranked **#1 out of all 9 policies** under 1× noise (0.758 meV), noise + drift (0.681 meV), and severe 3× noise + fast 3D drift (**1.209 meV vs 2.132 meV slow raster, −43.3%; actual times 115.62 s vs 97.56 s under the common cap**).

## Reproduce

Use CPython 3.12 with a new environment, about 5 GB free disk and 8 GB available RAM. From this directory run the following commands.

~~~sh
python -m pip install -r requirements.txt
python download.py
python pilot.py --method fast_raw --cap 60
python pilot.py --method pilot --cap 60
python reproduce.py
~~~

The download script validates SHA256 and resumes a partial transfer when supported. Alternatively place the [Zenodo HDF5](https://zenodo.org/records/25105350) at `_tmp/verified/CoPc_Current_FrequencyShift_clean.h5`. No pretrained models or private services are needed. Single scans write command logs and arrays to `runs/fast`. The full run regenerates the reference, sensitivity checks, 171 benchmark experiments, leave-one-seed-out calibration, and figures.

- [All run scores](results/scores.csv) and [means with sample standard deviations](results/summary.csv)
- [Held-out interval coverage](results/coverage.csv)
- Figures under `artifacts/` after reproduction include `maps.png`, `trace.png`, `time.png`, and `stress.png`.
- The CLI accepts 30, 60, 120, and 180 second caps. Try `raster`, `fast_raw`, `fast_grid`, `fixed`, and `pilot` to isolate time, phase, active refinement, and online noise/drift adaptation effects.

## What is measured

The controller calls a stateful measurement function returning PLL drive shift and phase. It resets once at `(1, 1, 0) Å` without using the reset signal as a sample. It never reads diagnostics or equilibrium maps. The simulator alone queries the data during acquisition. The offline scorer uses a separately inverted 200 × 200 × 3001 volume. Each run logs command, time, action, readouts, and estimate. A hard time check precedes every command.

The fast backend uses trilinear lookup and fourth-order Runge–Kutta integration at steps up to 0.5 ms, implementing [TipVoxel dynamics](https://github.com/yunusedogan/TipVoxel/blob/7e7827567af4ac62e67e88ad788c1be5f5c39daa/docs/Probe_Dynamics.md). To verify exact fidelity against upstream TipVoxel 1.1 RK45, unpack the upstream repo to `_tmp/tip/TipVoxel-main/` and run `python plant.py` and `python replay.py`. Full 4,364-command replay agreed with upstream RK45 to `5.14e-8 Hz / 1.43e-8 rad`.

## Controller and controls

`PotentialPilot` adds four strictly observation-only physical mechanisms on top of the matched baselines:

1. **Online stationary noise probe (0.25 s)**: Six repeated 12 ms reads at `(0.7, 0.7, 0) Å` estimate empirical drive and phase noise, automatically selecting dwell (`12 ms` clean, `16 ms` moderate noise, or `25 ms` under severe 3× noise where phase sensitivity `c(dt)` peaks).
2. **2-state Kalman dual-channel observer**: Propagates the linearized cantilever phase + PI-PLL integral state `[phase, b]` and fuses both phase and drive via generalized least squares to recover equilibrium frequency shift before the PLL settles without propagating raw prior-step drive noise.
3. **Noise-smoothed curvature refinement**: At each of 12 heights (with a charged 180 ms Z-settling step and four Au corner anchors), refines cells with highest Gaussian-smoothed Laplacian curvature, avoiding noise-spike chasing.
4. **End-of-scan 3D drift registration (0.816–1.505 s)**: For budgets ≥ 45 s, revisits a 7×7 mini-frame and four Au anchors at `z = 0 Å` to jointly estimate 3D thermal piezo drift `(vx, vy, vz)` against the initial `z = 0, 0.2, 0.45 Å` layers and register every 3D voxel before noise-scaled thin-plate spline reconstruction and finite-amplitude Sader–Jarvis inversion.

| Name | Spatial rule | Readout / Observer |
|---|---|---|
| `uniform` | Row-major | 150 ms drive |
| `raster` | Serpentine | 150 ms drive |
| `df` | Gradient refinement | 150 ms drive |
| `gp` | Batch RBF GP UCB on absolute contrast | 150 ms drive |
| `slow_active` | Curvature refinement, denser near sample | 150 ms drive |
| `fast_raw` | Serpentine | 12 ms drive |
| `fast_grid` | Same fast grid | 12 ms single-channel phase estimate |
| `fixed` | Curvature refinement and height allocation | 12 ms single-channel phase estimate |
| `pilot` | Noise-probe adaptive dwell + smoothed curvature + 3D drift revisit | Dual-channel Kalman observer + noise-scaled TPS |

## Energy observables, far-field variation, and uncertainty

- `U(z)` is the Au-relative potential integrated from `z` to the upper limit (scored over 0–6 Å). The sparse estimate tapers to zero contrast at 7.5 Å, while the reference includes variations up to 30 Å. Clean U errors near 9.9 meV are empirical.
- `W(z) = U(z) - U(4 Å) - (4 Å - z) F(4 Å)` removes the far-field offset and force slope at 4 Å, measuring local energy relative to that tangent over 0–4 Å. Neither field is independent chemical ground truth; the Co minimum lies on the `z = 0` scan boundary.
- **Held-out empirical calibration**: Five-fold leave-one-seed-out (LOSO) calibration on disjoint 8×8 spatial blocks across seeds 2031–2035 yields **89.2% (noise), 89.1% (noise + drift), and 88.3% (severe)** coverage at nominal 90%, with mean half-widths of **0.97, 0.88, and 1.56 meV**.

## Attribution, Literature Grounding (Valency MCP) & Automation

The December 2026 hackathon entry builds on pre-existing public CoPc/Au(111) measurements, the TipVoxel simulator and Sader–Jarvis inversion. The controller, evaluation harness and reported replays are the hackathon work, as recorded in the development history.

- **Data**: Dogan, Y. E., Zahl, P., Altman, E. I. & Schwarz, U. D. (2026), [Zenodo 10.5281/zenodo.25105350](https://doi.org/10.5281/zenodo.25105350), CC BY-NC 4.0.
- **Simulator reference**: [TipVoxel 1.1](https://github.com/yunusedogan/TipVoxel) (PolyForm Noncommercial 1.0.0; not bundled).
- **Valency MCP literature audit**: `literature_audit.py` connects to `https://mcp.valency.io/` (Streamable HTTP MCP `2025-11-25`) via `list_sources`, `semantic_search_papers`, `get_paper_by_id`, and `export_papers_bibtex`, saving `results/valency_audit.json` and `results/valency_references.bib` (13 unique papers including two drift citations completed from archived search metadata). Key grounded references include Wang et al. (2024, *ACS Nano*, `10.1021/acsnano.3c11219`), Wagner (2019, *J. Appl. Phys.*, `10.1063/1.5078954`), Fukuma et al. (2011, *Rev. Sci. Instrum.*, `10.1063/1.3608447`), Welker, Illek & Giessibl (2012, *Beilstein J. Nanotechnol.*, `10.3762/bjnano.3.27`), and 3D SPM drift-compensation literature (`10.1063/1.3600453`, `10.1063/1.4738646`).
- **Automation**: `python agent.py` provides a guarded JSON-lines controller interface accepting `{"method":"pilot","cap_s":60}` (supports 30, 60, 120, 180 s caps), enforcing strict position/time bounds and emitting JSON receipts.


## Additional checks

After reproduction run `python ablations.py` for the separate 75-condition study and `python replay.py` for upstream validation. See [paired results](results/ablations.csv). The nine-policy comparison was frozen before these controls. Registration and smoothing controls reuse the original trace including revisit cost. Phase-only and fixed dwell rerun the controller with paired seeds and the same time ceiling. Adaptive paths can differ. The fixed 12 ms policy spends more commands and achieves lower mean W error in all three noisy conditions. No universal optimality is inferred.

| W RMSE in meV | Noise | Noise + drift | Severe |
|---|---:|---:|---:|
| Full | 0.758 | 0.681 | 1.209 |
| Disable registration | 0.743 | 0.789 | 2.214 |
| Zero spline smoothing | 0.769 | 0.699 | 1.292 |
| Phase only | 0.945 | 0.872 | 1.358 |
| Fixed 12 ms | 0.582 | 0.541 | 0.958 |

Run `python literature_audit.py --offline` after gate.py to compare the cached Valency evidence with Co and four ligand regions. Wang et al. measured CoPc on Ag(111) with a CO tip. Their reported energy scale serves as context only for Au(111). An optional live refresh requires VALENCY_API_TOKEN and may change the search results.

The editable brief and PDF use `python report.py` with doc-forge (set DOCFORGE_HOME to a checkout with the pipeline API), Python packages python-docx, pywin32 and PyMuPDF, Microsoft Word, Times New Roman for text and Arial for figures on Windows. The report uses Unicode and direct HDF5 slices. The pitch uses CosyVoice narration in my own voice, conditioned on a private reference recording. The recording, generated WAV inputs and model checkpoint are not included. OpenAI Codex assisted implementation, analysis and writing.
