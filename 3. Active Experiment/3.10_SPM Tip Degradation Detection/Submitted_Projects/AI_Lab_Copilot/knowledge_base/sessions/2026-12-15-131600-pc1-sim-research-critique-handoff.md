# Session: PC 1 handoff - simulator v2, 1.12 research, overview critique, prior work

- Checkpoint: 2026-12-15T13:16:00+01:00
- Tool: Claude Code (session "HackT", PC 1), for the orchestrator session
- Task / plan: [scan co-pilot overview](../plans/2026-12-15-scan-copilot-overview.md) (unchanged by this session)

## Outcome

One self-contained summary of everything this session produced, for the orchestrator. All agent output is
filed in the KB pages linked below; agent claims are not re-checked unless marked "verified".

Done (between 13:00 and 13:16):
1. Git sync: PC 2's overview commits merged; pushed 33aa90c and 4d5ad04.
2. Simulator v2 code: `scripts/afm_loop.py`, `scripts/auburn_pid.py`. v1 `scripts/dt_feedback.py` unchanged
   (test bench and backup).
3. Research on the 1.12 quality score and noise: [quality score and noise](../concepts/quality-score-noise-research.md).
4. Nine critic reviews of the overview, one per section: [critique](../plans/2026-12-15-overview-critique.md).
5. Seven prior-work scouts with literature: [prior work](../concepts/prior-work.md) and 7 topic pages.
6. Three gotchas added to [gotchas](../gotchas.md).

Finished after the checkpoint (see the addendum): an Opus agent wrote `scripts/villarrubia.py` (numba Villarrubia blind tip
reconstruction: dilation and erosion, partial and full estimate, certainty map, `row_range`, `init_tip`,
bit-identical results). Result in the addendum.

Nothing in the overview was changed. The user has not decided which findings to adopt.

## Decisions and findings

### Simulator code (self-checks verified on PC 1, 2026-12-15)
- `afm_loop.py`:
  - Noise environment (white sensor noise, 1/f, 50 Hz vibration) is added before the controller; readout noise
    is added after the loop.
  - Controller: PI or PID with a filtered derivative and anti-windup (`Gains`, `Controller`, `NoiseEnv`,
    `run_loop`, `scan_line`).
  - With noise off, the PI matches v1's piezo PI to 1 pm. On a step the PID has lower RMS error than the PI.
- `auburn_pid.py`:
  - `enable(kp, ki, dt, noise_nm, seed)` / `disable()` wrap Auburn `twin._parachute` (twin.py:237, once for
    trace and once for retrace, before Auburn's noise).
  - Flag off: output bit-identical to official Auburn. Gain sweep: RMS 0.10 nm (high gain) to 2.0 nm (low gain).
- Known defects (simulator critic):
  - The three loops use different units and clocks, so they are not one world yet.
  - `afm_loop` is pure Python, about 130 s per 1024-line scan: too slow for training data.
  - No error saturation, so no parachuting or contact loss.
  - The `auburn_pid` update is incremental, so kp acts as an integral gain (type-2 loop).
  - Every line starts in perfect contact.
  - The vibration clock restarts every line, giving vertical stripes.
  - The `auburn_pid` noise RNG advances across scans, so output depends on scan order.
- Proposed fix: one numba loop with saturation, running on Auburn's `ideal` in nm; seeds from
  `SeedSequence(scan_seed)`.

### 1.12 quality score
- Nanosurf's data folder is "Roughness silicon": Sq is about 80-90 pm against a 25 pm noise floor, so the signal
  is only 3-4x the noise.
- Sensor noise enters before the PID. Lowering the gains lowers the image noise, so a score that only measures
  noise is beaten by low gains; it needs a tracking-error penalty.
- Drift and vibration are the same in trace and retrace, so trace/retrace agreement cannot see them.
- Reference-free candidates, ranked:
  1. FRC between even and odd lines, or between aligned trace and retrace.
  2. PSD channel capacity (Pruchnik, Sci. Rep. 2024; no code published).
  3. Slow-axis versus fast-axis statistics, plus the zero-lag excess of the height-height correlation.
  4. A noise sigma estimate (Immerkaer or MAD).
- Closest prior art: Liu/Proksch/Kalinin arXiv 2408.04055, a per-line trace/retrace reward for Bayesian
  optimisation, with MIT code (spmsimu, aespm). It has no SNR term. No paper applying FRC to AFM was found.

### Critique of the overview: shared themes
1. **Scope is about 2x capacity** (about 40-45 person-hours available). The transformer is on the never-dropped
   path, but PyTorch is unverified. Proposal: Villarrubia plus change-point detection is the guaranteed system;
   transformer go/no-go Wednesday 18:00; a cut list is in the critique.
2. **The 3.10 alarm should detect a tip change** (CUSUM on per-line features), not a quality drop.
   - The blind CSV has no radius column.
   - The reference sample class is stripped in the blind test.
   - A miss costs about 400 lines, so catching more scans counts for more than shaving lines.
   - Force p_deg to 0 for y < 103.
   - Calibrate tau on many generated clean scans. The test set has about 10 clean scans, so one false alarm
     means 10 % FAR.
3. **The 1.12 score should be reference-free**; keep reference SSIM only as the explanatory waterfall.
4. **Control should tune on the error channel plus a ringing term.**
   - Trace-retrace agreement is best for symmetric errors.
   - Decouple the loops: fixed or model-based gains, adapt speed only.
   - Compare against the best tuned constant speed.
   - Log the actions and freeze adaptation around tip events.
5. **Circularity and leakage.**
   - Use a seed split away from val.
   - Keep afMLevel data out of training.
   - Validate against independent truth.
   - State targets in official metrics: macro-F1 (baseline 0.10), missed count, latency with bootstrap CI, and
     radius RMSE as mean and median (12.07 / 9.58 nm).
   - "Every event within 150 lines" cannot be met: 5 val double tips are never observable. On its 2 hits the
     baseline already reaches 107 lines.
6. **Determinism:** deterministic CPU inference, no state across scans (it breaks the audit), and
   `score.py run --audit-cuts 5` on day one.
7. **Geometry:**
   - The context window must cover at least 2x the kernel half-width, about 130 lines at 1 nm/px.
   - Lobes pointing at rows not yet scanned add an unavoidable latency of |dv| lines (up to 40).
   - The 63 nm debris extent runs along the fast axis.
8. **LLM layer:** as planned it is a threshold rule in disguise.
   - Demo with a free-text goal and several actions, against a rule baseline.
   - Thin file-based MCP server with 4 tools: `get_status`, `wait_for_event(timeout_s)`, `set_goal`, `act`.
   - Confirm eligibility with the organisers.

### Prior work (reuse verdicts)
- **Tip reconstruction:**
  - No Python Villarrubia port existed (one is being written now). The original is public domain; Gwyddion is
    GPL, so we reimplement.
  - ColabBTR (MIT, torch): use as-is on crops for validation figures.
  - Vorselen 2016 (parabola fit to the sharpest peak) gives a per-line radius feature.
- **Tip-change detection:**
  - No causal line-by-line detector with damage classes exists. We build our own numba CUSUM.
  - ruptures is offline only: useful for checking labels and in `finalize()`.
  - Gordon 2020 (20-line windows plus LSTM) is the design for a learned leg.
- **Control:**
  - The preemptive speed law (Actuators 14:262, 2025) is almost our planned planner.
  - Ahmad 2014 reactive speed law as a baseline; Kohl/Schitter ringing-guarded auto-tune; Ando's dynamic PID.
  - Novelty: joint per-line speed and gain adaptation (medium confidence).
- **Simulators:**
  - No open package combines dilation, time-domain PID and artefacts.
  - Write our own spectral rough-silicon generator (about 1 h).
  - SimuScan (Nat. Commun. 2026) supports training on simulated data.
  - Noise floors are 30-350 pm.
- **LLM agents:**
  - Template: MicHack-2 H-025 (Claude plus FastMCP on the DTMicroscope AFM twin).
  - TEM Agent rules: predefined tools, text metrics, a glossary resource.
  - No prior project closes detect, decide, act.
- **Auburn and hackathon:**
  - Reuse `apparent_log_radius`, `RiseTracker`, `class_features`, the scoring helpers and `audit_causality`.
  - A numba `opening_1d` removes 85 % of detector time.
  - Baseline weaknesses: double tips trigger 0 of 10, smooth scenes, false alarms.
  - 2025 winners: digital twin plus closed loop plus interpretability.
  - No earlier tip-degradation project.

### Gotchas added
- The blind-test branch has no Auburn simulator or metrics code, so the detector must not import them.
- MCP SDK 2.x moved FastMCP: pin `mcp<2` or use the new import.
- scikit-image, `mcp` and `anthropic` are not in `microhack`.
- The Auburn code has no licence: ask before republishing.

## Evidence and validation

- Self-checks run by this session on PC 1, 2026-12-15 about 13:02: `afm_loop.py` passed (rc 0) and
  `auburn_pid.py` passed. `git diff` confirmed `dt_feedback.py` unchanged.
- The critic and scout findings are agent reports, not re-checked. [V]/[U] tags in the topic pages show what each
  agent read itself versus saw only as a snippet.
- Not verified: the deadline Thursday 23:59 EST; award eligibility; the PyTorch + numpy check on PC 2.

## Working state at checkpoint

- `main`, last pushed commit 4d5ad04. This file is committed with the next sync.
- `scripts/villarrubia.py` finished and committed (see the addendum).
- New code on PC 1 only; PC 2 must `git pull`.

## Handoff

Decisions for the user or orchestrator:
1. Which critique findings go into the overview. Highest impact:
   - the cut list and the transformer fallback;
   - the CUSUM tip-change alarm;
   - the reference-free 1.12 score;
   - targets in official metrics.
2. Who is Person A and who is Person B. The critique suggests A on PC 2, where PyTorch is.

Then write the milestone plan and ADR.

Concrete next steps proposed by the critics:
- Start the blind-test download.
- Run the PyTorch check on PC 2.
- Freeze the contracts: TipParams, render_tip, LineRecord, simulator step, tracker/event output, log format.
- Add a smoke test.
- Run the replay audit on day one.
- Generate training data from the official Auburn manifests.
- Port `opening_1d` to numba.
- Unify the simulator into one numba loop with saturation.

## Addendum 2026-12-15 about 13:25: `scripts/villarrubia.py` done

Self-check reran by the coordinating session on PC 1: "all checks passed", rc 0.
- API:
  - `estimate_tip(image, tip_shape, thresh, partial=True, row_range=None, init_tip=None, max_iter=200,
    height_step=None) -> (tip, n_refinements)`
  - `certainty_map(image, tip, thresh, height_step)`
  - `dilate`, `erode`, `opening`, plus `*_int` variants.
- Conventions match Auburn:
  - Arrays are [y slow, x fast].
  - Tip values <= 0, apex at the centre = 0.
  - Imaging I = max_u S(x-u) + T(u).
  - Heights are stored as int64 steps of (max-min)/10000.
  - Pass one fixed `height_step` when chaining segments.
- Bit-identical: two runs and 1 vs 20 numba threads give identical output. Chaining `row_range` segments with
  `init_tip` gives exactly the full-image tip.
- Accuracy (256^2, 1 nm/px, 0.05 nm noise, thresh 0.3 nm): every estimate is an outer bound. RMS error is 0.12 nm
  for the cone and the double tip, and 0.58-1.14 nm for the paraboloid (R = 4 nm). The double tip's second lobe is
  recovered (-1.87 vs -2.00 nm).
- Timing, 1024^2 with a 31x31 tip: partial 0.08 s, full 1.13 s, certainty map 0.15 s.
- Limits:
  - Deviation from the original: thresh is also used in the contact test, because noise otherwise carved 11 nm
    into the tip.
  - thresh must be about 6 sigma of the noise.
  - A single running estimate only shrinks, so it never shows blunting. Run it per segment and reset.
  - Not yet tested on Auburn scans or ColabBTR truth.
- Next step: per segment inside the CUSUM detector, using the residual `I - opening(I, tip_prev)` and the
  certainty-map coverage as features.
