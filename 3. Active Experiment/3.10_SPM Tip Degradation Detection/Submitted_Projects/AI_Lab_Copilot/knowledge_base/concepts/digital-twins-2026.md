# Digital twins provided for Microscopy Hackathon 3 (2026)

Updated: 2026-12-14. Sources: https://kaliningroup.github.io/mic_hackathon_3/digital_twins/ (read 2026-12-14),
DTMicroscope repo `pycroscopy/DTMicroscope` commit `17245ba` (2025-12-17), local test run 2026-12-14.

## The four twins (official page)
| Twin | Instrument | Access | Relevant to us |
|---|---|---|---|
| DTMicroscope (UTK) | AFM + STEM; **STM is a stub** (`base/stm.py` is one comment line) | Python + Pyro5 server; Colab notebooks | AFM: yes |
| Seeing with Electrons / TEM-view (Northwestern) | TEM/STEM | MCP, Python, https://advanced-em.github.io/TEM-view/ | no |
| EDMORE (HU Berlin) | TEM/STEM, SEM | Desktop app + MCP | no |
| Virtual SEM Simulator (INL) | SEM | Web API, automated scoring, hidden ground truth | no |
The page states no registration, API keys or usage rules. The 2026 challenges are only on the Miro board
(access from 2026-12-14). No public challenge text was found.

## Other twins per challenge (subagent, public pages read 2026-12-14; not installed)
| Twin | Challenge | Access | Verdict |
|---|---|---|---|
| Asylum smartafm.com | 3.1 | REST + Bearer key; public client `smartafm.com/static/afm_client.py`; MCP connector. Physics twin (cantilever, force law, z feedback, Contact/AC). `Twin.image(..., hold=True)` steps line by line, per-line `error_rms`; also `force_curve`, `tune`, `sweep`, `schema()` | Usable <1 h after credentials (forum invite, then PM). ~4 s/line, ~17 min/256-line image: learn from line-level feedback. No public scoring harness |
| Auburn emulator | 3.10 | Only in the 1.68 GB Box zip; no public repo | Runs on Windows in `microhack`; see [Auburn tip emulator](auburn-tip-emulator.md) |
| TEM-view kit | 3.8, 1.9, 1.10, 3.7, 3.9 | Public repo, Node 20+ + Python; `align(tem, task)`; `evaluate.py sub.py --seeds 1-10` local, secret seeds on leaderboard; unlimited training via `tem.challenge(id, seed)` + `reveal()`. PolyForm Noncommercial | Usable <1 h (inferred). Baseline ~94 TEM, 0 corrector |
| EDMORE | 2.4, 3.11-3.13, 3.22-3.25 | Windows .exe v0.4.2, AutoScript-style API + MCP | TEM/SEM only |
| INL Virtual SEM | 3.2, 3.3 | Web API + Gymnasium env, hidden ground truth | SEM only |
| none | 2.10 | KalininGroup folder: README + `ThermalDrift.pdf` (suggested RC network C1-C2-C3 driving sensors and X/Y/Z drift, 16 refs). No code or inputs | Build ourselves |

DTMicroscope fit for correction challenges (subagent, in-process checks 2026-12-14):
- Verified: one modification per image, so no mid-scan tip change (splice rows for an onset). Backward trace
  flips the image but keeps the kernel, mirroring an off-centre tip (3.6 nm RMS fake trace/retrace mismatch):
  do not use DTM retrace as a tip-asymmetry signal.
- Ranked head start (inferred): 1.12 quality score (corruption library nearly ready) > 2.10 (add thermal RC
  model to `dt_feedback` drift hook) > 3.10 (synthetic pre-training only; official data decide) > 3.15, 2.7 >
  3.1, 1.23 (little value).

## How DTMicroscope works
- **It replays real data; it does not simulate physics.** The server loads a pre-acquired HDF5 (sidpy/NSID)
  dataset and returns crops, lines, paths or spectra from it, optionally corrupted by artefact models.
- Server: `DTMicroscope/server/server_afm.py`, a Pyro5 object `microscope.server` on port **9092**
  (STEM: 9091). The client is `Pyro5.api.Proxy("PYRO:microscope.server@localhost:9092")`.
- Arrays come back as `(list, shape, dtype)`. Rebuild them with `np.array(a, dtype=dtype).reshape(shape)`.
- **The server is optional.** `server_afm.py` is a thin wrapper around `DTMicroscope.base.afm.AFM_Microscope`;
  the same calls work in-process (`AFM_Microscope(data_path=...)`, then `setup_microscope`) and return numpy
  arrays directly. Tour notebook flag `USE_SERVER` switches modes; tested 2026-12-14, both give identical figures.
  Only one process can open the `.h5` (the twin opens it read-write), so in-process fails while a server holds it.
- Sample dataset: `DTMicroscope/test/datasets/dset_spm1.h5`, `Compound_Dataset_1`, 5 x 5 um, 256 x 256.
  - It is a real recording (file metadata, read 2026-12-14): Asylum Research MFP-3D, PFM mode, 2024-08-20,
    0.40 lines/s, integral gain 10. Sample material not named in the fields checked. So "clean" is not the true
    surface: it already carries that measurement's tip and feedback effects.
  - The twin emulates no specific instrument (`instrument_vendor = 'generic'`). Its flavour is Asylum: the
    `data/AFM/` files are from a Cypher (PMN-PT 2014, PTO 2017) or carry no model (PZT 2010), and `I` is divided
    by 1e4 "to make it comparable with real AR coeficient". Nothing in it is Nanosurf-specific.
  - `data_source='generate'` is an empty placeholder: the twin cannot make synthetic surfaces.
  - Channels: HeightRetrace, Amplitude1/2Retrace, Phase1/2Retrace, FrequencyRetrace.
  - Plus a "Response" point cloud with 198-point spectra and 8 signals.
  - More AFM data (PTO, PZT, PMN-PT, BEPS) in `data/AFM/*.h5`; STM data in `data/STM/stm_datasets*.h5`
    (contents not inspected).

## API (verified by local run 2026-12-14)
- `initialize_microscope("AFM", data_path=...)` and `setup_microscope(data_source="Compound_Dataset_1")` load data.
- `get_dataset_info()` lists channels, signals and units.
- `x_min`, `x_max`, `y_min`, `y_max`: scan extent in m.
- `get_scan(channels=[...], modification=None|[...], direction="horizontal"|"vertical", trace="forward"|"backward")`
  returns a full image.
- `scan_individual_line(direction, coord=<m>, channels=[...], modification=...)` returns one line at a real
  coordinate.
- `scan_arbitrary_path(path_points=[[x, y], ...], channels=[...])` returns the response along a polyline.
- `scanning_emulator(scanning_rate=...)` is a line-by-line generator.
- `go_to(x, y)`, then `get_spectrum()`, returns the spectrum at the probe position.
- Artefacts (`modification`, list of `{"effect": ..., "kwargs": {...}}`, from `base/afm_artefacts.py`):
  - `real_tip`: `r_tip`, `center`. Blunt or offset tip by convolution.
  - `tip_doubling`: `r_tip` list, `center` list, `length_coef`.
  - `real_PID`: `I`, `P`, `dz` (0 = contact, > 0 = tapping), `sample_rate`, `scan_rate`. Integral-gain feedback
    lag: low I blurs, high I rings.
  - Only the first effect in the list is applied (`_apply_modification` returns inside the loop), so they
    don't stack. Not verified as intended.
  - No noise, drift, creep or hysteresis models.
    - Checked in code 2026-12-14: AFM has no random term at all. The replayed data carries the original
      instrument's noise, but it is frozen: identical on every call, so averaging repeated scans removes nothing.
      `_generate_synthetic_data(noise_level)` is a stub returning None. The only randomness: `tip_doubling` without
      `center` draws random apex positions. STEM (`base/stem.py`) does add Poisson shot and detector noise scaled
      by dwell time.

### What the parameters mean (from `afm_artefacts.py`, checked by test run 2026-12-14)
- **Tip models are in kernel units, not metres.**
  - The tip is a 25 x 25 px Gaussian kernel on a 0..1 grid. On the 256 px / 5 um sample that window is about
    0.5 um, independent of scan size.
  - The Gaussian width is `w = 2*r_tip`, so `r_tip` 0.05 is sharp, 0.2 moderate, and 0.6 very blunt.
  - `center` is the apex position inside the window (default `[0.5, 0.5]`). Moving it shifts the whole image.
  - The image goes through grey-scale dilation on the 0..1-normalised image, with the kernel height scaled to
    the image's z range, then is rescaled back to metres.
- **`tip_doubling`** sums the Gaussians (`r_tip[i]`, `center[i]`), weighted by `length_coef[i]` and normalised.
  The ghost is faint in the image. The RMSE of 27-51 nm vs clean on the sample is **almost all a constant z
  offset**, not shifted features (corrected 2026-12-14, see "Using the twin for training data"). Pixels within
  about 12 px of the edges are affected by the `-1` padding.
- **`real_PID`:**
  - Each line is resampled to `sample_rate/scan_rate` points (defaults 2000 Hz / 0.5 lines/s).
  - Integral memory is `buffer_length` (40), with an effective gain of `I/1e4`, scaled to match Asylum
    Research's I.
  - The tip never goes below the surface (`max(trace, ...)`). `dz` in metres adds a constant offset.
  - Sample RMSE vs clean: I=1 8.7 nm (lag), I=10 5.3 nm (best), I=50 7.4 nm (ringing). Raising `scan_rate` to
    3 Hz pushes I=10 to 8.4 nm. These runs used `dz` = 5 nm, and 5.0 nm of each figure is that constant offset.
    With the mean removed: I=1 6.2, I=3 3.4, I=10 1.6, I=30 2.1, I=50 4.9 nm.
  - With `dz` = 0 there is no ringing: the `max()` clamp stops overshoot, and the error only falls as I rises
    (6.0 nm at I=1, 0.4 nm at I=50). In the tested range (I up to 50) an optimum in I appears only for `dz` > 0.
- **Stacking workaround:** import `scanning`, `tip_doubling`, `real_tip`, `real_PI` from
  `DTMicroscope.base.afm_artefacts` and chain them on the clean `get_scan()` array on the client side.
  Add noise yourself.

## Using the twin for training data
Measured on PC 2, 2026-12-14, with `scratches/dtm_probe.py` (arguments: data folder, output folder) on
`dset_spm1.h5` HeightRetrace (256 x 256, 19.6 nm/px, z range 104.9 nm). DTMicroscope `17245ba`.

- **The server is not needed.** The artefacts are plain functions on any 2D array:
  `scanning(img, real_tip(...))`, `scanning(img, tip_doubling(...))`, `real_PI(img, ...)` from
  `DTMicroscope.base.afm_artefacts`. `AFM_Microscope(data_path=...)` loads a file in-process in 0.16 s and
  returns the same array as the server. A Pyro round trip costs about 260 ms per image (list serialisation).
- **Speed per 256 x 256 image:**
  - `scanning` (numba): 4.2 ms, about 240 images/s.
  - `real_PI` (Python loop, 4000 samples per line): 7.8 s, about 460 images/h.
  - A numba port of `PI_trace` takes 18 ms in-process and reproduces the original to 4e-23 m. Use the shared
    one: `scripts/dt_server.py::patch_artefacts()` (see "Performance"; PC 1 built the same fix independently).
    The probe script carries its own copy only for this measurement.
- **Little real data.** The pip install ships no data. The repo has `dset_spm1.h5` plus 16 files in `data/AFM/`
  with a `HeightRetrace` image (PMN-PT, PTO, PZT ferroelectric films, 256 x 256, one 256 x 128) and one BEPS
  spectral image. That is 17 height maps of one sample class; variety has to come from synthetic surfaces,
  crops and augmentation, or our own scans. `data/STM/*.h5` (74 MB each) not inspected.
- **Label leaks and non-physical parameters to handle before training:**
  - The tip is defined relative to each image, not in nm. The kernel is always 25 x 25 px, and its height is
    the image's own z range. One spike pixel that doubled the z range cut the effect of `r_tip` 0.2 from
    2.8 to 1.5 nm RMSE elsewhere in the image. The same `r_tip` is a different physical tip on every image.
  - `tip_doubling` divides the kernel by `sum(length_coef)`, so its peak is below 1 and the whole image drops
    by `(1 - peak) * z range`: -50.4 nm for two equal tips, -25.7 nm for `[1, 0.3]`. Mean removed, the
    difference to clean is 4.6 and 9.1 nm (3.9 and 4.3 nm away from the edges). A close pair
    (centres 0.45 and 0.55) leaves 0.13 nm: not detectable.
  - `real_tip` is a pure dilation (output never below input). `r_tip` 0.05 changes this sample by 0.03 nm, so
    it is effectively "no artefact"; 0.2 gives 2.5 nm, 0.6 gives 7.9 nm.
  - An off-centre `center` is a rigid image shift (`[0.9, 0.5]` is 10 px along array axis 1) plus about
    1.5 nm residual. Against an unshifted ground truth that reads as 16 nm RMSE.
  - `real_PID` adds `dz` as a constant offset. The fast axis is array axis 0.
  - So level or mean-subtract every image, input and target, before training. Otherwise a model can read the
    artefact class from the z offset alone.
- Missing from the twin: noise, drift, creep, hysteresis, line offsets, tilt. Add these in our own code: `scripts/dt_feedback.py` now adds noise, drift and line offsets (see "Noise options") and a physical tip (see "Synthetic data and physical tip"); creep, hysteresis and tilt not yet.

## Starter tasks in the notebooks (`notebooks/AFM/`, Colab badges)
- 0: basic functionality.
- 1: imperfect probe. Recover the true image from tip artefacts; the clean scan is the ground truth.
- 2: PID tuning. Identify and tune the I gain from trace/retrace.
- 3: sparse scanning. Scan every n-th line or a path, then reconstruct (biharmonic inpainting baseline).
- 4: deep kernel learning, structure-property (active learning).
- `notebooks/Static Problems/`: loop fitting, SHO fitting, cathodoluminescence (static datasets).
These match 2024 starter challenges. Whether 2026 reuses them is Not verified (see Miro).

## Running locally on Windows
- Deps: `pyro5 sidpy pynsid scifireaders numba` plus the repo (`pip install <clone>` or
  `pip install git+https://github.com/pycroscopy/DTMicroscope.git`). In `environment.yml` since 2026-12-14 (pinned `17245ba`).
- **Start the server with `python scripts/dt_server.py`** (repo root, env activated). Our launcher fixes two
  upstream problems: the `run_server_afm` entry point uses `nohup` and fails on Windows, and `real_PID` is slow
  (see "Performance" below).
- Pass an absolute `data_path`. The notebooks' relative path only works from inside the repo.
- Loading opens the `.h5` read-write and changes one byte (offset 21, HDF5 status flag, 1 to 0; seen on PC 2,
  2026-12-14). The DTMicroscope clone then shows `dset_spm1.h5` as modified in `git status`. Harmless.
- Tested 2026-12-14 in a throwaway venv (Python 3.12, numba 0.68.1, sidpy 0.12.9): load, all scan types,
  spectra and all three artefacts worked.

## Implications (proposal)
- The AFM twin is a fair test bench for control and analysis code; swap the real Naio in behind the
  same calls later.
- No STM twin is provided. That gap matches our STM simulation background; see
  [digital twin research](../sources/2026-12-11-research-digital-twins.md).

## Performance (measured 2026-12-14, PC 1, `scripts/dt_server.py` vs upstream server)
| Call | Upstream | With launcher |
|---|---|---|
| `get_scan`, 1 channel, no modification | 0.3 s | 0.3 s |
| `get_scan`, 6 channels | 1.7-1.9 s | same |
| `real_tip` / `tip_doubling` | 0.4-0.5 s; first call per server 5-7 s (numba compile) | 0.3-0.4 s (compiled at startup) |
| `real_PID` | **10-21 s** | **0.4-0.6 s** |
- **Cause of the `real_PID` cost:** upstream `afm_artefacts.PI_trace` is a pure-Python loop that does `np.roll`
  and `np.sum` on the 40-sample integral buffer for every sample. Each line is resampled to
  `sample_rate/scan_rate` = 4000 samples, so 256 lines make about 1M iterations. Time scales with
  `1/scan_rate`: 10.1 s at 0.5, 5.6 s at 1, 2.9 s at 2 lines/s.
- **Fix:** `scripts/dt_server.py::patch_artefacts()` swaps in a numba ring buffer with a running sum, about
  40x faster. Output matches upstream to within 1e-15 m; an equivalence check runs on every patch. It also
  re-jits the tip kernel `scanning` with `cache=True`, because upstream recompiles it in every process (about 6 s).
- **Client-side calls need the patch too:** code that calls `real_PI` / `scanning` directly, such as the notebook
  stacking cell, runs in the notebook kernel, not the server. The tour notebook's setup cell calls
  `patch_artefacts()`. Section 6 went from 18 s to 0.2 s; the patch costs about 3 s per kernel and about 9 s on a
  PC's first run, while numba writes its cache.
- **Remaining cost:** about 0.3 s per channel is Pyro5 serialising each array as a Python list
  (`serialize_array` uses `tolist()`). Request only the channels you need.
- **In-process mode avoids that cost:** tour notebook sections 1-8 took about 5 s in-process vs about 22 s via
  the server (PC 1). In-process setup takes about 11 s instead of 4 s, because the kernel loads the dataset itself.
- After a DTMicroscope update, check whether upstream fixed `PI_trace`, then drop the patch.

## Feedback resampling and variable scan speed (2026-12-14)
- Upstream `resample_trace` uses `scipy.signal.resample` (Fourier, periodic), not linear interpolation as its
  docstring says. At sharp edges it adds Gibbs ringing before the feedback loop: on a synthetic 50 nm step
  the tip rises 3-6 nm before the step, the plateau overshoots to 57.6 nm, and flat areas dip below baseline.
  It also treats each line as periodic, so lines with different end heights ring at the ends.
- `scripts/dt_feedback.py` (`pid_line`, `pid_scan`): same controller, but linear upsampling, variable tip speed
  along the line (`speed` per pixel, same line time) and each pixel averaged over its dwell time. Self-check
  in `__main__`. Upstream has one constant `scan_rate` per call and no way to vary speed within a line.
- On `dset_spm1.h5` the difference is small (I sweep, dz 5 nm: within 0.4 nm, best I = 20 for both at 0.5
  and 2 lines/s): the recorded topography has no pixel-sharp steps. It matters for synthetic data with sharp
  edges (steps, atomic terraces). The RMSE includes the 5 nm `dz` offset, which dominates near the optimum.
- The twin's 2 kHz controller clock is 50-1000x slower than real digital AFM controllers (loop rates of
  ~100 kHz to MHz; closed-loop Z bandwidth single to tens of kHz). Treat `I`, `buffer_length` and
  `sample_rate` as effective parameters, not hardware values. Naio loop rate: not verified.
- **Raising the clock alone is not more realistic.** Upstream gains count per sample: at I = 20, 40-sample
  buffer, the tracking error (dz removed) drops from 1.12 nm at 2 kHz to 0.10 nm at 20 kHz and 0.06 nm at
  100 kHz. Scaling `I` by (2 kHz / f)^2 and `buffer_length` by f / 2 kHz gives exactly 1.12 nm at every clock,
  so only the loop's strength per second matters. The real limit is the Z piezo, which upstream doesn't model.
- **Upstream's controller is a windowed double integrator,** not a PI: every sample it adds
  `I/1e4 * sum(last 40 errors)` to the height. It is stable only because of the "tip never below surface"
  clamp; without the clamp it diverges for I >~ 50 at any clock (tested).

## Z-piezo model (`scripts/dt_feedback.py`, 2026-12-14)
- `pid_line(..., f0=<Hz>, zeta=0.1, vmax=0, Ki=<1/s>, Kp=0, sample_rate=1e5)`: a real-time PI controller
  (position form, `Ki` in 1/s) drives a damped second-order piezo (resonance `f0`, damping `zeta`, optional
  slew limit `vmax` in m/s). Without `f0`, behaviour is upstream's (with linear resampling).
- Recorded height = piezo position (what the Z sensor reports). Error = z - surface - dz, linear
  (contact-like deflection), no surface clamp. In this mode `I`, `P` and `buffer_length` are ignored.
- Use a realistic clock (`sample_rate` 1e5). Gains are per second, so results don't depend on the clock
  (100 vs 400 kHz: 0.003 nm). A full 256 x 256 scan takes 2.9 s at 100 kHz and f0 = 10 kHz.
- **Stability:** pure integral control on the piezo is stable only for Ki < 2 zeta w0 (Routh). Reproduced for
  f0 = 1 kHz, zeta = 0.05 (limit 628/s): stable at 0.95x, diverges at 1.1x. Below the limit the piezo barely
  changes the error (it matches an ideal actuator), so the resonance mainly caps the usable gain.
- On `dset_spm1.h5` (100 kHz, f0 10 kHz, zeta 0.1, limit 12.6k/s): RMSE 1.17 nm at Ki 100/s, 0.14 nm at
  1000/s, 0.06 nm at 5000/s. A real Naio scan should be much worse than that, because the twin has no noise,
  so the twin is too optimistic until noise is added.
- Self-checks in `__main__`: flat surface settles at surface + dz, more Ki tracks steps better, Routh limit,
  clock independence, plus the earlier resampling and speed checks.
- Not verified: real Naio values for f0, zeta, Z range and slew rate. Look them up before fitting real data.

## Noise options (`scripts/dt_feedback.py`, 2026-12-14)
- The DTMicroscope AFM twin has no noise: it replays the recorded scan, identical every call. Noise is
  added in `dt_feedback.py`; all options default off (output then bit-identical to before, checked).
- `pid_line(..., loop_noise=<m>, sensor_noise=<m>, rng=<seed or Generator>)`:
  - `loop_noise`: white detector noise (std per controller sample) added to the error the controller sees,
    in both modes (ideal path: `pi_trace_noisy`, a copy of `pi_trace_fast` with noise, clamp on the true
    surface; `dt_server.pi_trace_fast` is unchanged). The loop low-passes it to its bandwidth and pixels
    average it: 1 nm loop noise gives 0.033 nm recorded std (piezo, Ki 1000/s, 100 kHz) and 0.088 nm
    (ideal path, defaults), on a flat surface.
  - `sensor_noise`: white Z-sensor noise, std per recorded pixel, added after feedback (std = value, checked).
- `pid_scan(..., drift=(vx, vy, vz), pink=<m>, line_jump=<m>, line_jump_p=1.0, rng=...)`:
  - `drift`: vx along the line and vy across lines in pixels/s, vz in m/s; time = line index x line time +
    time in line (constant-speed pixel times). x/y move where the tip samples the surface (bilinear);
    vz is added to the surface, so the loop tracks it. Checked: ridge shifts 32 px for expected 31.5,
    y and z drift as expected.
  - `pink`: std of 1/f noise on the recorded height, one FFT-shaped series over the whole scan in scan
    order (correlated across lines). Spectrum slope -1.00 checked.
  - `line_jump`: random per-line z offset (std), applied to each line with probability `line_jump_p`.
- Demo on `dset_spm1.h5` (256 x 256, piezo mode 100 kHz, f0 10 kHz, zeta 0.1, Ki 1000/s): RMSE vs the
  twin's clean scan 0.138 nm clean (4.4 s); with loop noise 0.1 nm, sensor 0.05 nm, pink 0.05 nm, line
  jumps 0.2 nm and no drift 0.257 nm; adding drift (0.02 px/s in x and y, 2 pm/s in z) gives 6.3 nm (5.0 s),
  because the image shifts ~10 px over the 512 s scan. RMSE against the undrifted image is the wrong
  metric once drift is on.
- Not verified: realistic magnitudes for the Naio (detector noise, drift rates, line jumps). The demo
  values are guesses.

## Synthetic data and physical tip (`scripts/dt_feedback.py`, 2026-12-14)
- `pid_scan` / `pid_line` take any height array (m, `scan[x, y]`, lines along axis 0); no DTMicroscope data
  needed. `dt_feedback` now imports with numpy, numba and scipy only: `pi_trace_fast` moved there from
  `dt_server.py` (which imports it back for the upstream patch; equivalence check unchanged). Checked: importing
  `dt_feedback` loads no DTMicroscope module.
- Units: the feedback works in pixels (drift px/s, relative speed). State nm/px and line time when generating
  synthetic data that should match real scans.
- `tip_dilate(surface, dx, dy=None, R=10e-9, half_angle=20)`: sphere-capped cone in metres (apex radius `R`,
  cone half-angle in degrees, pixel sizes `dx`, `dy` in m), grey dilation of the true surface; apply it before
  `pid_scan`. Replaces upstream's unit-free tip for synthetic data. Self-checks: flat surface unchanged; a
  needle images exactly the inverted tip (anisotropic pixels); a 100 nm step broadens by H tan(theta)
  (37 px vs 36.4 expected); a smooth wave with curvature radius >> R is unchanged.
- Single tip only (no double tip). Not verified: real Naio tip parameters.
- `pid_scan(speed=..., trace=...)`: `speed` may be 2D (scan's shape, 1 = nominal pixel dwell
  1/(scan_rate * pixels per line)), so line times differ per line; 1D keeps every line at 1/scan_rate.
  `trace="backward"` scans each line right to left (retrace); drift times follow speed and direction.
  Self-checks: 2D ones = constant, 2D equal rows = 1D, retrace of the mirrored surface = trace, lag trails
  in the scan direction. Bar pattern, speed 1x -> 20x diagonal, I = 30: error 2.06 nm top-left vs 6.93 nm
  bottom-right.
- `time_ramp_speeds(n, m, v_start, v_end)` -> (forward, backward) 2D speed maps for a joint trace/retrace
  scan (line 0 fwd, line 0 bwd, line 1 fwd, ...) whose speed rises linearly in time. Path coordinate
  s = 0..2nm px; v = v0 + a t gives t(s) = (sqrt(v0^2 + 2 a s) - v0) / a; each pixel gets 1 / (t(k+1) - t(k)).
  Self-checks: monotonic in time order, ends at v_start / v_end, total time = distance / mean speed.
- Limitation: forward and backward are separate `pid_scan` calls, each with its own clock and with the loop
  restarting at every line. Drift and 1/f noise therefore don't run continuously across the interleaved
  passes. To fix: pass per-line start times into `pid_scan` (not done).
- Tour notebook section 5e: the time ramp 1x -> 20x on a synthetic sample made from the TU Braunschweig logo
  (`scratches/data/tu_braunschweig_logo.png`, Wikimedia Commons, public domain, trademark: keep out of public
  deliverables), trace and retrace, vs constant speed at the same total time (91 s), with error maps.
