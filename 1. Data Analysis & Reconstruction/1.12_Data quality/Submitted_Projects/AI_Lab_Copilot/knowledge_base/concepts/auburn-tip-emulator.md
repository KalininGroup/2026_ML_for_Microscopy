# Auburn tip-degradation emulator (challenge 3.10)

Updated: 2026-12-15. Evidence: zip from the challenge's Box link (1,682,038,263 bytes, SHA-256 matches the
challenge text), extracted to `../HackathonNSF_ext/auburn/src` (outside the repo); test runs, profiling and
`scratches/Auburn_Tour.ipynb` headless run on PC 1, 2026-12-14. Package docs: `README.md`, `CHALLENGE.md`,
`NOTATION.md`, `workstreams/` in the zip.

## What it is
- **A physics simulator, not replayed data.** True surface `S` -> per-line grey dilation by that line's tip
  (`I = max_{u,v}[S(x-u,y-v) + T_y(u,v)]`) -> parachuting (feedback descent limit), drift with settling, tilt,
  bow, 1/f line offsets, sensor noise -> `height_trace`, `height_retrace` (nm). No lateral drift, no PID ringing.
- Code: `code/simulator/{surfaces,tips,twin}.py` (~800 lines, numpy only), `code/evaluation/` (harness,
  gated container, baseline, metrics, CLI `score.py`). 94 unit tests.
- Scans 1024 x 1024 at 1 or 5 nm/px; nominal tip sphere-capped cone R0 = 2 nm, 15 deg. Classes: clean,
  gradual blunting, abrupt fracture (radius step and/or plateau), double tip, debris pickup (10 catalog shapes).
  Onset in lines 103-921. 90 deg perpendicular rescan available (`rescan_perpendicular`).
- Scoring: lines from onset to first `p_deg >= tau` (tau at FAR <= 5 % on clean scans; missed or premature
  cost `n_lines - onset`), macro-F1 over 5 classes, post-onset R(y) RMSE (classes 1-2) and surface RMSE.
  Detector API: `step(y, row_trace, row_retrace) -> (p_deg, class_probs)`, optional `finalize()`; must be
  deterministic (causality audit replays with decoy lines).

## Package contents (gated-only branch)
- 150 train + 50 val scans as AES-GCM line streams (`data/gated/*/*.afmr`, public practice key); a row decrypts
  only after a prediction for the previous row is submitted. Label manifests in `data/release/*/manifest_*.json`.
- **No ground-truth `.npz`** (true surface, R(y), kernels). Hidden test (50 scans) is a separate blind-test zip
  (~420 MB, not downloaded) without `sample_source`/`sample_category`.
- Balanced 15 (train) / 5 (val) per class x pixel size. Sources: ~80 % analytic surfaces (beads, fibres, pores,
  bacteria, grating), rest afMLevel DNA and SimuScan images (source images not in the zip).
- Labels include all generation parameters and `first_observable_line` (median 0, max 141 lines after onset,
  train).

## Ground truth is recoverable (verified 2026-12-14)
For analytic scans, `generate_surface(category, seed=surface_seed)` + `tip_schedule(class, onset, **tip_params)`
+ `simulate_scan(seed=seed, confounders=Confounders(**confounders), line_rate_hz=...)` reproduces the gated
trace and retrace **bit for bit** (6 val scans checked; notebook section 10). So full truth exists for ~160 of
200 train/val scans, and unlimited new labelled scans can be generated.

## Running on Windows (PC 1, 2026-12-14)
- Runs in `microhack` (numpy 2.5.5 and scipy 1.18.1, the versions the package pins); only `cryptography`
  was missing, now in `environment.yml`. The package's own `setup_env.cmd` (micromamba + pinned runtime) is not
  needed.
- Run through `conda run -n microhack` / an activated env: direct `python.exe` crashes in `polyfit`
  (0xc06d007f), see [gotchas](../gotchas.md).
- Tests: 93/94 pass; the failure checks POSIX key-file mode 0o600, which Windows cannot set (harmless).

## PC 2 check (2026-12-15)
- Zip downloaded from the Box link: 1,682,038,263 bytes, SHA-256 `962f873a...977fd8` matches the challenge text.
  Extracted to a data drive outside the repo; `AUBURN_ROOT` (user environment variable) points at it, path in
  PC 2's `CLAUDE.local.md`. See [patterns](../patterns.md).
- Env: `cryptography` 51.0.1 (the package pins 48.0.1); decryption of the gated streams works.
- Tests: 93/94, the same POSIX key-file-mode failure as on PC 1.
- `python scripts/auburn_fast.py`: bit-identical; `dilate_rows` 1024^2 beads blunting 0.89 -> 0.05 s (17x), debris
  8.00 -> 0.29 s (28x), 20 numba threads.
- `scratches/Auburn_Tour.ipynb` headless: all 16 code cells pass, 15 figures, 126 s. `scratches/qexp_3_10_vs_1_12.py`:
  192 scans in 58 s.

## Speed (PC 1, 20 threads, 2026-12-14)
| step | original | with `scripts/auburn_fast.py` |
|---|---|---|
| `simulate_scan` 1024^2, 1 nm/px beads, clean / blunting / debris | 0.9 / 1.3 / 11.8 s | 0.6 / ~0.3 / 0.46 s |
| `dilate_rows` alone, debris tip (127^2 kernel) | 10.4 s | 0.37 s (28x) |
| stream + baseline detector, one scan, 5 nm/px / 1 nm/px | 11.4 / 1.8 s | 3.5 / 1.2 s |
| full val scoring in-process (50 scans) | ~5 min (est.) | 97 s |
- Hot spots: `twin.dilate_rows` (one full-image numpy op per kernel pixel, ~90 % of a scan),
  `twin._parachute` (Python loop over columns), `baseline.opening_1d` (`sliding_window_view` n x w temporaries,
  ~85 % of the detector). Decryption is negligible (0.09 s per scan).
- `auburn_fast.patch()` swaps in numba versions: same float64 operations, so **bit-identical** (asserted by
  `python scripts/auburn_fast.py`); dilation runs parallel over lines and skips kernel points whose row maximum
  plus kernel value cannot beat the line's current minimum (exact).
- The official CLI (`score.py run`) runs detectors in subprocesses without the patch.

## Baseline performance (val, tau from val)
Our in-process run reproduces the organisers' `workstreams/WP4_validation/baseline_t009_scores.json`: tau 0.855,
FAR 0, **38 of 40 degraded scans missed**, latency mean 409 / median 358 lines, macro-F1 0.10 (only clean and
one blunting class ever predicted). The baseline leaves large headroom.

## Spec facts that constrain the design (read 2026-12-15, PC 2)
Sources in the zip: `workstreams/WP1_challenge_spec/SPEC_challenge_3_10.md`, `WP2_digital_twin/NOTE_tip_models.md`,
`NOTE_digital_twin.md`, `WP4_validation/NOTE_evaluation_harness.md`.
- **No action channel.** The scored contract is `step(y, row_trace, row_retrace)` only; a detector cannot request
  the 90 deg rescan during the scored pass (`grep` of `code/evaluation/`: only `row_container.py` reads
  `scan_angle_deg`). The emulator supports angles 0 and 90 only. Active sensing is a separate demo, not a score.
- **Blind test strips `sample_source` / `sample_category`** from `scan_info`; a detector must not depend on them.
  Base images are disjoint between train and test. Test class composition is not disclosed.
- **Tau** is the smallest threshold with FAR <= 5 % on the 40 pooled clean train + val scans (at most 2 may
  trigger). A premature trigger on a degraded scan costs `N_y - y_0`, the same as a miss.
- **Latency floor:** 5 validation double-tip scans never exceed the 0.3 nm observability threshold and stay in
  the latency average. A recessed second apex or lobe only touches features taller than its recess, so
  visibility depends on scene relief (DNA 1-3 nm, bacteria up to 100 nm).
- Only `p_deg` and `class_probs` must be causal. `finalize()` returns `tip_radius_per_line` and `surface` and
  may use the whole scan. Radius RMSE covers classes 1-2 only, against `max(R, r_plat)`. Missing reconstruction
  is scored as nominal radius and the mean of trace and retrace.
- At 5 nm/px the nominal 2 nm cap is below one pixel; the kernel is cone-dominated.
- Gradual blunting: first changed line is `y0 + 1`, linear ramp to `R_max` in 10-35 nm; fracture 10-40 nm.
- Baseline failure modes (organisers' note): double tips leave the apparent radius unchanged; smooth scenes
  certify no radius; a scene whose features get blunter down the image looks like blunting (false alarms); the
  96-line window costs about 70 lines. Reference numbers: tau from train gives 16 valid / 1 premature / 23
  missed, median 184 lines, macro-F1 0.25, but 10 % FAR (fails the target). "Do nothing": median 384 lines,
  radius RMSE 17.6 nm, surface RMSE 3.9 nm.
- Train split surface mix: 132 analytic, 10 afMLevel (`DNA_supercoiling`), 8 SimuScan (`dna`, `bacteria`,
  `geometric`, `mixed`).

## License
The zip has no code LICENSE; only `data/*/attribution.json` (afMLevel data, CC BY 4.0). `scripts/auburn_fast.py`
mirrors the structure of `twin.dilate_rows`: check with the organisers before putting it in the public repo.

## Implications (inferred, not verified)
- Detection, not simulation, is the hard part; a learned or feature-based detector trained on regenerated and
  newly generated scans (fast paths: ~0.2-0.6 s per scan) is feasible within the hackathon.
- Double tips and debris (ghost features) are invisible to the baseline's radius statistic; trace/retrace and
  ghost-offset features are open.
