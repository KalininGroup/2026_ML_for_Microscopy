# Challenge 2.4 · Dual `L1 + L2` Loopback HTTP `solve.py --url` Smoke, Deadline Fallback & L2 Holdback Dashboard Receipt · 2026-12-16 JST

**Digital-twin disclosure (`B-8`).** Every column image, transfer map, and hidden truth value comes from the pinned upstream EDMORE / emtwin `ColumnOracle` simulator (commit `82263a15`, `FakeSentinelColumnOracle` in synthetic checks); no physical Titan 300 or JEOL hardware transfer is claimed or measured, and single-column `design_dev` checks serve purely as transport and contract verification.

[P-4] reference EDMORE column_oracle scorer and nominal geometry parity at commit 82263a15 (zero-acquisition check; real-column transfer unvalidated): internal_parity_only; gains are against an unvalidated reference

[P-7] control quarter_exposure_stress is reported only and does not block

---

## 1. Scope & Zero-New-Seed Discipline (`B-1`, `B-2`)

This release smoke check exercises the committed organiser entrypoint (`solve.py` + `src/mic_agent/column_calibration_locked.json`, L2 support wired at `3010a39`, verified at `fe26dee40b46e565a8a006c9bbf32cdfcedcd2c0`) over real HTTP loopback transport (`tem_twin3.column_oracle.server`) strictly on already-opened `design_dev` columns (`L1` Seed `11` and `L2` Seed `110`). Zero protected (`20–49`, `120–149`), `L3`, or `>= 1000` seeds were opened, and both frozen physics modules (`column_inversion.py` and `column_l2_rk4.py`) remained untouched.

---

## 2. Dual `L1 + L2` Loopback HTTP `solve.py --url` Verification

All three runs launched an isolated loopback `tem_twin3.column_oracle.server` (`mic_2_4_oracle` venv, `GET /info` + `POST /call` JSON with zlib/base64 `uint32` frames) and ran `python -B solve.py` (`mic_hackathon_3` venv) with zero `--arm`, `--calibration-factor`, or `--local` overrides:

1. **`L1 design_dev` Seed `11` (Default `gauss_newton_static_fisher_order`, `c_L1 = 3.3190313754546352`):**
   - Server CLI: `python -B -m tem_twin3.column_oracle.server --level L1 --seed 11 --host 127.0.0.1 --port 40075 --budget 3000`
   - Client CLI: `python -B solve.py --level L1 --seed 11 --url http://127.0.0.1:40075 --out runs/column_2_4/2026-12-16-solve-http-smoke-l1-l2/L1_11_http.json --team "mic3_team"`
   - Startup fallback observed on disk after `0.109 s` (`images = 0`, `acquisitions = 0.0`, `seconds = 0.0`, `18/18` `"not"`).
   - Final JSON: `images = 112`, `acquisitions = 39.598` (`server_info_post.acquisitions = 112`), `seconds = 201.1`, `client_wall_s = 201.433 s`, `18` parameters.
   - `tem_twin3.column_oracle.score.score`: **`total = 0.9047517453`**, `accuracy = 0.9106042194`, `interval = 0.8959730341`, identifiability **`12 well / 6 coarse / 0 not`**, `0` label mismatches. Matches the `19839c5` `--local` Seed `11` reference (`0.9047517705`) within `abs_total_diff = 2.52e-8`.

2. **`L2 design_dev` Seed `110` (Default `l2_rk4_static_fisher`, `c_L2 = 2.9134793674407256`):**
   - Server CLI: `python -B -m tem_twin3.column_oracle.server --level L2 --seed 110 --host 127.0.0.1 --port 43393 --budget 3000`
   - Client CLI: `python -B solve.py --level L2 --seed 110 --url http://127.0.0.1:43393 --out runs/column_2_4/2026-12-16-solve-http-smoke-l1-l2/L2_110_http.json --team "mic3_team"`
   - Startup fallback observed on disk after `0.161 s` (`images = 0`, `acquisitions = 0.0`, `seconds = 0.0`, `33/33` `"not"`).
   - Final JSON: `images = 140`, `acquisitions = 49.497` (`1.65%` of `3,000`; `server_info_post.acquisitions = 140`), `seconds = 230.3`, `client_wall_s = 230.882 s` (`<< 5,400 s` cap), `33` parameters.
   - `tem_twin3.column_oracle.score.score`: **`total = 0.8921774984`**, `accuracy = 0.9402960119`, `interval = 0.8199997281`, identifiability **`18 well / 4 coarse / 11 not`**, `0` label mismatches vs `2.9134793674407256 * s_raw` and `< 0.10 / < 0.50` thresholds.
   - **HTTP vs `bwrap` Seed `110` empirical comparison (`Rule 12` / `R-5`):** Prior `bwrap` reference (`307380c` scored with `c_L2`) gave `total = 0.8817915916` (`accuracy = 0.8757291321`, `interval = 0.8908852810`, `20 well / 12 coarse / 1 not`). Read-only adapter verification confirmed `NativeColumnPolicyEnv` and `ColumnInstrument` match bit-for-bit on `p0` (`0.0` diff), `sp` (`0.0` diff), `build_l2_design` (`140` frames, `design_frames_identical = True`), and the `774`-step / `140`-acquisition sequence (`0` rejected calls; `4` specimen-in, `136` specimen-out; `ht_offset_V` in `[-20, 0, 20] V`; `exposure_s = 0.01`, `binning = 8`). On Seed `110`, HTTP achieved smaller axial errors (`0.0347–0.4415 mm` vs `0.1492–0.9872 mm` in `bwrap`) alongside `1.568x–8.759x` wider `z_mm` calibrated sigmas (`1.1802–1.6438 mm`, classified `"not"`, vs `0.1567–1.0358 mm` in `bwrap`); because `solve.py` omits `policy_report` from the organiser submission JSON, internal stage-gate / thread-order branching on the frozen HTTP run was not logged.

3. **Short-Deadline Fallback Check (`L2 design_dev` Seed `110`, `--time-limit 60`, `MARGIN_S = 120`):**
   - Server CLI: `python -B -m tem_twin3.column_oracle.server --level L2 --seed 110 --host 127.0.0.1 --port 46315 --budget 3000`
   - Client CLI: `python -B solve.py --level L2 --seed 110 --url http://127.0.0.1:46315 --time-limit 60 --out runs/column_2_4/2026-12-16-solve-http-smoke-l1-l2/L2_110_deadline_fallback.json --team "mic3_team"`
   - Exited `0` in `0.297 s` (`startup_fallback` observed at `0.159 s`), leaving a schema-valid `33`-parameter nominal submission on disk (`images = 0`, `acquisitions = 0.0`, `seconds = 0.0`, `server_info_post.acquisitions = 0`, `33/33` `"not"`, `0` label mismatches, `total = 0.4156293008` with `0.0` diff vs Seed `110` nominal baseline).

4. **File Modes (`Rule 12` fail-loud note):**
   - Both `solve._write_initial` and `write_submission_json` invoke `os.chmod(..., 0o644)` and were verified to produce exact `0o644` permissions on a POSIX `tmpfs` mount; the shared workspace CIFS mount overrides permissions to `0o755`.

---

## 3. L2 Holdback Reviewer Dashboard Verification (`runs/column_2_4/2026-12-16-l2-holdback-dashboard.html`)

- Generated via `python scripts/build_column_2_4_dashboard.py --results bench/results/2026-12-16-column-2-4-l2-holdback/results.json --submission runs/column_2_4/2026-12-16-solve-http-smoke-l1-l2/L2_110_http.json --atlas-arm l2_rk4_static_fisher --out runs/column_2_4/2026-12-16-l2-holdback-dashboard.html`.
- Output size: `167,724` bytes; `mic_agent.public_export._scan_content`: `0` findings; external URLs: `0`; host-path regex hits: `0`; `node --check` on embedded `<script>`: exit `0`; verified rendered tokens include `49.50`, `3,000`, `1.65%`, `0.877`, `0.857`, and `0.899`.

---

## 4. Cleanup & Checksums

- **Cleanup:** Every loopback oracle server exited cleanly (`server_exit_rc = -15`, TCP connections refused afterwards, `0` orphan server processes, `0` detached worktrees). `L2 internal_holdback` (`fe26dee`) completed with `shm_clean_after = True` (`shm_leaked_after = 0`), and loopback HTTP `solve.py --url` does not allocate `/dev/shm/mic_column_*`; five empty `/dev/shm/mic_column_*` directories timestamped `12:17 JST` with no active column processes were present on the shared host and left untouched per `G-1`.
- **Tested `HEAD`:** `fe26dee40b46e565a8a006c9bbf32cdfcedcd2c0` (`solve.py` L2 wiring from `3010a39`)
- **File SHA-256 Digests:**
  - `solve.py`: `b606ef076a3107cc3f0f34848fc235e14403a404009ad46ddbc7e604cc5be025`
  - `src/mic_agent/policies/column_inversion.py`: `08ea919ba0ad0a9401add6d3580fd8c8ca379a6a4475047c82ad1b25b841594f` (frozen L1, untouched)
  - `src/mic_agent/policies/column_l2_rk4.py`: `839a86656783e200607064aa43c217f25fbe53d75add71c9e4352ee5cb31cb7e` (frozen L2, untouched)
  - `src/mic_agent/column_calibration_locked.json`: `8b3af55925b885d1fdceea1aeecbedd681d694338d918f23a7a87e4421821fe5`
  - `src/mic_agent/column_submission_adapter.py`: `95c3dc7f2740668d1778e4a45d97d6dc583a8e64e2097aeaa39ba160008c6b7c`
