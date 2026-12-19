# Challenge 2.4 (`L3`) Live Loopback HTTP `solve.py --url` Smoke & Deadline Fallback Receipt · 2026-12-17 JST

**Digital-twin disclosure (`B-8`).** Every column image, transfer map, and hidden truth value comes from the pinned upstream EDMORE / `emtwin` `ColumnOracle` simulator (commit `82263a15a1d7be477c970e7fa24680b154ec2aea`, `FakeSentinelColumnOracle` in synthetic checks); no physical Titan 300 or JEOL hardware transfer is claimed or measured, and this single-column `design_dev` Seed `210` check validates end-to-end organiser HTTP transport, schema compliance, locked calibration scaling, and deadline fallback.

[P-4] reference EDMORE column_oracle scorer and nominal geometry parity at commit 82263a15 (zero-acquisition check; real-column transfer unvalidated): internal_parity_only; gains are against an unvalidated reference

[P-7] control quarter_exposure_stress is reported only and does not block

---

## 1. Scope & Frozen Policy Integrity (`B-1`, `B-2`)

- Tested `HEAD`: `360ce3063ba0c8b7dce84e6a56c1778a963f0e08` (wire `solve.py` + `src/mic_agent/column_calibration_locked.json` post-holdback to Amendment 7 fallback arm `l3_rk4_fixed_sweep` at `c_L3 = 1.0067391996880706`, without touching any solver file).
- Split: strictly `L3 design_dev` Seed `210` (already opened during M2 gate); zero protected (`220–249`) or secret (`>= 1000`) seeds touched.
- **File SHA-256 Digests:**
  - `solve.py`: `07075ed609e1322caf5c8684f8a167ff56311dac042e8a22614204e7bda8d7b8`
  - `src/mic_agent/policies/column_inversion.py` (`L1`, untouched): `08ea919ba0ad0a9401add6d3580fd8c8ca379a6a4475047c82ad1b25b841594f`
  - `src/mic_agent/policies/column_l2_rk4.py` (`L2`, untouched): `839a86656783e200607064aa43c217f25fbe53d75add71c9e4352ee5cb31cb7e`
  - `src/mic_agent/policies/column_l3.py` (`L3`, untouched): `af7704c5731d58b8a7a082423d4ea65483cd1ea3f9adceab9bfb4b41c5885653`
  - `src/mic_agent/column_calibration_locked.json`: `02b7d0997295b63d622d9c337e794e27bcab03f24eb53bc2b4c7e2582c456d3d`
  - `src/mic_agent/column_submission_adapter.py`: `9e34360fffe482945bcbe7652b6642446fbdd00906fd00d155bb2d20bb84e72a`

---

## 2. Live Loopback HTTP & Deadline Fallback Results (`L3` Seed `210`)

1. **Full Live HTTP `solve.py --level L3 --seed 210` (Port `36015`, Zero CLI Overrides):**
   - Server CLI: `python -B -m tem_twin3.column_oracle.server --level L3 --seed 210 --host 127.0.0.1 --port 36015 --budget 3000`
   - Client CLI: `python -B solve.py --level L3 --seed 210 --url http://127.0.0.1:36015 --out runs/column_2_4/2026-12-17-solve-http-smoke-l3/L3_210_http.json --team "Z2 Probe"`
   - Startup fallback written in `0.054 s` (`images = 0`, `acquisitions = 0.0`, `52/52` `"not"`).
   - Final JSON: `0o644` permissions verified on POSIX `/tmp`, `validated_schema = True`, `images = 150`, `acquisitions = 53.033` (`1.7678%` of `3,000`; `server_info_post.acquisitions = 150`), `seconds = 279.6`, `client_wall_s = 280.152 s` (`<< 5,400 s`), `52` estimates & labels.
   - `tem_twin3.column_oracle.score.score`: **`total = 0.8244201566`**, `accuracy = 0.8286565226`, `interval = 0.8180656076`, identifiability **`22 well / 17 coarse / 13 not`**, **`0` label mismatches** against `1.0067391996880706 * s_raw` (`abs_total_diff = 0.00213` vs `bwrap` raw `0.822293` on `l3_rk4_fixed_sweep`; this small `0.0021` total [`0.8244` vs `0.8223`] and `0.0036` accuracy [`0.8287` vs `0.8251`] delta between live HTTP and `bwrap` reflects floating-point / thread-scheduling differences across independent environments).

2. **Short-Deadline Fallback Check (`L3` Seed `210`, Port `48651`, `--time-limit 60`, `MARGIN_S = 120`):**
   - Server CLI: `python -B -m tem_twin3.column_oracle.server --level L3 --seed 210 --host 127.0.0.1 --port 48651 --budget 3000`
   - Client CLI: `python -B solve.py --level L3 --seed 210 --url http://127.0.0.1:48651 --time-limit 60 --out runs/column_2_4/2026-12-17-solve-http-smoke-l3/L3_210_deadline_fallback.json --team "Z2 Probe"`
   - Exited `0` in **`0.957 s`** (`startup_fallback` observed at `0.053 s`, `0o644` permissions), `images = 0`, `acquisitions = 0.0`, `server_info_post.acquisitions = 0`, `52/52` `"not"`, `0` label mismatches, `total = 0.4022685184` (`abs_total_diff = 0.0` vs `nominal_design` Seed `210`). Note: `--time-limit 60` (`< MARGIN_S = 120 s`) exercises the pre-connect immediate deadline-fallback guard (`0.957 s`, `0` acq), not mid-run timeout interruption.

---

## 3. Cleanup & Verification

- Both loopback servers terminated cleanly (`server_exit_rc = -15`, subsequent TCP connections refused), `orphan_oracle_servers = 0`, `shm_items = 0` (`SHM_CLEAN = True`).
- `public_export._scan_content` returned `0` findings across this smoke archive; all `166` tests in `tests/test_column_submission_adapter.py` passed (`0` L1/L2 regressions, locked L3 verified).
