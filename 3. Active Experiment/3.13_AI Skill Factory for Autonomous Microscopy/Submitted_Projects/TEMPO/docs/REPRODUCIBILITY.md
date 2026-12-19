# Reproducibility

## What can be reproduced offline (verified in this submission)

`./FINAL_VERIFY.sh` (or the individual commands) reproduces, with **no key and no simulator**:

0. `skills/` = release V5.1-public; `releases/V4`, `releases/V5`, `releases/V5.1-public` match their SHA256SUMS; V5.1 differs from V5 only in `center_c2_aperture.py`, and that file is byte-identical to the deterministic retarget of V5's file. V5 headline 0.979852 and 90/90 recomputed from the six raw sessions; V4 0.979848 vs V5 0.979498 on the shared groups.
1. `releases/V4/skills` byte-identical to Control V4 `integrated_skills/` (sha256 manifest in `experiments/control_v4/configurations/integrated.sha256`).
2. Every official score in 49 recorded V4 session files (46 valid + 3 observer-invalid) recomputed from per-seed runs (`success_rate / (1 + mean_s/300)`) — all agree to 1e-9.
3. The headline: mean of the four official group scores = **0.979848**; integrated checks **60/60 clean**.
4. All 12 recorded model replies of the Refined factory re-validated by the **current** sandbox with the **same verdicts** as recorded (oracle case counts: height 245, C2 126, particles 1848, raster 4335, autofocus 241).
5. Composition round trips: recorded kernel + adapter reproduces the recorded skill files.
6. The Refined token total (20 859 tokens, 14 calls, estimated $0.1252) and per-task development twin seconds (166.7 / 89.2 / 141.8 / 371.1 / 120.8) recomputed from the raw records.
7. `results/*` regenerated bit-for-bit by `python -m factory history`.

## What needs the simulator

Run in the 2026-12-17 integration environment (Linux aarch64, Python 3.13.18, packages of `requirements-sim.txt`) on both profiles: see `experiments/compat_20261217/` and `docs/COMPATIBILITY.md`. On your machine: `./setup.sh && ./FINAL_VERIFY.sh --sim` (and `--compat`).

Older notes:

* `evaluate --skills skills --first-seed 1 --seeds 3` — expect 15/15 official and clean passes (V4 group 1 recorded 0.9823; wall-clock seconds and exact images vary with host, caches and twin state).
* `generate / repair / run` — live model + twin.
* Seeds do **not** give identical frames across runs: the evaluator leaves Z and other state across preparations and corrections change the next start (V4 `LIMITATIONS.md`). Treat repeated runs as noisy.

## Pinned environment

Recorded experiments: macOS, Python 3.13.17, numpy 2.5.5, scipy 1.18.1, scikit-image 0.26.0, AutoScript TEM client 1.17.0 (full list: `experiments/control_v4/docs/versions.txt`); MLM3_Challenges `d6834ac13f300287f8173b1e04aa4e862eebc360`; EDMORE `82263a15a1d7be477c970e7fa24680b154ec2aea`; grader file sha256 `258397bc…` (`experiments/control_v4/configurations/provenance.json`). `setup.sh` re-creates this.

## Seed partitions

| Partition | Seeds | Use |
|---|---|---|
| development | 1–60 | factory learning; V4 used 1–30 diagnosis, 31–40 selection, 41–60 locked comparison; default dev 1–3, regression 41–43 |
| validation | 201–220 | frozen candidates only; never shown to a model (Refined run used 201–206) |
| final | 1001–1020 | **never used**; `check_seeds` refuses them |

## Determinism

Everything except the model and the simulator is deterministic: prompts are templated; `canonical_hash` is stable; oracles are fixed; promotion is a pure function. A live run stores prompt, reply, tokens, kernel, composed skill, grader JSON and diagnosis for every candidate so it can be replayed with `ReplayProvider/ReplayBackend`. Model sampling is not seeded by the API, so a fresh generation will differ from the recorded one.

## Cost basis

Tokens are measured (API usage); USD is `tokens × $2/$10 per Mtok` — the formula of the original ledger. No billed amounts are recorded, so `measured_cost_usd` is `null` everywhere.
