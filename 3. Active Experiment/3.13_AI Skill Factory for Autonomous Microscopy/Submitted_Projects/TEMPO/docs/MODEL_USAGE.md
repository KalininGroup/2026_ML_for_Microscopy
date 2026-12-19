# Model usage

> 2026-12-17 integration: **no new API model call** was made (no key in that environment). The C2 compatibility fix used deterministic calibration code (0 calls). Interactive coding assistants (including Claude Opus 5.5 in the integration session) were used for engineering; their tokens were not logged and are reported as unknown. The table below is unchanged and complete for API calls.

**Model:** `claude-sonnet-5` (recorded in every `usage.json`) via the Anthropic Messages API. Request settings of the recorded runs: single user message, `max_tokens` 800–3500, `output_config.effort="low"` (default `FACTORY_EFFORT=low`).

**Measured vs estimated.** Token counts are *measured* (API `usage`). Dollar amounts are *estimated* = `input × $2/Mtok + output × $10/Mtok`, the formula of the project's original ledger. No billed amount is available, so `measured_cost_usd` is `null`.

## Recorded calls (Refined factory + pilot) — `results/model_usage.csv`

| Ledger id | Task | Candidate | Purpose | In | Out | Total | Est. USD | Stop |
|---|---|---|---|---:|---:|---:|---:|---|
| 2262dd7e | tem_autofocus | r1 | generation | 515 | 3500 | 4015 | 0.036030 | unknown (empty reply at the 3 500-token cap) |
| 00291336 | tem_autofocus | r2 | repair | 538 | 989 | 1527 | 0.010966 | end_turn |
| ddf12ef3 | tem_autofocus | r3 | repair | 1259 | 1185 | 2444 | 0.014368 | end_turn |
| 8071e314 | tem_autofocus | r4 | repair | 1937 | 917 | 2854 | 0.013044 | end_turn |
| 55ab9673 | eucentric_height | r1 | generation | 376 | 394 | 770 | 0.004692 | end_turn |
| 27634864 | center_c2_aperture | r1 | generation | 347 | 759 | 1106 | 0.008284 | end_turn |
| cfd562ab | center_c2_aperture | r2 | repair | 1003 | 572 | 1575 | 0.007726 | end_turn |
| 414c67d1 | center_c2_aperture | r3 | repair | 1088 | 293 | 1381 | 0.005106 | end_turn |
| 5ef02cff | find_particles | r1 | generation | 393 | 323 | 716 | 0.004016 | end_turn |
| 891e7b40 | find_particles | r2 | repair | 815 | 392 | 1207 | 0.005550 | end_turn |
| ff12d3fb | find_particles | p1 | parameter repair | 308 | 17 | 325 | 0.000786 | end_turn |
| 58d80e65 | find_particles | p2 | parameter repair | 416 | 17 | 433 | 0.001002 | end_turn |
| ab7e6c97 | raster_count | r1 | generation | 396 | 537 | 933 | 0.006162 | end_turn |
| 910dc7fe | raster_count | r2 | repair | 1030 | 543 | 1573 | 0.007490 | end_turn |
| **Total (14 calls above)** | | | | **10 421** in + **10 438** out | | **20 859** | **0.1252** | |
| pilot (1 call, separate) | eucentric_height | retry1 | bounded retry setting | 369 | 8 | 377 | 0.000818 | – |

The authoritative numbers are the CSV; the totals are recomputed by `python -m factory history` and asserted in the tests.

## Observations

* First drafts: height passed the numerical oracle; autofocus returned **no code** (reasoning/answer budget exhausted); C2, particles and raster failed known-answer cases. Repair prompts in the historical runs carried **human-written hints**, so these are *guided* repairs; the metadata marks them so.
* LLM calls per working kernel: autofocus 4, height 1, C2 3, particles 2 (+2 parameter calls), raster 2.
* The Control V4 phase used **no** generation or paid service (V4 `FINAL_REPORT.md`); there is no model usage to report for the V4 controllers.
* Live accounting in this repository: `CostLedger` reserves the worst-case cost (prompt length/3 tokens in + `max_tokens` out) before each request, refuses if the cap would be exceeded, and settles with measured tokens. Defaults: cap $2.00/run, ≤ 4 iterations/task.
* Expected live cost for `python -m factory run --all` with defaults: roughly the Refined total ($0.13) times the number of repair iterations; the cap bounds it regardless. This is a projection, not a measurement.
