# Development log

This file is the per-task log the challenge asks for: iterations, LLM calls, tokens, twin time, failed attempts
and final success. It is a reading guide to the raw records. Every number is regenerated from `experiments/` by
`python3 -m factory history` and checked by `./FINAL_VERIFY.sh`. Where nothing was recorded we write "unknown".

Model for every API call: `claude-sonnet-5`, Anthropic Messages API, one user message per call,
`output_config.effort = "low"`, `max_tokens` between 800 and 3500. Dollar amounts are estimates
(tokens x $2 / $10 per million); no billed amount exists.

## Phases

| Phase | Folder | What happened | Model calls |
|---|---|---|---:|
| P1 first factory ("Refined") | `experiments/refined_factory/` | the model generated and repaired numeric kernels for all five tasks | 14 |
| P2 height repair pilot | `experiments/pilot/` | one bounded retry setting proposed for a failing height measurement | 1 |
| P3 controller engineering ("Control V4") | `experiments/control_v4/` | we rebuilt autofocus, height, C2 and raster; 49 recorded twin sessions | 0 |
| P4 particle detector ("Vision V5") | `experiments/control_v5/` | new detector, 72 matched surveys, six integrated sessions | 0 |
| P5 benchmark compatibility, 17 Dec | `experiments/compat_20261217/` | public-main runs, C2 calibration and retarget | 0 |
| P6 TEMPO checks, 17 Dec | `experiments/tempo_20261217/` | all-seed runs of four skills on public main (seeds 19 to 60 added); recorded model replies re-run through the current factory on the public twin; STEM probe for C2; twin frames for figures | 0 new (replayed) |

## Summary table

| Task | LLM iterations (P1) | LLM calls (P1+P2) | Tokens in / out | Est. USD | Twin s (P1 / P3 / P4 / P5+P6) | Final success, historical | Final success, public main |
|---|---:|---:|---:|---:|---|---|---|
| tem_autofocus | 4 | 4 | 4 249 / 6 591 | 0.0744 | 166.7 / 282.1 / 54.2 / 330.3 | 18/18 | 60/60 |
| eucentric_height | 1 | 2 | 745 / 402 | 0.0055 | 89.2 / 378.8 / 62.2 / 198.0 | 18/18 | 60/60 |
| center_c2_aperture | 3 | 3 | 2 438 / 1 624 | 0.0211 | 141.8 / 324.3 / 68.0 / 677.4 | 18/18 (V5 file) | 60/60 (V5.1 file) |
| find_particles | 2 kernel + 2 parameter | 4 | 1 932 / 749 | 0.0114 | 371.1 / 182.0 / 261.3 + unknown captures / 32.0 | 18/18 | not measured |
| raster_count | 2 | 2 | 1 426 / 1 080 | 0.0137 | 120.8 / 71.4 / 115.0 / 774.1 | 18/18 | 60/60 |
| total | | 15 | 10 790 / 10 446 | 0.1260 | | 90/90 | |

Public-main counts cover all development seeds 1 to 60, one task at a time (raster: 61 runs over 60 seeds).
Twin seconds are skill run time inside the grader. Twin start-up and harness overhead are not included.

## Attempt by attempt (LLM phase)

Source: `experiments/refined_factory/records/full-01/<task>/<attempt>/` (request, proposal, usage, verdict).

| Task | Attempt | Kind | Tokens in / out | Verdict | Cause |
|---|---|---|---|---|---|
| tem_autofocus | 1 | generation | 515 / 3 500 | rejected | empty reply: the completion hit the 3 500-token cap |
| | 2 | repair | 538 / 989 | rejected | nested helper function, not allowed by the kernel grammar |
| | 3 | repair | 1 259 / 1 185 | rejected by oracle | repeated offset or exceeded frame budget on a known-answer case |
| | 4 | repair | 1 937 / 917 | accepted | 241 oracle cases pass; composed skill evaluated on the twin |
| eucentric_height | 1 | generation | 376 / 394 | accepted | 245 oracle cases pass |
| center_c2_aperture | 1 | generation | 347 / 759 | rejected by oracle | Y sign: wanted (-9, 9), got (-9, -9) |
| | 2 | repair | 1 003 / 572 | rejected by oracle | outlier case returned -0.00036 instead of 0 |
| | 3 | repair | 1 088 / 293 | accepted | 126 oracle cases pass |
| find_particles | 1 | generation | 393 / 323 | rejected by oracle | aspect-ratio boundary case |
| | 2 | repair | 815 / 392 | accepted | 1 848 oracle cases pass |
| | p1, p2 | parameter repair | 308 / 17, 416 / 17 | not adopted | F1 0.035 and 0.031 on seed 4 (frame error) |
| raster_count | 1 | generation | 396 / 537 | rejected by oracle | filter accepted a case that should be rejected |
| | 2 | repair | 1 030 / 543 | accepted | 4 335 oracle cases pass |
| eucentric_height (P2) | retry1 | bounded setting | 369 / 8 | promoted | 2/3 to 3/3; see `docs/REPAIR_TRACE.md` |

Repair prompts in P1 contained hints that we wrote after reading the failure. They are guided repairs and are
marked as such in the records.

## The same replies on the current public benchmark (P6, 17 December 2026)

Command: `python3 -m factory demo --live-twin --profile public --task <task>`. The model replies are the recorded
ones (no new API call); validation, oracle, composition, twin run with the official grader, diagnosis and
promotion are executed now. Records: `experiments/tempo_20261217/factory_loop_public/`.

| Task | Candidates | Outcome on public main (seeds 1-3) | Twin s |
|---|---|---|---:|
| tem_autofocus | c001 parse error, c002 forbidden syntax, c003 oracle | c004 evaluated: 3/3 clean, score 0.9806, promoted | 17.8 |
| eucentric_height | | c001 evaluated: 3/3 clean, score 0.9791, promoted | 19.2 |
| center_c2_aperture | c001, c002, c003 all rejected by the public-profile oracle | none reaches the twin (the kernel encodes the old walk target) | 0 |
| raster_count | c001 oracle | c002 not evaluated: the twin process failed on our 4 GB machine (classified `SIM_INIT_FAILURE`, an environment failure) | unknown |
| find_particles | not attempted | the survey frame does not fit in 4 GB | |

So two model-written kernels pass on the current benchmark inside our adapters, one is correctly rejected because
the benchmark changed, and two could not be run on the machine we had.

## Engineering phases (no model calls)

- Control V4 candidates and their failures (autofocus frame counts n9/n11 missed focus; height candidate A raised
  `ValueError`; median versus IRLS slope for C2): `experiments/control_v4/docs/`, `results/candidate_comparison.csv`,
  `results/failure_summary.csv`.
- Vision V5 detector study, including the seed-10 root cause (150 reference particles; after the size and shape
  gates only 63 survived, because broken contours changed area and elongation): `experiments/control_v5/ROOT_CAUSE.md`.
- C2 on public main: V5 file 0/9 (ends 0.2858 to 0.2866) to V5.1 file 24/24, then 60/60 over all development seeds (ends below
  0.0010): `experiments/compat_20261217/`, `experiments/tempo_20261217/runs/`, `results/compat_runs.csv`.
- STEM probe for a revision-independent C2 centre (negative): `experiments/tempo_20261217/c2_adaptive/`.

## What is not in the log

Token usage of the coding assistants used during engineering (not recorded). Twin time of the 72 isolated particle
captures (not recorded). Any live call through the current factory code (none was made).
