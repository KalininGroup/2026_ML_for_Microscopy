# Cold-start calibration failed under the 25-image cap

17 December 2026 · Private software experiment · 3.25

Keep the original controller frozen. No policy passed the test for adoption. See Protocol.md, frozen.json, screen.csv and the primary original_*.csv tables. This study uses EDMORE's first-order software renderer, with no live SEM connection. The reference setting is nominal central focus and zero residual stigmation. It need not maximize an image score or operator utility.

## Before testing

Claude Fable 5.2 was returned in both calls. Effort xhigh was requested, not reported. A.md and Independent.md are the independent designs. Critique.md and Cross.md are the cross-review. Claude used the appended evidence for the initial proposal and also opened prior simulation files and inventory excerpts in the critique. Claude did not execute the experiments. Both designs used finite differences. We selected the closed path that leaves the controller untouched, avoiding a displaced starting point for the neural proposal. The network output was not remapped.

The paid setup takes eight moves, observing nine frames including the one reused to start a 17-frame policy. Every frame costs one. Direction uses only relative known commands and image changes. Original, Y polarity flip and plain sequential search keep all 25 requests. Sham and negated controls take identical setup moves. On the old four development fields, feeding the correct direction to the gate achieved 34/128 exact stops vs 36/128 with it reversed. The sensitivity check failed. The new comparison is descriptive and cannot establish superiority of a direction rule. No exclusions or re-tuning.

## Held synthetic fields

Four previously unused field centres, two magnifications, 16 original signed starts each, one noise schedule. Count the fields as four units. Eight more mixed starts per field/magnification are sensitivity only. We verified all 1,152 paths including those mixed starts using stored feature observations and the same frozen policy. No other simulator or physical specimen was tested.

| Policy | Exact /128 | Mean requests | Mean travel in command units | Final mean L1 error |
|---|---:|---:|---:|---:|
| Original | 62 | 21.94 | 26.03 | 0.875 |
| Flip cue Y | 63 | 21.22 | 24.73 | 0.953 |
| Automatic | 52 | 24.38 | 26.55 | 1.141 |
| Plain | 56 | 20.58 | 23.64 | 0.984 |
| Sham | 49 | 24.65 | 27.24 | 1.086 |
| Negated | 45 | 24.51 | 26.93 | 1.234 |

Automatic lost 15 and gained 4 relative to the strongest baseline (flip) and improved on zero of four fields. On mixed starts automatic scored 25/64 vs original and flip 28/64 each and plain 30/64. A one-stop gain for flip in the primary runs is weak evidence. Do not transfer a Y flip to Hitachi.

The automatic map predicted 234/256 nonzero axis corrections correctly on the first bracket, up from 122/256. These paired directions within an episode are not independent. At 250k it reached the nominal target in the tuning phase in 24/64 starts and stopped there in 3. At 500k it reached it in 50/64 and stopped there in 49. See visits.csv for phase-specific counts; misses.csv includes the setup. The original controller reached it in 18 and stayed in 2 at 250k, compared with 60 and 60 at 500k. A post-run six-neighbour check in diagnosis.csv found at least one neighbour with higher mean directional energy in all four 250k fields, and none at 500k. This is consistent with a focus-score mismatch or simulation artifact. It is not proof of cause. Failing to reach the target remains common too.

## Existing SEM-FASTGym data

Additional descriptive check outside the held-field protocol. Replayed 25,346 starting points × three seeds × six arms with the existing date-excluded weights. replay_check.py independently decoded all 456,228 paths. Baseline actions match the saved records. Equal volume weights. Exact rates were 84.24% original, 78.76% flip, 77.53% plain, 63.23% sham, 57.54% automatic, 58.23% negated. Strict accuracy without simulated frames dropped from 72.45% to 40.22% for automatic. Original minus sham was 21.01 points, sham minus automatic 5.69 points. The policy with the estimate underperformed sham on all seven dates. The replay is static: the same position gives the same frame. The gap to sham reflects fewer available tuning requests in this environment.

Post hoc orientation_audit.py used only real frames. On a centred bracket at fixed nonzero stigmator errors, maps estimated far from focus (bracket midpoint at least 2.5 steps away, no overlapping frames) gave 50.06% correct axis signs vs 89.91% for the date-held-out map. This evaluator-only centred test cannot be used directly inside the policy. Near results share frames and are confounded. Do not infer independence from starts or volumes.

## Resume

From the workspace root, dot-source Handoff/environment.ps1. In this directory use the venv Python with -B for test.py and replay_check.py. evaluate.py holds the frozen hash check. To regenerate reports use verify.py and report.py on a private copy, retaining original records. The verifier replays from features, checks commands, budget, labels and outcomes, and observes initial network proposals. Artifacts under records/ contain seed, relative pose, feature vectors and image hashes, not raw frames. For new replications use a fresh sibling directory, keep the same input paths and compare hashes to frozen.json. Never rerun review.py just to resume.

Next investigate departures from the target on existing logs before attempting another policy. Separate physical image quality from exact reference recovery. Compare centre and neighbours on identical simulated texture at matched sampling and noise. Never feed true target or evaluation metadata to a candidate. Preserve all prior outcomes, including the failed sensitivity screen. No Diogo simulation, real apparatus, public release, or Git changes in this run.
