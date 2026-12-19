# A fixed acquisition strategy beat the first-image rules

17 December 2026 · Private follow-up for Challenge 3.25 · EDMORE first-order software twin

**Decision.** Stop development of this two-way selector. Keep temporary 500k magnification with half display gain and classical sequential search as the leading fixed simulator benchmark for a wide initial and final view. Keep the existing SEM-FASTGym controller unchanged. The two environments have separate results and constraints. The combined setting with the neural controller was not tested here.

## What ran

Two previously unused lateral positions on each of eight known procedural specimen models. Eight matched starts at each position gave 128 cases. Count the eight specimen models as analysis groups. These positions are neither independent physical specimens nor a validation of hardware. Each controller had at most 25 acquisition requests. Temporary changes charged an initial default wide image, up to 23 interior images, and a final default wide image. The nominal reference was fixed at the wide view and hidden from the controller. Travel uses grid steps. Time, switching delays, beam damage and dose remain unmeasured.

| Policy | Exact stops | Mean requests |
|---|---:|---:|
| Wide default, classical | 19/128 | 19.97 |
| Wide default, neural agreement | 20/128 | 22.93 |
| Half display gain, classical | 86/128 | 22.98 |
| Half display gain, neural agreement | 82/128 | 23.70 |
| Temporary higher magnification, classical | 100/128 | 22.05 |
| Temporary higher magnification, neural agreement | 96/128 | 23.04 |
| Temporary higher magnification and half gain, classical | 107/128 | 21.90 |
| Sustained high magnification, classical, no wide bookends | 106/128 | 20.51 |
| First-image texture or noise-adjusted texture | 100/128 | 22.05 |
| First-image edge and clipping rule | 98/128 | 22.44 |
| First-image saturation rule | 81/128 | 22.52 |

See means.csv, hits.csv, verified.csv and pairs.csv. The 1,024 fixed paths use matched starts. The 512 adaptive decisions are selections from these paths, each recorded before evaluating the fixed alternatives. They are not additional independent trials. verify.py reconstructed actions, costs and image-based decisions. audit.py checked all 1,536 records separately and verified the input hashes.

## What the comparison can tell us

The primary texture selector always chose magnification. Its smallest centre-to-full energy density ratio was 0.552, above the locked 0.5 threshold. Do not lower that threshold after inspection. The edge rule chose gain 42 times, matching in expectation a random reallocation within sites. The saturation rule chose gain 62 times. None cleared the registered gates.

Even perfect retrospective choice between classical gain-only and zoom-only could give at most 109/128. Nine starts succeeded only with gain and 23 only with zoom. The ceiling exceeds the combined fixed method by 1.56 points, below the required ten. Without the grid, it is 96/112 versus 91/112, a 4.46-point gap, below the five-point continuation rule. This is a bound only on these two choices, starts and realized noise. It is not a bound on all possible controllers. See opportunity.csv, changes.csv and headroom.csv.

The fixed combination gained ten stops and lost three against zoom alone. Six of the seven net additional stops came from the calibration grid and one from paper. Omit the grid and the net gain is one stop. Neither universal superiority nor a new microscope algorithm follows. The comparison with sustained high differs by one stop, with the sustained strategy using fewer requests but returning a narrower image.

## Failure analysis

Combined classical visited 109 targets and stopped at 107. Both departures were on cubes. Nineteen misses never reached the target. Paper accounted for 15/21 misses, with only 1 visit and 1 successful stop in 16. Cubes had 11/16 successes and fracture 15/16. All five other models reached 16/16. One paper site had about 1% central edge occupancy and no saturated pixels in the starting views. This is a clue, not an explanation for all failures. The 21 missed cases stay in the reported denominator.

The next useful question is why paper fails to reach the target. On already logged trajectories, distinguish a missing directional cue from a surface with several preferred focal planes. If pursuing new tests, freeze thresholds first and reserve new scenes. Assess a narrowly defined remedy for low-information observations against combined classical and sustained high. Do not use specimen ID, hidden geometry or later labels to choose a route.

## Process

The independent proposal, code review and critique are in A.md, Independent.md, Critique.md and Cross.md. Both responses returned the requested Claude Fable 5.2, with xhigh requested and no provider effort echo. Claude reviewed appended text only. Its initial packet lacked the historical per-field half-gain breakdown, supplied in the cross-review before scoring. The matched combined arm and grid omission check addressed that critique. The code and scores were run locally by Codex. See Protocol.md, frozen.json, Recheck.md and the preserved failed preflight. There was no new access to Diogo's sandbox, registration, outreach, release or change to the original Git checkouts.
