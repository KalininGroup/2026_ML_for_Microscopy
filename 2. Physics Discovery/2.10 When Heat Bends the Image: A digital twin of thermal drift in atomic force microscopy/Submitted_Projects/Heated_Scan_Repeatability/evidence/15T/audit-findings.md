# 15T chronology and equal-cost review

**The earlier reference visit keeps the second warning usable when a five-second response is required.** With the same fusion rule and per-schedule calibration, moving the visit from after row count 107 to 105 gained 205–242 actionable warnings per 512 simulated holders across four fault laws. At two seconds the differences range from −7 to +13. Response time determines whether the large benefit exists.

This work checks opportunities to act under the specified clock. It gives no evidence of a successful intervention or recovered image. A lab would need to measure response, actuation and settling times and establish how much remaining integration the task requires.

## Cases qualifying for action

Each entry counts holders out of the same 512. Columns are the four paired fault laws. No pooling. All rows use the fusion detector. Five seconds was the registered response, the other delays are descriptive rescoring of the same saved alerts.

| Schedule | Response (s) | Contact | Contact with lag | Continuous | Continuous with lag |
|---|---|---:|---:|---:|---:|
| cap107 | 2 | 402 | 391 | 362 | 331 |
| cap107 | 3, 5 or 6 | 157 | 155 | 146 | 139 |
| cap105 | 2, 3 or 5 | 399 | 384 | 367 | 344 |
| cap105 | 6 | 160 | 155 | 146 | 140 |
| cap104 | 2, 3, 5 or 6 | 395 | 382 | 363 | 345 |
| stop105 | 5 | 409 | 405 | 379 | 365 |
| uniform105 | 5 | 381 | 362 | 341 | 323 |
| tail105 | 5 | 188 | 163 | 186 | 161 |

At 5 s the nominated cap105 obtains 160, 155, 146 and 140 first-visit successes plus 239, 229, 221 and 204 second-visit successes. Cap107 loses every second-visit opportunity. Its 245, 236, 216 and 192 otherwise timely second alerts all lack enough lead. First-visit physical scores matched across all cap schedules. Separate calibration gives thresholds of 1.899921, 1.870306 and 1.832820 on cap107, cap105 and cap104. Relative to cap107, cap105 had 3, 0, 0 and 1 extra first alerts. The primary comparison combines timing and calibration.

**No unique optimum.** At five seconds a single 2 s internal pause on each visit outscored the nominated 200 short waits per visit on every law. These laws exclude extra restart bias from a long pause. The 104-row schedule matches 105 to within four cases per law and retains an opportunity at six seconds. For slow responders, 104 is a plausible fallback to validate. Its earlier timing sacrifices four extra late contact cases. This is a descriptive comparison without an independent claim about risk or superiority.

## Failure accounting for cap105 at 5 s

| Fault | Eligible holders | Ready | Before any evidence | More than 84 s late from onset | No alert |
|---|---:|---:|---:|---:|---:|
| Contact | 501 | 399 | 1 | 70 | 42 |
| Contact with lag | 501 | 384 | 2 | 73 | 53 |
| Continuous | 512 | 367 | 1 | 64 | 80 |
| Continuous with lag | 512 | 344 | 2 | 65 | 101 |

Eligibility is a separate ceiling. The final four columns sum to 512 for each law. Zero failures due to invalid fits or short lead on cap105 at 5 s. Eleven holders started at 231–232 s. Cap105 encounters no wholly affected contact in those cases. Cap104 also misses the four starts at 230 s. The continuous law can change a partially exposed visit, so all 512 holders have at least one opportunity on both schedules.

## Clock and audit record

All arms share 272 s, 19,267 addresses and 134.4 s total specimen integration. The common two-patch within-marker travel is 23.3408 µm. At 5 s, the remaining wall times at the next complete row are 17.6709 s on 107, 20.0459 s on 105 and 21.2334 s on 104. These include inter-row time. On 105 the remaining 17 rows contain 17.85 s of integration. The allowed response before losing the last qualifying row is 5.7125 s from the 238.1 s alert. The corresponding ceilings are 2.7125 s on 107 and 6.7125 s on 104. The published 100 s placeholder for first alerts is harmless for threshold flags. Actual first-alert lead at 5 s is 79.0439 or 93.2939 s.

The verifier matched manifest digests, 1,712 holder records, setup commitments, per-policy calibrated thresholds, prices, nominal releases, first affected visits, first alarms and action rules across 234 policies. All 6,226 released positive prefixes before the first changed visit matched the appropriate clean or quiet-lag control across all 39 scores. All 118 entirely unexposed holder–schedule–fault histories matched their control hashes. For the two retained holders, 108 raw presentation hashes matched and the largest discrepancy in reconstructed marker perturbations was below 1.0e−14 nm. Source review found no access to later sensor measurements or hidden onset in the online alert. This audit cannot reconstruct every unretained raw trace. No trial, simulation, model fitting or new threshold search ran.

The independent verifier passed on its first run in 0.3872 CPU s. Signed inputs and calculations are recorded in receipt.json. The prior plan and verifier are fixed by preaudit.sha256.
