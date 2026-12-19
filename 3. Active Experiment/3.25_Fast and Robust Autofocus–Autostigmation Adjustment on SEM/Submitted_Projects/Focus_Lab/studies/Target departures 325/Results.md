# Acquisition, clipping and loss of the target · 17 December 2026

Private follow-up. No released files changed. The SEM-FASTGym controller remains frozen. These are software results on eight previously examined EDMORE centres with 16 disjoint mixed starts per field, a new noise schedule and a 25-image cap. Reused centres are the eight analysis units. The 128 starts per policy are paired, not independent samples. The original acquisition study remains distinct from this one.

## Decision for this simulator

For a wide initial and final view, temporarily acquire the tuning frames at 500k and return to 250k. Prefer the classical baseline here on simplicity and cost. If the wide view is optional, start at 500k. If magnification must remain 250k, the next hypothesis to validate independently is reduction of display gain before acquisition. None of these is a recommendation for a physical microscope. Do not select among strategies using field identity or ground truth.

| View and policy | Reached | Exact stops /128 | Mean frames | Mean travel in grid units |
|---|---:|---:|---:|---:|
| 250k, agreement | 32 | 3 | 22.77 | 26.89 |
| 250k, classical | 26 | 4 | 18.73 | 21.45 |
| 250k, Y reversed | 25 | 4 | 20.09 | 23.42 |
| 250k, return veto | 32 | 3 | 22.38 | 26.47 |
| 250k, same two overhead frames | 29 | 3 | 23.19 | 24.80 |
| 250k, centre crop enlarged | 83 | 45 | 24.08 | 25.80 |
| Temporary 500k, agreement | 91 | 86 | 23.46 | 25.33 |
| Temporary 500k, classical | 92 | 87 | 22.37 | 22.91 |
| 500k throughout, agreement | 97 | 90 | 22.67 | 26.84 |
| 500k throughout, classical | 96 | 94 | 21.22 | 23.94 |
| 250k, half display gain, exploratory | 104 | 74 | 23.05 | 27.21 |

See means.csv, by_field.csv, paired.csv, audit_pairs.csv, gain_verified.csv. The temporary method adds an initial and final wide image, with up to 23 frames for tuning. Target = the same central focus reference and two hidden stigmator cancellations from the wide field for all arms, visible only to the evaluator. Largest shift of the narrow centre reference was 0.936 µm, below half a grid step. The acquisition budget excludes physical settling, dose and switching delays. The simulator reference may differ from an operator's preferred compromise over a specimen with height variation.

The temporary agreement policy cleared the prespecified wide-view criterion. Against the strongest fixed 250k comparators in the original protocol, the gain was 64.06 percentage points, positive on 7/8 fields, minimum +58.93 points when omitting one. Against digital zoom the gain was 32.03 points. Classical tuning with the same switch won by one stop and used fewer frames. Starting high with agreement reached four more stops with fewer requests, so temporary acquisition failed the optional-wide cost criterion. The separate exploratory half-gain setting reduced the gap to temporary agreement to 12 stops. Half gain won on the calibration grid (16/16 vs 0/16). No basis for assuming temporary zoom is optimal on a new field.

## What made the controller leave

Historical audit on fields 4–7, original low magnification. In the 16 cases that visited then left, the last departure was during refocus nine times, during stigmator search three times, on the final return three times and during a late probe once. The weak score ranked another visited point higher in 16/16. Seven still had enough requests to get back from their endpoint if an oracle told them where to go. See departures.csv and exits.py.

A one-line guard on the final return required both scores to improve. On the new 250k paths it gained one stop and lost another. On the 76,038 reused date-split Hitachi traces it lost 842, recovered zero and saved 0.062 frames on average. All losses were in volume 35. Keep the existing return. See hitachi.csv. These datasets and endpoints differ.

## Why changing acquisition helps

The 500k local peak condition passed in 7/8 fields, clearing the required five before navigation. At 250k none passed with delivered frames. Under matched geometry, sampling the same wide area at 776 rather than 388 yielded six positive margins, while binning those frames down to 388 reduced that to zero. Pixel scale, filtering and noise change together. See margins.csv for signed centre-minus-neighbour results and surfaces.csv for the six poses and centre.

The post hoc conversion audit reproduced 896 matched 250k frames and separated changes to the identical pre-display signal. Before clipping, 6/8 fields favoured the target over all six neighbours. Rounding alone preserved all six. Clipping alone eliminated all six. Only the bright end clipped. The other two fields, cubes and paper, already lacked a positive margin before clipping. This identifies a display-conversion mechanism inside the renderer, not a general law of SEM physics. In the separate half-gain intervention all fields improved in average exact stops over the default agreement policy. 73 paired wins and 2 losses. Gain was configured once before the first exposure. It cannot recover information in already clipped files. See conversion_summary.csv and gain.md. Half gain was not part of the frozen primary comparison.

## Evidence and follow-up

A.md, Independent.md, Critique.md, Cross.md and the two receipts document the independent design and cross-review. Both Claude responses reported claude-fable-5-2, xhigh was requested and not echoed. Claude reviewed the appended text only. Codex ran the tests. Protocol.md and lock.json precede scoring. conversion.lock and gain.lock are subsequent checks, not a preregistration of the whole investigation. See readme_checks.md for verification. The companion study includes an independent path decoder, trace replay and hash checks. The stored per-observation tables contain features and hashes with seeds, not the original pixels.

Next prefer a label-free policy choosing display gain versus magnification from information in the initial charged frame, with independent test fields and strong fixed baselines including always-high classical and fixed lower gain. Do not fit and claim confirmation on the same eight centres. Validate changes against a separate implementation if access permits. Diogo suggested sandbox testing but confirmed no reference settings during the event. No registration or additional outreach performed.
