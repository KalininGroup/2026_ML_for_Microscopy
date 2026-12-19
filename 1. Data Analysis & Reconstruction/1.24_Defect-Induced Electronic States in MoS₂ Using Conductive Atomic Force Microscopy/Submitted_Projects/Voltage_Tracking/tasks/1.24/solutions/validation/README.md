# 1.24 · Can the tracker distinguish motion from replacement?

**Keep assignment for repeat current measurements on the first field.** The new tracker distinguished visible replacements from motion in simulation. The scans alone cannot confirm physical identity when a replacement looks identical.

## Blind synthetic test

The [protocol](protocol.md) fixes one identity mapping across an entire movie. A hit requires both repeat positions within four pixels. Pair F1 balances missed pairs and false claims. Higher is better. The synthetic reference detects peaks and links them greedily. It is separate from the assignment method used on the measured field.

| Method | Pair F1 | Moved sites retained | Visible replacements correctly separated | Blank movies with false detections |
|---|---:|---:|---:|---:|
| Reference | 0.8098 | 0/11 | 11/11 | 0/3 |
| Discovery | 0.9152 | 11/11 | 0/11 | 0/3 |
| Tracking | 0.9460 | 11/11 | 11/11 | 1/3 |

Only tracking passed both event requirements. Neither candidate met the 0.9810 F1 target. Tracking made seven identity switches and produced 16 extra tracks. Its F1 lead over discovery was 0.0308. The 95% resampling interval across 25 scene groups runs from −0.0446 to +0.1001, so the ranking remains uncertain. Excluding replacements after scoring reverses the order, with discovery at 0.9896 and tracking at 0.9426. This diagnostic leaves the original ranking intact.

**Identical pixels** admit two explanations. The same three sites may move, or other sites may replace them. Both candidates continued all three tracks. Those predictions score 1.000 under motion and 0.512 under replacement. The ambiguous case was excluded from ranking. An independent landmark could test drift. Resolving indistinguishable replacements requires a separate identity measurement.

[Counts and scores](aggregate.csv) · [Paired differences](differences.csv) · [Subset checks](sensitivity.csv) · [Identical images](limits.csv)

## First field

Both methods accepted 45 of the same 82 historical pairs. Discovery accepted three more. The table compares only the 45 shared pairs, matching by scan and historical site. Lower mean absolute repeat disagreement is better.

| Trace method | Error in nA |
|---|---:|
| Assignment | 0.090205 |
| Local | 0.098980 |
| Discovery | 0.100576 |
| Tracking | 0.103018 |
| Raw | 0.105735 |

When rejected pairs use raw readings, assignment still leads tracking on the full trace. The return scan favors tracking after refitting. Neither direction establishes physical continuity. Keep the existing 22 usable settings per site. The second field stayed reserved.

[Current curves](../tracking/evidence.html) · [Trace and return comparisons](../tracking/README.md) · [Discovery](../discovery/README.md)

## Verification

Run `python3 check.py` here to check both frozen predictor hashes, recompute F1 and differences from exported counts, and compare the matched trace rows. The local control differs between exports by 4.66 × 10⁻¹⁰ nA on one pair. This has no effect at the displayed precision. The other controls agree exactly.

The independent reviewer froze 30 inputs and 31 label sets before seeing candidates on 17 December 2026. The freeze manifest SHA-256 was `54bde477f6167db343946e3afee3608fb34b19471b2d8004d60f4c8eeb3d61cc`. An initial import failed before inference. Restoring OpenCV allowed the frozen run to complete. The mini independently checked predictions with Hillclimb. Private fixtures, per-scene predictions and the interval replay remain on the mini. The exported checks cannot regenerate the blind trial or resampling intervals. No official evaluation was used.
