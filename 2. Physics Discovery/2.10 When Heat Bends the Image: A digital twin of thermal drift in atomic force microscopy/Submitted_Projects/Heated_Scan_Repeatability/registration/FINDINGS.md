# Which LSCO motion estimates can we use?

**Hold the full trajectory.** The leveled phase method gives the closest scalar area, but none of its locally checkable triangles agrees with the measured strip shifts. The line-time reader has strong evidence for local motion in both coordinates on four separate intervals. The data do not establish how those intervals join. Use frame numbers 5–7, 12–14, 16–19 and 21–25 for local follow-up, without inferring an absolute common footprint from them.

This is an exploratory diagnosis of the released LSCO development summaries. Only `co13/study/LSCO-predictions.json`, `co13/study/LSCO-scores.csv` and prior code were consulted. There was no image access, review of another material, new registration or endpoint fit. No conclusion about another specimen's failure or success has been established.

## Why 35.66 and 12.18 differ

The initial area target in the released scoring table is 12.7 µm². The compared quantities are a union of translated nominal 2 µm square scans and an external area. Their physical equality needs independent verification. An area alone cannot determine displacement signs, axes or time order. Reversing the path or permuting its centers preserves the union exactly.

| LSCO method | Nominal union in µm² | Path length in µm | Net displacement divided by length | Corroborated triples | Whole-path decision |
| --- | ---: | ---: | ---: | ---: | --- |
| Leveled adjacent phase | 12.175 | 7.469 | 0.314 | 0 of 7 | Hold |
| Same-direction midpoint | 35.662 | 12.246 | 0.997 | 3 of 7 | Hold |
| Line-time strips | 36.104 | 12.474 | 0.997 | 7 of 7 | Hold |

The phase reader accepts any nonempty phase spectrum. It takes the absolute peak of the normalized, tapered cross-power signal. Alternating line-time distortion and evolving features can defeat rigid translation. Its 29 accumulated steps travel 7.469 µm but net only 2.342 µm. Eleven point against its own net motion. The compact winding path covers 4.23 × 3.65 µm in bounding-box extent. Cancellations shrink the area. Reversals alone are physically possible, so they do not trigger the refusal.

The same-direction control needs only one accepted seed to emit a path. It distributes equal-direction displacements over intermediate steps and fills unmatched velocities. It has 16 accepted pairs and four steps without a direct vote. Its successive visits form a nearly straight path whose nominal bounding box spans 11.40 × 9.79 µm. If a final image is 10 × 10 µm with the same axes, no translation can enclose that whole nominal union. Cropping is therefore a plausible concern under this path. This does not tell us where the overview was placed or what its physical mark represents.

The line-time method retains 32 pre-fit measurements. Only 25 independent relative frame constraints are available for 29 increments per axis. The raw graph has five components, including isolated frames 11, 26 and 29. Internally consistent shifts can still leave four arbitrary offsets in each axis. The narrow 0.13% area spread between strip fits holds their shared motion model and gap fill fixed. It cannot bound the missing offsets.

## Two checks on the phase result

**A phase-only check** compares a consecutive phase step with the difference of two direct phase matches to frame 1. Residuals are wrapped modulo 256 on each axis, giving the phase method the benefit of any full-period ambiguity. Zero of 28 nontrivial loops close within four pixels per coordinate. The median Euclidean mismatch is 55.29 pixels. Even the first three frames miss by 32.67 pixels. Late frames may no longer overlap frame 1, so a failed check establishes lack of corroboration. It does not uniquely assign error to one edge.

**A separate strip check** compares the offered trajectory with the raw line-time shifts before graph fitting. The median discrepancy of the leveled phase path is 61.13 pixels. Median absolute x and y discrepancies are 41.42 and 35.17 pixels. Only 5 of 20 directly measured adjacent shifts agree in angle within 30°, and nine point into opposite half-planes. The same-direction path agrees within 30° on all 20, but its median displacement discrepancy across the 32 links remains 6.14 pixels. Both methods can therefore fail metrically even when one gets directions mostly right.

The line-time reader also supplies the proposed witnesses. Its agreement with its own shifts is partly by construction. This check can reject a contradiction. Independent ground truth would still be needed to establish an accurate specimen trajectory.

## Proposed corroboration rule

The following choices were fixed before any held series was viewed. They were developed from LSCO and have no independent error-rate calibration. The rule does not use a material name, target, overview, expected movement direction, desired speed or desired area.

1. Take three consecutive frames i, j, k. Require all three direct measurements ij, jk, ik to have passed the existing two-strip checks **before** fitting the trajectory. A difference reconstructed from fitted origins cannot supply a direct edge.
2. Require every full, even-strip and odd-strip peak to have curvature ratio at least 1/9. For a quadratic peak at a fixed loss, the principal-axis radius ratio is then at most three. This checks two-axis localization support. It supplies no guarantee against repeated patterns.
3. Require the measured triangle error ‖dᵢⱼ + dⱼₖ − dᵢₖ‖₂ to be at most three native pixels separately on full, even and odd data. This uses the existing three-pixel consistency tolerance. The odd and even images share the clock estimation and search field.
4. Accept the offered path locally only if every displacement of the triple agrees with every corresponding measured displacement within four pixels on each axis. Four pixels is the prior strip tolerance. At 256 pixels across 2 µm it represents 31.25 nm per coordinate.
5. A whole series requires an original acceptance, a connected network of corroborated triangles spanning all frames, and consistent difference constraints. A method may never reverse a prior refusal through this added check. If texture disappears, return only the supported intervals. Omit unsupported frames from claims while retaining them in the attempted-scan count.

Seven LSCO triples qualify, starting at frames 5, 12, 16, 17, 21, 22 and 23. The full-image closures range from 0.262 to 0.653 pixels. The largest even or odd closure is 1.349 pixels. The lowest peak curvature ratio in these triples is 0.295, corresponding to a maximum local ellipse ratio of about 1.84. This supports both local coordinate directions under the matching model. It does not guarantee global observability. The same-direction control passes only the three triples starting at 21, 22 and 23.

## Area bound independent of fitted component placement

Assume each accepted direct shift dᵢⱼ is within **three pixels per coordinate** of the actual difference pⱼ − pᵢ. This is a hypothetical error budget. The three-pixel consistency threshold by itself does not establish that assumption. The following calculation uses direct differences alone.

For either axis construct two directed constraints

    pⱼ − pᵢ ≤ dᵢⱼ + 3
    pᵢ − pⱼ ≤ −dᵢⱼ + 3.

Let D denote shortest paths in this weighted graph. A negative cycle contradicts the assumed errors. With a component origin r fixed at zero, each coordinate lies between −Dᵢᵣ and Dᵣᵢ. Every admissible interval of width W therefore contains the core [Dᵣᵢ, W − Dᵢᵣ] whenever nonempty. Cartesian products of the x and y cores give guaranteed rectangles. The union of the cores is a lower bound on visited area. A corresponding outer rectangle encloses every admissible placement. Changing the origin cannot change true union area, so the strongest lower and upper bounds across origins all apply simultaneously. Use the maximum lower bound across disconnected components because their relative positions are unknown.

| Conditional geometry | Conservative lower bound in µm² | Conservative upper bound in µm² |
| --- | ---: | ---: |
| All 32 observed links, nominal rectangles | 22.989 | 53.664 |
| All 32 links, allowing the inferred within-scan shear | 18.377 | 63.762 |
| Only 18 edges in qualifying triangles, nominal rectangles | 7.094 | 87.534 |

The first connected component alone contains frames 1–10 and 12–20, with a nominal fitted union of 26.260 µm². This component provides the 22.989 µm² lower bound even if every other component overlaps it. The shear calculation additionally assumes the inferred velocities bound within-frame displacement by half their absolute value on each axis about the midpoint. Erode the core on both sides by those amounts and expand the outer box correspondingly. This applies to continuous affine motion of a fully scanned field.

Under all-link accuracy and the stated geometry, 12.7 µm² cannot equal the same full nominal coverage. The contradiction could arise from incorrect uncorroborated shifts, geometric calibration or a difference between a visible mark and full nominal contact. Restricting the constraints to triangle-backed edges removes that contradiction. No endpoint correction or rescaling is justified from this analysis.

## Failure cases to keep visible

* **Featureless or one-directional texture.** A change in the coordinate along parallel steps can leave height unchanged. Missing peaks, unresolved curvature or a disconnected triangle network require refusal. This is the prospective warning for a lost-landmark series. Whether it fires on an unseen material remains unknown.
* **Coherent but wrong translations.** For a periodic surface with period P, shifts altered by (kⱼ − kᵢ)P for arbitrary integer frame indices k close every loop. A scanner-fixed feature can also create a perfectly stationary, internally consistent but incorrect trajectory. An independent marker or external field check is required to resolve these cases.
* **Legitimate reversals.** A scan can truly return to a previous location. Net movement divided by path length is a descriptive statistic only. A constant-velocity path is perfectly straight by construction, yet both median-velocity LSCO controls fail every eligible triple.
* **A missing bridge.** Two internally correct clusters can be translated arbitrarily relative to one another. The same measured loops permit different total areas. No amount of confidence within one cluster repairs that lack of information.

## Reproduction

Call `diagnose14.corroborate(predictions)` on the frozen Study 13 prediction dictionary. The function needs only candidate path origins, issue flags and pre-fit line-time match summaries. It reads no files and makes no new predictions. The recorded LSCO result is in `LSCO-consistency.json`. Report labels use one-based frame numbers.
