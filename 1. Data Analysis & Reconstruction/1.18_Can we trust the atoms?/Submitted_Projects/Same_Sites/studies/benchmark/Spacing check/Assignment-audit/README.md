# Can another assignment rescue a lost spacing?

**Challenge 1.18 · Exploratory audit after scoring · 15 December 2026**

On Wei field 0022, the U-Net had 0.947 F1 after Gaussian smoothing. It lost 23 of the 824 initially measurable reference spacings. Could the matching algorithm have caused the apparent losses?

**For these 23 pairs the answer is no.** All 1,336 labels had input matches. Each of the 23 pairs has an endpoint at least 4.55 pixels away from the nearest filtered detection. The scoring tolerance is two pixels. Even allowing three pixels cannot rescue any of these 23 particular pairs. They share 15 distinct unsupported endpoints. One missing site can affect several measurements.

## A counterexample to trusting a global score

Place m isolated pairs of labelled sites on a line. Pair i consists of positions 10i and 10i + 3 in pixels. Use a matching radius of two pixels. Every label has one unambiguous nearest neighbour. Let an input list contain every label exactly except the last. Let a second list contain every label exactly except the first.

Both lists have 2m − 1 matches, no unmatched predictions, one missed label, zero matched position error and m − 1 measurable spacings. Both have F1 = (4m − 2)/(4m − 1). The first spacing exists only in the first list. With m = 500 the F1 is about 0.99950 for both. Increasing m brings both scores arbitrarily close to one.

Consequently, no global F1 threshold strictly below one, even with zero matched error and identical spacing counts, guarantees the retention of a specified spacing for arbitrary field sizes. This construction demonstrates a limit of the score. It does not show how often a physical detector would produce those lists.

## How to decide whether a loss is forced

Keep the reference graph fixed. At each readout, join a label to every predicted point within two pixels. Choose any one-to-one assignment with the largest possible number of matches. The challenge scorer also minimizes distance among those assignments. We first allow a larger set of assignments by ignoring this last preference.

Take any recorded lost edge joining labelled sites u and v. The loss is forced under all pairs of maximum-cardinality assignments exactly when both statements hold.

1. Deleting u from the input matching graph decreases its maximum number of matches, and deleting v separately also decreases that number.
2. On the smoothed side at least one endpoint has no candidate, or both endpoints have just one candidate and it is the same detection.

**Proof.** Deleting one input label leaves the optimum unchanged precisely when some maximum assignment can omit it. Thus the first test characterizes input pairs that every maximum assignment contains. For the filtered list, two endpoints have a simultaneous match precisely when each has a candidate and their union contains at least two candidates. This is the two-vertex case of [Hall's theorem](https://www.cs.princeton.edu/courses/archive/fall05/cos341/matching.pdf). If such a match exists, augment it until it has maximum cardinality. Flipping an augmenting path can change partners but leaves already matched vertices matched. See [Berge's theorem](https://www2.seas.gwu.edu/~hchoi/teaching/cs8211d/GraphTheory.pdf#page=12). So the second test rules out simultaneous coverage in every maximum assignment. The input and smoothed assignments can be chosen independently, proving both directions.

The first implementation finds labels that can be omitted by tracing alternating paths from unmatched labels. Flipping such a path exchanges which endpoint is unmatched. Conversely, compare a given maximum assignment with one that omits a label. Their symmetric difference contains an alternating path to a formerly unmatched label. Neither assignment has an augmenting path. The second implementation checks deletion directly by re-solving the affected component.

## All previously scored Wei fields

| Fixed detector | Fields with losses | Recorded losses | Forced across maximum counts | Missing a filtered candidate within 2 px | Still missing a candidate within 3 px |
|---|---:|---:|---:|---:|---:|
| ParticleLocSeg U-Net | 40 of 94 | 511 | 511 | 511 | 219 |
| Starter | 69 of 94 | 945 | 944 | 945 | 556 |

For each original pair, take the larger of the two distances from its endpoints to their nearest filtered detections. If this exceeds a chosen radius, the pair has no feasible filtered assignment at that radius. The final column keeps the original two-pixel loss list fixed. It is not a new loss count from rerunning the whole benchmark at three pixels. A smaller distance alone does not prove that two different detections exist.

The sole exception in the starter is Wei 0020, zero-based sites 397 and 424. A different input assignment can omit site 397 and retain the same match count, but its best total distance is about 0.527 pixels higher. It loses the official tie-break. The filtered image has no eligible detection for 397 under either assignment. The exception changes how one could describe the input under the relaxed rule. It cannot restore a filtered pair.

These results address a scoring artifact. They cannot establish atom disappearance, perfect annotations, a new detector, a validated warning, or a new theorem in matching theory. The 94 fields include repeated label groups. Pairs are dependent. Treat this check as retrospective. The frozen experiment remains unchanged. Codex wrote and ran this follow-up. Claude's earlier review covered the preceding experimental design, not this additional audit.

## Repeat the checks

Use Python 3.12 with NumPy and SciPy. The [included inputs](../README.md) are ready to use. The first argument is the study directory with results. The second is the matching prepared evidence directory with the reference arrays. The defaults assume this folder sits beside study and evidence. These commands recreate only the audit outputs in this folder.

```powershell
python -I -B audit.py
python -I -B independent.py
```

* [audit.py](audit.py) checks hashes, original assignments and loss totals. It also enumerates all 689 labelled bipartite graphs and zero through three vertices per side, including all their maximum matchings. The counterexample appears in [audit.json](audit.json).
* [independent.py](independent.py) rebuilds neighbour pairs with a spatial tree, checks each original loss by direct endpoint deletion and computes distances. It imports no functions from the first check. Both checks use the same archived arrays and Python libraries.
* [Field results](by-field.csv) · [Pair results](by-spacing.csv) · [Distance checks](distance-check.csv) · [Second summary](crosscheck.json)

### What would strengthen the scientific claim?

Use an independently acquired, calibrated specimen. Before showing predictions to readers, let a microscopist specify a spacing that matters and a scientifically tolerable error. Use independent reference measurements. Test whether a warning that has no access to the labels prevents more wrong reports than the best simple control at an equal review budget. Count unusable cases, missed warnings and needless reviews. A tie or worse performance would defeat the proposed benefit. A pair whose labels lack detections can be identified after scoring today. Warning the operator beforehand remains an open problem.
