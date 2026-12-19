# What two detection lists can establish

The scorer accepts a label within radius r of one prediction. Each detection may serve at most one label. Suppose a user selects two different raw predictions, a and b. Let S be the list of filtered detections. Compute

    D = min over distinct i, j in S of max(||a − Sᵢ||, ||b − Sⱼ||).

Set D to infinity if fewer than two predictions exist. Distinct indices are required even if coordinates coincide. Use native Euclidean pixels. The reference graph and its label rule stay fixed.

## A necessary condition for retention

Assume a and b each match the intended reference labels in the original. If the two labels still match distinct predictions after filtering, the triangle inequality gives D ≤ 2r. Thus D > 2r rules out simultaneous support for that specific pair. An untrusted raw pair could have been false to begin with. The inequality never certifies that a physical atom disappeared.

For any two fixed assignments with both distances at most 2r, the corresponding midpoints are feasible reference locations. This proves local existence when label locations are unconstrained, duplicate coordinate rows are allowed, and the detector domain is convex. It does not prove that the real reference locations are those midpoints or that a global optimum will use these assignments. If the reference locations must be distinct, a tangency forcing equal midpoints is an exception. With distinct raw and filtered coordinates (0,0), (0,2) and (2,0), (2,2), r=1, the boundary case D=2 is feasible. A strict cutoff at equality would be wrong.

## Why the first two neighbours suffice

If the nearest detections are distinct, they realize the lower bound given by the larger of the two nearest distances. Otherwise the endpoints compete for one detection. At least one must take an alternative. Compare the two ways to give the shared detection to one endpoint and the nearest alternative to the other. Assigning neither the shared detection cannot do better. Ties can change the witness without changing D. The maximum of two independently chosen nearest distances can miss this competition.

## Two indistinguishable cases

Use r = 2 px. Original positions are (4,4) and (14,4). The filtered observations are (6,4) and (14,4). In case A the reference pair is (5,4) and (14,4). In case B it is (3,4) and (14,4). Both raw lists match both sites. On the filtered side, only case A preserves the pair. All detector coordinates and scalar scores can be identical. No decision based only on those lists can always classify retention correctly. This statement concerns the inputs allowed here. A calibrated signal model, the underlying pixels, an additional observation or an expert reference can carry extra information.

If a separate measurement establishes that the raw endpoint error is at most ε, then D > r + ε excludes survival. Conversely, D + ε ≤ r guarantees local feasibility for that particular pair given the raw error bound. Global one-to-one conflicts, the actual assignment, and the question of whether a pair is scientifically relevant still matter.

These are elementary consequences of geometry and assignment. We claim no new general matching theorem. The practical question is how much information the rule adds beyond two ordinary nearest-distance lookups.
