# Task 1.6 · Locate the high-magnification tomograms

Approved worker brief. Compute on Karla with Codex Astra 6.2 High, Fast requested. Goal: automatically locate each of the 14 high-magnification scans in the complete medium-magnification volume and quantify the reliability of each proposed placement. An unresolved case is a valid result with supporting evidence.

## Organizer data

Use only the [RFI release](https://zenodo.org/communities/vcc01/records) and [starter code](https://github.com/rosalindfranklininstitute/ML4MicroscopyHackathon3). Reuse the previously verified IsoNet high and medium archives in /home/fpitlovic/Documents/mic3-runs/zou47-20261217T0110Z/inputs/1.6. Fetch the remaining IsoNet low and combined WARP archives directly from Zenodo, resume partial transfers where appropriate, verify publisher checksums, and record all four record IDs, file paths and verification results. Records in high, medium, low, WARP order are 24986409, 24981332, 24980867 and 24967910. Work on the available high and medium scans while the remaining archives transfer. Preserve source files.

## Placement and evaluation

1. Use the complete 3D IsoNet volumes. Record voxel sizes, axis order, coordinate units, overlap and transform direction. Estimate placements automatically. Save the transform mapping each proposed high scan into the shared medium frame and the corresponding convention required to replay the RFI evaluator.
2. Compare candidate placements with a reproducible simple baseline on the same volumes. Run the pinned RFI check_correlations_3d as written, including its 11/10/11 central-plane bands at revision 07daee43. Report per-volume structural similarity and the aggregate with its denominator. Show which data contributed to fitting and which provided a separate check. Compare competing placements, orthogonal views and a deliberately displaced control where informative. Report ambiguity, partial overlap or conflicting evidence per case. Structural similarity measures image agreement. Absolute positioning error requires an independent reference.
3. Load be-delusional and use Hillclimb to target the largest real placement failures against the fixed baseline. Use hillclimb verify with the real local scorer where runnable and independently replay saved transforms. Historical time, start-count and synthetic improvement targets belong to the prior experiments.
4. After the high-to-medium results, use WARP to assess whether the same placements persist under a different reconstruction of the same acquisition. Attempt the medium-to-low link to place the results in the larger context. Report these as secondary outcomes.

## First review

Show the medium-volume overview with proposed high-volume footprints and distinguish unresolved cases. For the strongest and weakest candidates available, show three perpendicular overlays, RFI scores and displaced controls on comparable scales. Explain what evidence supports each placement and what remains ambiguous.

## Completion

Account for all four archives, attempt all 14 real high-to-medium placements and deliver registered views, runnable software, replay commands and one results row per volume. Include the transform, coordinate convention, score, resolution status and evidence for each proposed placement. For a failed search record the failure and any credible alternatives. Report scores for the proposals actually scored and coverage across all 14. Preserve the distinction between unresolved and unattempted cases. Include the secondary reconstruction and low-magnification checks with their outcomes.
