# Task 1.7 · Place the electron tomograms inside the X-ray volumes

Approved worker brief. Run on Karla with Codex Astra 6.2 High, Fast.

## Objective and inputs

Automatically locate the corresponding tissue in the three pre-thinning X-ray volumes for every distinct post-thinning electron volume. Estimate its 3D position and orientation and report how well the evidence distinguishes it from competing placements. Unresolved is a valid outcome.

Use organizer data only. The [Karla inventory](data/karla-inventory.json) lists all six archives, their provenance, paths and verification. Use the three X-ray mosaics and the three electron search maps to guide the search. Fit and evaluate placements on the real 3D volumes. Account for all 51 electron archive entries across slabs 10, 11 and 15. Position 023 is byte-identical across two slabs. Process it once, retain both source paths, and leave the physical slab open unless the images distinguish it. Directory names give provenance and can guide the search. Document their use. [Organizer brief](https://zenodo.org/records/25072419) · [RFI starter and evaluator](https://github.com/rosalindfranklininstitute/ML4MicroscopyHackathon3)

## Placement and checks

- Use the image geometry, voxel spacing and orientation to compare candidate regions across modalities. Account for contrast differences, partial overlap and changes from thinning. Existing registration software is welcome.
- Save each proposed transform with source and target IDs, units, axis order, origin and mapping direction. Export the matrix in the RFI evaluator’s convention. Save enough information to regenerate the aligned views from the original archives.
- Compare a fixed, reproducible 3D baseline and candidate on the same real volumes. Run the pinned RFI check_correlations_3d and record structural similarity and absolute difference per scored placement. Report aggregate scores with their denominators. Compare the chosen location against a deliberately wrong depth at the same lateral position, and against credible alternatives. Document the evidence for confidence and any missing independent reference. The earlier real planar baseline scored 0/3 on slab identity and the later 2/3 tied a deliberately displaced control.
- Worker and reviewer use be-delusional and Hillclimb. Target the largest real placement failure. Use hillclimb verify where the real local scorer runs. If the score cannot distinguish a plausible alternative, record and show the ambiguity. Independently replay the baseline and saved candidate on untouched cases where available and identify any cases reused during fitting. Earlier synthetic improvement targets, runtime and start limits are historical.

## First review for Fabijan

Show a coverage table for all three slabs with entries, distinct volumes, attempted, supported, unresolved and pending. Make duplicate accounting explicit. Show the strongest and most ambiguous available candidates in three perpendicular views, beside the deliberately wrong-depth placement on the same intensity scale for each modality. Include scale bars, scores and a short explanation of what changes with depth. If none are supported, label the strongest as provisional. This review is a progress report.

## Completion

Attempt every distinct electron volume. Deliver runnable code, replay commands and an entry-level results table that maps each original path to its volume, placement status, proposed transform if available, scores, confidence evidence and credible alternatives. Include overview and registered views. Keep unattempted cases visible until attempted. A documented ambiguous search completes a case as unresolved.
