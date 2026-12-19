# 1.19 · Measure TileBac membrane gaps

Approved worker brief, 17 December 2026. Use the established T3 Agent SDK setup on Karla with personal Codex, Astra 6.2, high reasoning and Fast service. Record effective runtime settings and a reproducible work directory.

## Objective and inputs

Give the inner and outer membranes equal priority. In existing organizer cryo-EM images, locate apparent interruptions, count them, estimate the missing contour length and report continuity separately for each membrane. Distinguish an image-supported candidate, a likely segmentation or imaging artifact, and an unresolved site. The scientific question is what the available pixels support.

Fetch and inventory all organizer membrane inputs on Karla. Cover the annotated benchmark at all three resolutions, raw and normalized tiles, stitched montages, benchmarking code and published membrane weights for YOLOv11, YOLO26, U-Net, Detectron2 and SAM3, including the organizer’s multi-seed releases. Skip the separate flagella collection. Fabijan received no private results from Sirisha. Use the public release and reuse verified files. Record versions, checksums, model conventions and missing assets. Continue useful work during recovery. Map tiles to montage coordinates where possible and record uncertain mappings. Group repeated views of one field in evaluation and count each site once across overlapping tiles. [Organizer catalog](https://huggingface.co/LynnMass) · [Benchmark](https://huggingface.co/datasets/LynnMass/tilebac-ULDM-benchmark-dataset) · [Organizer clarification](https://mic-hackathon.slack.com/archives/C07U7HVTW7J/p1797270533985829)

## Baseline and measurements

Replay the published 640-pixel YOLOv11 model on the 52 previously evaluated tiles. Reconcile inner-region IoU of 0.866 and all three outer-mask comparisons in the audit. Document which model outputs a ring or an enclosed region before using its contours. The annotations delineate regions. A closed annotation outline alone cannot establish continuity at each pixel. Establish a reproducible gap baseline on the real images and compare candidates on identical fields.

For each candidate, export membrane identity, source image and montage coordinates where mapped, visible endpoints, estimated missing arc length, evidence class and reason. Use original-image pixels and add physical units when calibration is verified. Record traced length and unassessable length so readers can see the denominator of each continuity estimate. Treat cropped boundaries, seams, weak contrast and unresolved stretches explicitly. Report the unresolved count and extent alongside supported gap counts and lengths.

## First private review and secondary analysis

Show one apparent gap and one likely artifact on real organizer images. For each, provide the raw crop, the same location in stitched context where mapped, and aligned inner/outer outlines and endpoints. Include source IDs, length with units and the evidence supporting the call. If the evidence supports only an unresolved call, show that evidence and say which distinction failed. Send this first review while the rest of the run proceeds.

Then summarize polar versus lateral distribution, aligned inner/outer gaps, local membrane separation, curvature and thickness variation where geometry is interpretable. Keep both membranes visible in overlays and their measurements separate in the tables.

## Reliability and delivery

Use be-delusional and Hillclimb to attack the largest observed failure on real fields against a fixed baseline. Use hillclimb verify for runnable scores or document and run an equivalent falsifiable replay. Report reproducibility across tiles, montages and models separately from accuracy against independently reviewed sites. Include reviewed continuous stretches where available to assess false alarms, and disclose who reviewed what, any prior exposure and assessed coverage. With no independent gap reference, report repeatability, disagreement and unresolved cases. Keep unsupported accuracy estimates unreported. Have an independent reviewer replay the selected method on previously untouched fields where available. Prior internal caps and approval gates are historical.

Deliver runnable code and environment, data and model inventory, per-site and per-membrane measurement tables, source-linked overlays, secondary summaries, review evidence and replay commands. Report missing inputs and uncertainty alongside the results. [Input and run audit](research/input-audit-2026-12-17.md)
