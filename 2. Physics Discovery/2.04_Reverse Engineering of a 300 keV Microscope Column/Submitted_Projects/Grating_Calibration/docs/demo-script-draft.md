# Two-minute demonstration script — participant draft, measured primary results

[0:00–0:20] Our target is the full L1 projection column: eighteen lens and deflector parameters, with uncertainty and an explicit identifiability verdict. We use only the documented column controls and camera. The actual column's hidden geometry and truth are never read.

[0:20–0:45] Here is the official client collecting signed image-deflector pairs and thirteen grid images. The centroid is an intensity centroid, not grid translation. Scale is differential against one measured anchor; orientation uses a ninety-degree-periodic residual. We retain heldout settings and count every image.

[0:45–1:10] The second path adds a known incoming tilt using nominal upstream beam deflectors. We remove the specimen and measure the symmetric camera-centroid response at two projection settings, twice. Half-amplitude pairs are held out. This measures an input-output response; it does not read the hidden transfer matrix or assume contrast is defocus.

[1:10–1:35] Show the frozen protocol hash, acquisition audit and both eighteen-parameter JSONs. The comparison uses the same sixty-eight captures, fixed two-micrometre tilt error floor and the same capped robust optimizer. The extra observable lost: score 0.472 to 0.458 on seed 29, and 0.405 to 0.327 on seed 31, despite better half-amplitude predictions. Keep the baseline. Do not claim convergence when the evaluation cap was reached.

[1:35–2:00] The deliverable is a runnable source-only candidate with strict schema validation, acquisition accounting and an optional supplied authentication header. No contest service has been contacted. Uncertainty remains limited by camera-model discrepancy, grid harmonic ambiguity and weak parameter combinations. The reported intervals are not a calibrated ninety-five-percent coverage claim. Finish by showing the chosen default from the measured report and the next necessary validation step.

Use the completed report for the displayed table. These are local public-practice scores, not a contest leaderboard result.
