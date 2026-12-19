# Task 1.5 · Predict photoluminescence brightness on the AFM grid

Approved worker brief. Use Karla with Claude Fable 5.2 High via the Claude API (promo) Agent SDK provider, Fast requested.

## Deliverable

Register the UW optical and atomic force microscope measurements, predict photoluminescence (PL) brightness on the 128 × 64 AFM grid, and show how well the prediction explains the 22 × 40 measured optical image. Deliver the registered data, the predicted map, its uncertainty and spatial support, and a reproducible optical-scale evaluation. Height alone is an acceptable final predictor. Analyze the six measured optical decay curves as secondary evidence at six locations.

## Data

Use only the 15 [organizer files](https://doi.org/10.5281/zenodo.24968106) and [UW helpers](https://github.com/rajgiriUW/Hackathon2026_Support). Existing scientific software is welcome. Record the role of each input. On Karla the 13 smaller files are under /home/fpitlovic/Documents/mic-hackathon-3/recon-a/data15. The processed instfreq.npy is the cache object /home/fpitlovic/Documents/mic-hackathon-3/swarm/karla/public-cache/sha256-23ba34c6187e451f1626b6a793ea91922eb742d359e1f035b467f686fa0874bb. The raw wrinkle705_00.h5 is under /home/fpitlovic/Documents/mic3-runs/1.5/fetch-20261217T004611Z. Preserve source files.

## Scientific work

1. Reproduce the UW optical crop from the raw image. Align AFM scans using shared height information where supported. Record physical axes, pixel sizes, transformations and overlap with optical pixels. Show extrapolated edges. Estimate any alignment or blur that depends on optical brightness using training regions only.
2. Start from the height-only predictor. Compare added information from phase, amplitude, surface potential and time-resolved electrical response on the same held-out optical regions. Check how features derived from the trace files relate to the published shift and timing maps. Carry unexplained timing differences into the interpretation. Compare against a simple optical-only interpolation reference where feasible.
3. Blur and sample each fine-grid prediction onto the native optical grid before scoring. Use matched horizontal and vertical spatial holdouts, fit all data-dependent choices within training regions, and report errors in brightness counts for shared supported pixels and edge regions. Freeze the selected procedure and independently replay it. This field has prior exposure. Describe uncertainty at measured resolution and show sensitivity of predicted fine features to plausible alignment, blur and model choices.
4. Plot the six observed decays. Where time calibration and fit quality support it, estimate decay times and report assumptions, units and uncertainty. Overlay both published A–F coordinate sets and describe how the interpretation changes between them. The decays measure local optical dynamics and have a secondary role.
5. Apply be-delusional and Hillclimb to the actual experimental brightness error. Use hillclimb verify where a runnable local score exists and compare to the fixed baseline. The archived row-block height-only error was 70.57 optical counts. Recompute it on each scored split. Earlier run limits, synthetic targets and every-block timing rules are historical.

## First review

Show the registered optical and AFM height overlay with axes, overlap and both coordinate sets. Place the fine brightness prediction beside its optical projection, the measured brightness, held-out residuals and uncertainty. Include a compact channel comparison and the six measured decays. Distinguish patterns that persist across credible alignments from patterns sensitive to the assumptions.

## Completion

A fresh run from organizer inputs reproduces the registered measurements, brightness map, uncertainty, held-out optical errors and six-curve analysis. Supply runnable code, instructions and figures. A reproducible height-only result qualifies. Describe the fine map as a prediction and state which details the optical measurements can resolve.
