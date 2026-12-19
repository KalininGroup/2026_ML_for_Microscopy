# Quantum Nexus — ChromaGuard v0.9 calibration kit

Experimental offline tool for a controlled physical robot trial. No real chart data are included. No official submission is altered. The script expects RGB measurements from the output of the unchanged v0.3 filter, not raw camera measurements. A matrix trained on raw camera images must not be applied to v0.3 output.

## Acquisition protocol
1. Obtain organizer permission for a calibrated chart and lighting/camera adjustments. Keep the chart outside the robot motion envelope and all wells visible; use the same optical plane as the liquids where feasible. Do not alter safety interlocks.
2. Use a genuine characterized chart with its own documented sRGB D65 reference values (or appropriately converted measured colorimetry); no guessed online RGB values or printed screen charts. Record chart type, reference source, illumination, camera settings and date. Keep fixed camera position and diffuse illumination. Lock exposure/white balance if available; avoid clipping, inspect histograms before runs. Keep the actual liquid physically unchanged during repeatability trials.
3. Acquire at least three separate training sessions and two independent, untouched test sessions on the robot camera. Each session needs at least nine distinct reference patches; 24 recommended. Capture new sessions across realistic allowed lighting changes, and reserve separate test sessions before training. Do not repeatedly select models using these test sessions. For each image, obtain v0.3 corrected output using the official correct(image, info) with authentic well geometry/white-reference metadata from the platform. Keep the original image too. Do not guess metadata.
4. Use an image editor or Python to sample central interior patch pixels from v0.3 output (median RGB, clipping fraction = fraction of pixels with any channel >=250). Avoid edges, glare, chart shadows. Record one row per patch per session in measurements.csv. Use separate capture IDs as session IDs only if genuinely independent; near-duplicate frames must stay together. The patch names refer ONLY to external calibration chart patches, never to recipes or well IDs.
5. Run fit. It fits a regularized 3x3 matrix in linearized sRGB, compares against the unchanged v0.3 chart output by CIEDE2000, excludes clipped training patches, and evaluates all test patches including clipping. The chart gate requires every test session's mean error to improve, >=5% overall mean improvement, and no worsening of overall P95. These are internal research gates, not organizer criteria. The test uses the same chart patches across sessions and does not prove generalization to new liquid spectra. Camera JPEG processing may not be truly linearizable.
6. Only if the chart gate passes, apply the matrix to a copy of an already v0.3-corrected image for inspection. Then separately test on new recipes and independent colour measurements; compare Match, Stable, Kept, Flags, clipping and runtime, and test optimizer convergence. Keep v0.3 flags unchanged. Chart performance alone is insufficient for deployment. Do not upload or replace the submitted filter without permission and live validation.

## Commands (PowerShell)
```
python -m pip install numpy pillow scikit-image
python calibrate_v09.py template
# Populate measurements.csv with real measurements, then:
python calibrate_v09.py fit measurements.csv --out calibration_report.json
# Optional only after chart gate passes; input must be v0.3 output:
python calibrate_v09.py apply calibration_report.json corrected_v03.png experimental_v09.png
```

## Sources
- Official challenge: https://github.com/souhilsid/SDL-Filter-Challenge
- Scientific camera calibration: https://pmc.ncbi.nlm.nih.gov/articles/PMC4028365/
- Color correction matrix: https://docs.imatest.com/docs/colormatrix
