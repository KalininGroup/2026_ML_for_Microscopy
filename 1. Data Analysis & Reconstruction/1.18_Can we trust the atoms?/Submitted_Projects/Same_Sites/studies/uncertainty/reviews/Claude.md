## Lead from the rows

In the 75 raw U-Net rows I read with the right five sites, across four windows, one error component held a single sign per window in 74: x low by about 9 pm in sm_0_1, y high by about 16 pm in sm_0_2, both from one composition. The starter shared the sm_0_1 offset in 8 of 10 rows. These were consecutive rows, checked after I noticed the pattern, so the full table must confirm it.

## Hypothesis and targets

Most of a cell's disagreement with the fitted reference is an offset vector shared by its window. Drift between reads and agreement between detectors cannot see a shared offset. Split the signed error into the window mean and a per-cell residual that detections may inform. The offset needs references, and nothing here says whether the detector or the fit owns it, so the target is agreement with the fit in pm.

## Approach, baseline and gates

Score all 5,467 raw U-Net vectors returned at nominated centres, wrong sets included, because a user cannot filter on identity. Predict the 80% quantile of the error norm with sklearn quantile gradient boosting (seconds on CPU) on sealed features: weakest confidence, fifth-neighbour gap, corner symmetry, drift where linked, distance from the eight nearest cells' median vector, and pm per pixel. Add the spread of training-window offsets. The baseline is the better of a per-scale constant quantile and an isotonic fit on confidence alone.

Leave one composition out and report all 13 windows, sm_7_0 separately. Four calibration compositions support at most an 80% distribution-free bound, taken from the worst of the four (my arithmetic). Require 70–90% coverage in every held-out composition and pinball loss 10% below baseline in four of five folds and on the starter. Resample windows, because neighbouring cells share corners.

I expect window means to carry over half the squared error in the median window. Under a quarter, drop the decomposition. If shuffling features within windows keeps the skill, the model learned window constants.

## Prospective test, adverse result and demonstration

The folds above reuse known outcomes and stay exploratory. The 5,615 scored cells are 1.7% of about 332,000 fitted units in the same 13 images (`registration.json` slots over five). Hash the model and gates, cut 640-pixel crops at each image's quarter points, seal the bounds, then open the references. That tests new cells in old images, including whether one window's offset holds across its image.

If the constant wins or a coverage gate fails, report that per-cell error is unpredictable here and publish window-level figures with the offset unattributed. Show signed-error arrows for sm_0_1 beside sm_0_2, the worst-calibrated window, and cells picked by the existing lower-middle rule.

## Inspected and unverified

Opened: `cells.csv` lines 1–40, 420–433, 1800–1813, 3200–3213 and 5700–5713; `fields.json`; `Transitions.json`; `per-read.json` to line 1746; `analysis.json` to line 400; `Calibration.json`; Pair-118 `detector.json` and `External/index.csv`; plus your packet. I ran no code and opened no image, notebook, HDF5, other binary file or review. The literature is titles only. The archived U-Net pass used cuda, so CPU inference time is unverified.