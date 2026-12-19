# What changed from v9 to v10

[Back to the README](../README.md)


## 1. Pick the acquisition

Only two tasks need finer acquisition. The other 14 run exactly as before.

| Acquisition | Tasks | How |
| --- | --- | --- |
| **Finer** | Electrode width (1), Height (13) | 4x zoom on the fingers; tilt series of the side wall |
| Standard | The other 14 | Unchanged: the package controller for electrode pitch (5), the notebook agent for the rest |

## 2. Zoom in 4x for width

The finger edge spans only a few pixels. The tolerance is 86 nm (2 % of 4.3 µm). A normal image puts 1 sample inside it, and the 4x zoom puts 6.

<img src="edge_profile.png" alt="Edge profile, normal image vs 4x zoom" width="78%">

## 3. Tilt the stage for height

Looking straight down shows only the top of a finger. Tilting the stage brings the side wall into view, and the height comes from how that wall band grows with tilt.

<img src="tilt_series.png" alt="Tilt series" width="100%">

## 4. Cross-check

The code measures the same frames a second way, so this check takes no extra microscope time.

- **Width:** edge at the 50 % level on the 4x zoom vs edge at the steepest slope on the normal image.
- **Height:** each tilted frame is solved for the height on its own, and the median is used.

If the two agree within 5 % (width) or 4 % (height), the value is submitted. Otherwise the run is held for a person.

## Results of the new parts

| Task | Scored | Note |
| --- | --- | --- |
| Electrode width (1) | **976.3** | 4.30 µm, cross-check agreed (1.4 %); 28 of 28 known chips exact |
| Height (13) | still open | Blurred views; 13.4 µm went in although the cross-check (14.1 µm) flagged it. Known chips: average 600 to 865 |
