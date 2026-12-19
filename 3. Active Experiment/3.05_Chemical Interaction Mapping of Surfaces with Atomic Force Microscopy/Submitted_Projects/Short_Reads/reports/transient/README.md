# CoPc short-dwell inversion and cross-height GP

**English** | [中文](README_CN.md)

Each level has 16 layers × 64 spatial positions, zero drift, a single continuous trajectory. The 451 XY test positions of P3 and all 3001 heights are reused. The table below gives the potential RMSE (meV) relative to the dense frequency shift inverted with the same truncation. These positions were used in earlier studies, and no blind test on a new sample was done.

| ms per point | Total dwell s | Original active | Same trajectory uncorrected | Corrected active | Corrected rule | Corrected active + 3D reconstruction | 3D-assisted selection + 2D reconstruction | 3D-assisted selection + 3D reconstruction |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|3|3.072|17.185|16.061|9.983|9.562|9.469|10.085|9.862|
|6|6.144|11.029|10.649|7.778|7.465|8.215|7.948|7.906|
|12.5|12.8|7.970|7.781|6.505|5.960|6.773|6.455|6.702|
|25|25.6|5.853|5.919|5.564|5.429|5.729|5.634|5.832|
|50|51.2|5.009|5.073|5.147|5.292|5.330|5.130|5.423|

## How to read the comparison

- In the [2D results](gp2d.csv), original runs the original transfer, with one read per position. corrected uses the corrected signal for online selection. same_raw reconstructs on the same trajectory as corrected using the last raw reading at each point, isolating only the change in the readings. The rule coordinates are fixed. The cost of the three-segment readings is included in the dwell; the number of calls increases to 3072; wall-clock and control overhead are not counted.
- The [3D reconstruction](gp3d.csv) uses the same corrected observations. Each layer is standardised separately, 1024 points are fitted jointly with a Matérn 3/2 product kernel in XY and log(1+Z−Zmin), and the parameters are chosen by the observation likelihood. Only 16 layers are predicted, keeping PCHIP and SJ. Compared with 2D, the scale and kernel parameters are also changed, so other 3D models cannot be ruled out on this basis.
- The [online selection](online.csv) fits a local 3D GP with the observations of the two nearest layers and the current layer, and uses its gradient and boundary deviation to replace the 25% upper-layer features of the original transfer. The rest of the scoring, the current logic and the heights are unchanged. Z is not selected adaptively. Selection and reconstruction are compared separately.

## Inversion and limitations

The time per point T is divided into three equal parts, using the previous end point and three new readings. The first point coincides with the initialisation position and takes the last reading directly. The unwrapped phase difference is divided by 2πT, and the sum of the drive frequency shift and γ sin(φ)/(2πa) is added, using a Simpson 3/8 weighted average with weights (1,3,3,1)/8. a is the normalised amplitude. Only public readings and instrument parameters are used. Too large a phase change between neighbours, too small an amplitude or extra noise can make the inversion unreliable.

While Z is still moving, what is estimated is the average frequency shift along the way. point_Hz is statically trilinearly interpolated relative to the commanded coordinates, late_Hz counts only the last 32 points of each layer, and near_Hz is the reconstruction error at held-out positions with Z ≤ 5 Å. The sum of squared point errors of the first four points of each layer divided by the sum of squared errors of all points, for the five levels of the corrected transfer, is 61.11%, 90.99%, 99.77%, 99.99% and 97.38% in turn. The layer-change transient deserves separate verification. This ratio must not be interpreted as a contribution to the potential error.

## Reproduction

Run in order from the project root, keeping the original default pipeline.

~~~powershell
$env:OPENBLAS_NUM_THREADS=1
.venv/Scripts/python.exe src/transient.py
.venv/Scripts/python.exe src/transient_eval.py
.venv/Scripts/python.exe src/volume_gp.py
.venv/Scripts/python.exe src/joint_active_gp.py
.venv/Scripts/python.exe -m unittest test_transient test_active
~~~
