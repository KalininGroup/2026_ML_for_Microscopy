# Which two directions should I use to calibrate?

[Interactive comparison](../../Calibration.html) · [Protocol](TwoDirections.md) · [All folds](two.json) · [Analytic verification](analytic.json)

An operator who knows how the image axes relate to the stigmator controls has a different calibration problem from one who does not. This matters when transferring a directional measurement between microscopes.

## A reproducible observation

I reanalyzed the **calibration archive only**, after the external study. I withheld one of 22 series and used two labelled brackets from different remaining series to fit the transformation. Each bracket uses two perturbed images, so the image cue consumes four images. This count excludes locating the reference, choosing offsets, settling and verification. The series contain different positions. This is a retrospective test of a calibration choice, not a four-exposure operating procedure.

With the first bracket held fixed, I compared nearly orthogonal commanded corrections with nearly parallel or antiparallel ones of similar size. Angles refer to the **two stigmator commands**, not the orientation in the micrograph. The fit never saw the withheld series.

| Assumption | Wide separation | Tight separation | Difference |
|---|---:|---:|---:|
| Fit both handedness and alignment from two labelled pairs | 0.8754 | 0.6542 | +0.2212 |
| Supply handedness from the rest of the training archive | 0.8914 | 0.9027 | −0.0112 |

Each number is mean cosine on the omitted series. The first comparison favored spread directions in all 22 series. An unrestricted second direction averaged 0.7917. Dropping each series in turn from training and scoring left a gain between 0.188 and 0.250. Requiring both choices of the second observation to come from the same series reduced the gain to 0.113. Matching absolute focus error within 1 µm gave 0.262.

The second row is a **post hoc diagnostic**. All 22 reference fits selected rotation. Forcing that choice removed the advantage on every held series. The tight directions then scored slightly higher. This is consistent with resolving an axis reflection accounting for most of the benefit. The second row uses prior information, so it cannot establish that the same information is available at no cost on a new instrument.

## Why handedness matters

Represent an image direction by a complex unit vector x and its known correction direction by y. A two-dimensional orthogonal map is either a rotation or a reflection followed by rotation.

- Rotation predicts a times x, with absolute value of a equal to one. Each observation votes for a = y times conjugate(x).
- Reflection predicts a times conjugate(x). Each observation votes for a = y times x.

In either case, normalize the sum of the votes to get the least-squares phase. Choose the family with the longer vote sum. This follows by expanding the sum of squared residuals. The only variable term is minus twice the real inner product of the fitted phase and that sum. One vector fits both families exactly.

With two perfect observations separated by angle θ, the correct family has vote length 2. In the other family the phases differ by twice θ and the sum has length 2 |cos θ|. The distinction vanishes at 0° and 180° and is largest at 90°. This is standard orthogonal alignment geometry. It explains a possible source of instability in the microscope calculation.

I checked the same matched comparisons twice. One implementation uses matrix factorization. The other computes the two phase sums directly. They agree on the per-series means to numerical tolerance. The share of fitted maps with the opposite handedness to the all-other-series reference was 4.48% with spread directions and 28.70% with tight directions. The reference itself is estimated.

## What to do with the result

Check the coordinate convention before relying on the cue. If reflection is uncertain, test distinct, well-separated calibration offsets around an established reference. When the convention is already known, this analysis gives no reason to favor wide separation. Verify on a fresh series before adopting either procedure.

The primary matching retained 8,395 of 8,680 directed comparisons across folds. They reuse 55 brackets. The 22 training sets overlap and cannot be treated as independent replication. Ten single series had two directions at least 30° apart modulo 180°. Across 210 training and held-series combinations none had negative mean cosine, and the median deficit to the complete reference was 0.008. This descriptive comparison does not fix the number or size of the offsets. It cannot certify a one-series calibration.

## Verify

From the release root, run the following commands. The first uses the [stored calibration vectors](eligible.json). The second uses a separate scalar calculation that checks the archived score for every series. The image-derived vectors in the table are signed contrast differences. Each target is the nominal correction relative to a known reference.

```sh
python -I -B analysis/external/two_directions.py
python -I -B analysis/external/analytic.py
```

To verify the 55 stored vectors directly from archive 0, run `python -I -B analysis/external/rebuild.py DATA_FOLDER` using the ZIP directory.

[Calibration archive](https://zenodo.org/records/8416524) · [Schubert et al., DeepFocus](https://doi.org/10.1038/s41467-024-45042-3) · [Full signal test and limits](README.md)
