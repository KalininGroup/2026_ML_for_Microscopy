# Reading one deflector estimate

An instrument can report a more accurate axial position on average and still need an independent check for a particular alignment. Use the following steps to read a simulated Level 3 result.

## 1. Check which fit returned

A complete [solver run](../README.md#level-3-simulator) needs a successful exit and consistent independent accounting. Read standard error to see whether the optional correction ran or the launcher retained an earlier fit. If the charge is missing or inconsistent, treat the file as diagnostic output. [Software behavior](../SOFTWARE.md)

## 2. Find the axial position

`gun_deflector.z_mm` measures distance along the column from the source. The solver also reports gain and rotation. These three estimates can change in the optional fit. The other 49 remain fixed. The [last four deflected views](METHODS.md) provide the measured displacement and spot radius used to correct the optical residual.

## 3. Compare the interval with the required tolerance

For a reported standard deviation of *s* mm, the half-width of a ±2 standard deviation interval is *2s* mm. A 200 µm half-width would require *s* ≤ 0.100 mm. The organizer’s identification class instead uses one standard deviation divided by the prior standard deviation.

On the [63 practice instruments](CONFIRMATION.md), the median absolute position error was 181 µm. No reported position interval achieved a 200 µm half-width. The intervals covered 54 of 63 true positions, leaving nine misses. Three errors exceeded 2 mm. [Coverage audit](UNCERTAINTY.md)

## 4. Decide what to verify

Use a separate measurement of the component if the decision requires 200 µm precision. For beam return, measure the detector position directly. An axial estimate alone cannot establish the return error. The [saved notebook](../geometry.ipynb) illustrates a missed position interval in section 4 and a separate detector-return test in section 6.

The [earlier 40-instrument comparison](HISTORY.md) used a different baseline. Its three fallbacks and two other errors above 5 mm belong to that study. No hardware was available for these tests.
