# How the correction works

A simulated transmission electron microscope bends a beam through lenses, deflectors and apertures. The inverse problem is to infer uncertain component properties from camera observations. The affected coordinate here is `gun_deflector.z_mm`, the **axial position of the gun deflector measured from the source**. The emitter sets the origin. Detector displacement and return-to-target error are different observables.

![Two possible bend positions can lead to one detector hit in a free-space illustration. A separate camera-plane drawing identifies centroid displacement and spot radius.](figures/optical_path.png)

## The ambiguity

In a simple drift space, an ideal ray taking slope m at position z arrives at detector coordinate x = m(L − z). For fixed drive, a larger gain produces a larger slope. Moving the bend downstream while increasing gain can leave x unchanged. The [drawing inputs](data/schematic.csv) give the same x = 0.064 in normalized units. This proves an ambiguity in that simplified observation. It does not prove structural nonidentifiability of the complete optical system.

The actual solver uses multiple settings and optical transport. A model of the central ray and the centroid of a real-width simulated beam can disagree after the aperture selects a portion of the beam. The regression tests whether the observed spot radius helps predict that discrepancy. The illustration does not assume that a radius measurement always separates two configurations, or that one physical mechanism explains all residuals.

## From the images to three estimates

1. **Acquire one fixed sequence.** The tested Level 3 path uses 102 simulated frames, binning four and 130 µs per frame. Each frame is charged 0.5 units, for 51 units and 13.26 ms of integrated exposure per column. Optical inversion and computation take additional time. This is an acquisition accounting comparison, with no claim of physical dose savings.
2. **Keep the common fit.** Start from the original optical and source estimates. Four deflected images at the end of the same sequence supply the centroid and spot radius. Reference currents come from matched undeflected settings. No new image is needed by the optional step.
3. **Screen the spot.** Use an available centroid if the recovered count fraction exceeds 0.985, its radial displacement exceeds 0.03 mm and the larger absolute camera coordinate plus twice the RMS radius is below 28.672 mm. This rectangular test reduces edge effects. An accepted spot can still be biased.
4. **Correct the predicted radial displacement.** For view j, let r be distance of the measured centroid from the origin and R its root-mean-square spot radius. The trained discrepancy in millimeters is

       bⱼ = aⱼ + cⱼ × r/(20 mm) + dⱼ × R/(1 mm).

   Each setting has its own coefficients. The training target is the projection of modeled minus measured centroid along the radial direction, evaluated at known training gun parameters with the original inferred source. A ridge penalty of 0.01 applies to the two slopes and leaves the intercept unpenalized. A separate 32-instrument development set provided the coefficients. The [small training demonstration](../learning/README.md) uses artificial inputs. The shipped coefficients are frozen.
5. **Fit the physics.** Interpolate the model on a 4 × 7 Chebyshev grid in standardized position and gain over ±2.5 prior SDs. Fit radial residuals after subtracting bⱼ, with a prior penalty and a soft-L1 loss. The base residual scales are 0.006, 0.010, 0.055 and 0.014 mm. A scale of 0.5 multiplies each by one half, increasing the weight of these residuals relative to the prior. Rotation comes from the angle of the summed products of measured complex centroids with conjugated modeled centroids. The [implementation](../candidate.py) limits the three outputs to the tested range.
6. **Report uncertainty.** Replace only the three gun entries for position, gain and rotation. The remaining 49 are held fixed. The estimates, marginal SDs and classes remain distinct from any subsequent decision to endorse a precision claim.

### Where current enters

An initial centroid-only gun fit produces a vector of four log-current residuals in parts per million. If it converges and both paired differences divided by 12 and 6 ppm, respectively, have magnitude at most four, the solver refits with current. A peak mean-centered residual below 25 ppm selects all four centered residuals at 6 ppm scale. Otherwise the two accepted contrasts are used. A failed consistency check leaves the centroid fit. This choice can change when the radial correction changes.

The control `no_current` disables the **additional gun-current term**. Every comparison retains current in the common source estimate. The observed interval for the effect of the added term crosses zero on the [63-column comparison](CONFIRMATION.md). The numerical settings are tuned to the public simulator and supply no real detector specification.

### What belongs to learning

Learning estimates a camera discrepancy and calibrates the reported SDs. A physical inverse estimates the three parameters. The displacement comparison uses the same model family, radial scale and current rule, with an intercept and displacement alone in the regression and its own calibrated widths. The fixed offset is a training mean at each setting. The physical controls omit this radial discrepancy prediction. All inherit the original source fit. None isolates a hypothetical system with no fitted components.

## Challenge output and scoring

The [pinned Level 3 contract](https://github.com/christophys/MLM3_Challenges/blob/a0e4aeb06f9b2c3afc5e7696eb58410f3ee73bab/titan_column_L3/README.md#submission-and-scoring) asks for all 52 estimates, one SD per estimate, an identifiability map and billed usage. For absolute error e and reported SD s, each normalized by the corresponding prior SD, the [pinned scoring code](https://github.com/ben-mengz/EDMORE/blob/324595b30937f25ed0a83df09bc4f7fa627252bd/vendor/talos-twin/tem_twin3/column_oracle/score.py#L44-L64) is equivalent to

    accuracy  = max(0, 1 − e)
    interval  = 1 / (1 + s + 10 max(0, e − 2s))
    score     = mean over 52 of (0.6 × accuracy + 0.4 × interval).

A missing estimate earns zero on both terms. Three hidden instruments contribute to each level. Lower acquisition cost breaks numerical ties. The fixed 51-unit program is well within the 3,000-unit limit. A separate 5,400-second time limit applies per instrument. The public practice service cannot certify a future hidden run.

The map calls a property well identified at s < 0.10, coarse at 0.10 ≤ s < 0.50 and unresolved otherwise. Jury review of this map is separate from the formula. Agreement with the nominal 87-setting reference is design dependent. The [class comparison](../evidence/identifiability/README.md) records no improvement in aggregate label agreement.

## Operational boundary

Use the [supported simulated input format](../INPUTS.md) for an offline comparison. Preserve the calibrated detector pitch, settings, history and native current precision. The offline reader can decline an unsupported fit. The [competition launcher](../solve.py) instead preserves an earlier result if the optional update cannot be validated, the source estimate fails or insufficient time remains. It can also recover a failed original gun fit. Inspect the status and [guard checks](../guarded.py). A successful optimizer return alone cannot rule out a large error.
