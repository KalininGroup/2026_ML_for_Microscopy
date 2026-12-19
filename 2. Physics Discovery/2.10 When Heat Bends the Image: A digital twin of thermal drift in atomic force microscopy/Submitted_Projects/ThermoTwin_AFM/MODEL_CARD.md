# Model card — ThermoAFM Challenge 2.10

**Intended use:** explore, in a transparent synthetic setting, how a programmed thermal transient can produce relative tip–sample XYZ drift and scan-time image distortion.

**Not intended for:** live microscope correction, metrology, instrument-specific prediction, calibration, or replacement of physical validation.

**Architecture:** stage → holder → mount lumped thermal network; PI-controlled heater with clipping; four assumed sensor channels; least-squares state reconstruction plus display low-pass; effective XYZ thermal displacement; one first-order relaxation state; raster scan pull-back warp.

**Data:** entirely synthetic. No AFM measurements are included.

**Parameter status:** all parameters are assumed illustrative. None are experimentally calibrated or identified from independent data.

**Known limitations:** three-node lumped approximation; no spatial gradients or parallel sample/probe heat path; no cantilever bimorph, scanner creep, ambient disturbance, contact nonlinearity or feedback dynamics; single linear memory state; no rate-independent hysteresis; uncertainty excludes parameter uncertainty.

**Validation status:** software invariant tests only. No independent virtual plant / held-out parameter-identification benchmark and no experimental validation. Do not claim validated, calibrated, accurate, real-time, instrument-specific, or demonstrated predictive superiority.
