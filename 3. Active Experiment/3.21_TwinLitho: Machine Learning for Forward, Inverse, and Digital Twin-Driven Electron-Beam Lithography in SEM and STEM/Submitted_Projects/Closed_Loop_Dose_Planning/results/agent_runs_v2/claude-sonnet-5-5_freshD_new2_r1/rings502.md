TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0, "Dice": 0.0, "edge_nm": null, "pattern_present": false, "missed_px": 2090, "extra_px": 0, "target_px": 2090, "area_ratio": 0.0, "shift_px": null, "iou_after_shift_fix": null, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.761, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Nothing developed (underexposure). Lower the believed gain and widen the core blur, as instructed.
TOOL update_twin_belief({"gain": 0.8, "core_nm": 1.27})
  -> {"believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.27}}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.963}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.4005, "Dice": 0.5719, "edge_nm": 0.73, "pattern_present": true, "missed_px": 989, "extra_px": 659, "target_px": 2090, "area_ratio": 0.842, "shift_px": {"sx": 1, "sy": 3}, "iou_after_shift_fix": 0.7319, "extra_near_edge_fraction": 0.0, "saturated_px": 801, "mean_dose": 0.963, "believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.27}}
CLAUDE: Something developed, but the pattern is shifted, which looks like drift error. I'll calibrate.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": 3, "dy": 2, "gain": 0.78, "core_nm": 1.55}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 1.053}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.889, "Dice": 0.9412, "edge_nm": 0.171, "pattern_present": true, "missed_px": 56, "extra_px": 198, "target_px": 2090, "area_ratio": 1.068, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.889, "extra_near_edge_fraction": 0.0, "saturated_px": 291, "mean_dose": 1.053, "believed": {"dx": 3, "dy": 2, "gain": 0.78, "core_nm": 1.55}}
CLAUDE: Drift is now corrected (shift 0,0). I'll calibrate again with the extra data and refine.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 3, "believed": {"dx": 3, "dy": 2, "gain": 0.78, "core_nm": 1.55}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 1.053}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.9303, "Dice": 0.9639, "edge_nm": 0.104, "pattern_present": true, "missed_px": 48, "extra_px": 105, "target_px": 2090, "area_ratio": 1.027, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9303, "extra_near_edge_fraction": 0.0, "saturated_px": 624, "mean_dose": 1.053, "believed": {"dx": 3, "dy": 2, "gain": 0.78, "core_nm": 1.55}}
CLAUDE: Improved to 0.930. I'll run one more calibrate and replan round.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 4, "believed": {"dx": 3, "dy": 2, "gain": 0.78, "core_nm": 1.55}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 1.052}
TOOL measure_current_exposure({})
  -> {"exposure_index": 5, "IoU": 0.9385, "Dice": 0.9683, "edge_nm": 0.092, "pattern_present": true, "missed_px": 44, "extra_px": 90, "target_px": 2090, "area_ratio": 1.022, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9385, "extra_near_edge_fraction": 0.0, "saturated_px": 919, "mean_dose": 1.052, "believed": {"dx": 3, "dy": 2, "gain": 0.78, "core_nm": 1.55}}
CLAUDE: Gains are small now. I'll replan once more for the last exposure, since the belief is stable.
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 1.052}
TOOL measure_current_exposure({})
  -> {"exposure_index": 6, "IoU": 0.9411, "Dice": 0.9697, "edge_nm": 0.087, "pattern_present": true, "missed_px": 45, "extra_px": 83, "target_px": 2090, "area_ratio": 1.018, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9411, "extra_near_edge_fraction": 0.0, "saturated_px": 1116, "mean_dose": 1.052, "believed": {"dx": 3, "dy": 2, "gain": 0.78, "core_nm": 1.55}}
TOOL finish({"diagnosis": "The first dose, planned at nominal belief, was underexposed, so nothing developed (IoU 0). I lowered the believed gain and widened the core blur, which gave a partial pattern (IoU 0.40). That pattern was shifted by about (1, 3) px, so the drift belief was wrong. Calibration fitted drift (3, 2) px, gain 0.78 and core blur 1.55 nm, which is a larger drift, lower gain and wider blur than nominal. Replanning with that fit brought the shift to 0 and IoU to 0.889. Three more replans with the same fit, each continuing the optimisation from the previous dose, raised IoU to 0.941. Of the remaining error, 45 px are missed and 83 px are extra. The fit stayed the same through the last calibrations, so what's left is probably the limit of the optimiser and the blur, not a model error."})
  -> {"ok": true}

IoU per exposure: [0.0, 0.4005, 0.889, 0.9303, 0.9385, 0.9411]
Diagnosis: The first dose, planned at nominal belief, was underexposed, so nothing developed (IoU 0). I lowered the believed gain and widened the core blur, which gave a partial pattern (IoU 0.40). That pattern was shifted by about (1, 3) px, so the drift belief was wrong. Calibration fitted drift (3, 2) px, gain 0.78 and core blur 1.55 nm, which is a larger drift, lower gain and wider blur than nominal. Replanning with that fit brought the shift to 0 and IoU to 0.889. Three more replans with the same fit, each continuing the optimisation from the previous dose, raised IoU to 0.941. Of the remaining error, 45 px are missed and 83 px are extra. The fit stayed the same through the last calibrations, so what's left is probably the limit of the optimiser and the blur, not a model error.