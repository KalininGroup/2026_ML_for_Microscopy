TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0, "Dice": 0.0, "edge_nm": null, "pattern_present": false, "missed_px": 576, "extra_px": 0, "target_px": 576, "area_ratio": 0.0, "shift_px": null, "iou_after_shift_fix": null, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.381, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Nothing developed (underexposure). Lower gain and widen core per instructions.
TOOL update_twin_belief({"gain": 0.8, "core_nm": 1.27})
  -> {"believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.27}}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.569}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.1033, "Dice": 0.1872, "edge_nm": 2.055, "pattern_present": true, "missed_px": 507, "extra_px": 92, "target_px": 576, "area_ratio": 0.28, "shift_px": {"sx": 1, "sy": 2}, "iou_after_shift_fix": 0.2795, "extra_near_edge_fraction": 0.0, "saturated_px": 453, "mean_dose": 0.569, "believed": {"dx": 2, "dy": -1, "gain": 0.8, "core_nm": 1.27}}
CLAUDE: Something developed now; calibrate.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": 3, "dy": 2, "gain": 0.73, "core_nm": 1.45}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.73}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.9599, "Dice": 0.9796, "edge_nm": 0.028, "pattern_present": true, "missed_px": 1, "extra_px": 23, "target_px": 576, "area_ratio": 1.038, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9599, "extra_near_edge_fraction": 0.0, "saturated_px": 162, "mean_dose": 0.73, "believed": {"dx": 3, "dy": 2, "gain": 0.73, "core_nm": 1.45}}
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 3, "believed": {"dx": 3, "dy": 2, "gain": 0.78, "core_nm": 1.55}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 0.691}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.9965, "Dice": 0.9983, "edge_nm": 0.001, "pattern_present": true, "missed_px": 2, "extra_px": 0, "target_px": 576, "area_ratio": 0.997, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9965, "extra_near_edge_fraction": 0.0, "saturated_px": 435, "mean_dose": 0.691, "believed": {"dx": 3, "dy": 2, "gain": 0.78, "core_nm": 1.55}}
TOOL finish({"diagnosis": "The first exposure, planned at the nominal belief, developed nothing. The cause was underexposure: the true gain was lower than assumed, and the drift and blur were also wrong. I lowered the believed gain and widened the core blur by hand, and the second exposure developed a partial pattern (IoU 0.10). That gave calibration something to fit. It found drift of about (+3, +2) px, gain of about 0.73 and core of about 1.45 nm. Replanning with that belief gave IoU 0.96 (the remaining error was 23 extra pixels, from slight blur and gain mismatch). A second calibration, using all the exposures, gave gain 0.78 and core 1.55 nm. Replanning with that gave IoU 0.9965, with 2 missed pixels, 0 extra pixels and no residual shift."})
  -> {"ok": true}

IoU per exposure: [0.0, 0.1033, 0.9599, 0.9965]
Diagnosis: The first exposure, planned at the nominal belief, developed nothing. The cause was underexposure: the true gain was lower than assumed, and the drift and blur were also wrong. I lowered the believed gain and widened the core blur by hand, and the second exposure developed a partial pattern (IoU 0.10). That gave calibration something to fit. It found drift of about (+3, +2) px, gain of about 0.73 and core of about 1.45 nm. Replanning with that belief gave IoU 0.96 (the remaining error was 23 extra pixels, from slight blur and gain mismatch). A second calibration, using all the exposures, gave gain 0.78 and core 1.55 nm. Replanning with that gave IoU 0.9965, with 2 missed pixels, 0 extra pixels and no residual shift.