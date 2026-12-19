TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.2418, "Dice": 0.3894, "edge_nm": 1.973, "pattern_present": true, "missed_px": 500, "extra_px": 77, "target_px": 684, "area_ratio": 0.382, "shift_px": {"sx": -2, "sy": 1}, "iou_after_shift_fix": 0.3816, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.445, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Error: drift (shift -2, +1 px relative to belief) plus underexposure (area ratio 0.38). Calibrating.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 0, "dy": 1, "gain": 0.8, "core_nm": 1.5}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.75}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.9754, "Dice": 0.9875, "edge_nm": 0.018, "pattern_present": true, "missed_px": 11, "extra_px": 6, "target_px": 684, "area_ratio": 0.993, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9754, "extra_near_edge_fraction": 0.0, "saturated_px": 196, "mean_dose": 0.75, "believed": {"dx": 0, "dy": 1, "gain": 0.8, "core_nm": 1.5}}
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": 0, "dy": 1, "gain": 0.8, "core_nm": 1.5}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL finish({"diagnosis": "The first exposure had IoU 0.24. The cause was a drift mismatch plus underexposure and blur mismatch. The true process had drift (0, +1) px instead of the nominal (2, -1), a gain of about 0.8, and a core blur of about 1.5 nm. At nominal belief the area ratio was only 0.38. Calibrating the twin on that first pattern recovered these values. After a replan at 80 steps, the second exposure reached IoU 0.975, with area ratio 0.993, zero shift, 11 missed pixels and 6 extra pixels. A second calibration returned the same fit, so I stopped there instead of risking a speculative change. The remaining error is small residual blur and edge mismatch."})
  -> {"ok": true}

IoU per exposure: [0.2418, 0.9754]
Diagnosis: The first exposure had IoU 0.24. The cause was a drift mismatch plus underexposure and blur mismatch. The true process had drift (0, +1) px instead of the nominal (2, -1), a gain of about 0.8, and a core blur of about 1.5 nm. At nominal belief the area ratio was only 0.38. Calibrating the twin on that first pattern recovered these values. After a replan at 80 steps, the second exposure reached IoU 0.975, with area ratio 0.993, zero shift, 11 missed pixels and 6 extra pixels. A second calibration returned the same fit, so I stopped there instead of risking a speculative change. The remaining error is small residual blur and edge mismatch.