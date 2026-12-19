TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0693, "Dice": 0.1296, "edge_nm": 1.591, "pattern_present": true, "missed_px": 931, "extra_px": 359, "target_px": 1027, "area_ratio": 0.443, "shift_px": {"sx": -5, "sy": -1}, "iou_after_shift_fix": 0.443, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.536, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Error: drift (about -5 px in x versus the believed +2) and underexposure (area ratio 0.44). I'll calibrate next.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": -3, "dy": -2, "gain": 0.85, "core_nm": 1.4}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.751}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.974, "Dice": 0.9868, "edge_nm": 0.02, "pattern_present": true, "missed_px": 14, "extra_px": 13, "target_px": 1027, "area_ratio": 0.999, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.974, "extra_near_edge_fraction": 0.0, "saturated_px": 57, "mean_dose": 0.751, "believed": {"dx": -3, "dy": -2, "gain": 0.85, "core_nm": 1.4}}
CLAUDE: Drift is now corrected (shift 0,0) and IoU is 0.974. I'll calibrate again with both exposures and see whether it improves.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": -3, "dy": -2, "gain": 0.85, "core_nm": 1.4}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 0.728}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.9951, "Dice": 0.9976, "edge_nm": 0.003, "pattern_present": true, "missed_px": 5, "extra_px": 0, "target_px": 1027, "area_ratio": 0.995, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9951, "extra_near_edge_fraction": 0.0, "saturated_px": 576, "mean_dose": 0.728, "believed": {"dx": -3, "dy": -2, "gain": 0.85, "core_nm": 1.4}}
TOOL finish({"diagnosis": "The first exposure, planned at the nominal belief, had two errors. The drift was wrong: the pattern was shifted about 5 px in x. The dose was also too low: area ratio was 0.44, IoU 0.069. Calibration fitted drift dx=-3, dy=-2, gain 0.85 and core blur 1.4 nm. Replanning with those values gave IoU 0.974 with zero shift. A second replan with the same belief gave IoU 0.995, with 5 missed pixels and no extra pixels."})
  -> {"ok": true}

IoU per exposure: [0.0693, 0.974, 0.9951]
Diagnosis: The first exposure, planned at the nominal belief, had two errors. The drift was wrong: the pattern was shifted about 5 px in x. The dose was also too low: area ratio was 0.44, IoU 0.069. Calibration fitted drift dx=-3, dy=-2, gain 0.85 and core blur 1.4 nm. Replanning with those values gave IoU 0.974 with zero shift. A second replan with the same belief gave IoU 0.995, with 5 missed pixels and no extra pixels.