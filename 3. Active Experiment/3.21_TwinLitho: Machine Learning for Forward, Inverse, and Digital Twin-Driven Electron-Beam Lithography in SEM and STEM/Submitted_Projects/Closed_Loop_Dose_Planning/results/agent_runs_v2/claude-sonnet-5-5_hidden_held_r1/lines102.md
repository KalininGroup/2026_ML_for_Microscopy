TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.3094, "Dice": 0.4726, "edge_nm": 1.222, "pattern_present": true, "missed_px": 1267, "extra_px": 686, "target_px": 2142, "area_ratio": 0.729, "shift_px": {"sx": -3, "sy": 2}, "iou_after_shift_fix": 0.7288, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.83, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Drift error (the pattern is shifted by about (-3, +2) px) and possible underexposure. Calibrating next.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 1.001}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.993, "Dice": 0.9965, "edge_nm": 0.006, "pattern_present": true, "missed_px": 15, "extra_px": 0, "target_px": 2142, "area_ratio": 0.993, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.993, "extra_near_edge_fraction": 0.0, "saturated_px": 174, "mean_dose": 1.001, "believed": {"dx": -1, "dy": 2, "gain": 0.82, "core_nm": 1.45}}
TOOL finish({"diagnosis": "The first exposure had two errors. The true drift differed from the nominal belief: the pattern was shifted by about (-3, +2) px. The process was also underexposed, and the real gain was lower than 1.0. Calibration fitted drift (-1, 2), gain 0.82 and core blur 1.45 nm. After a replan with that belief, IoU rose from 0.31 to 0.993, with 15 missed pixels and no extra pixels. I stopped there because the last exposure sets the score and 0.993 left little to gain."})
  -> {"ok": true}

IoU per exposure: [0.3094, 0.993]
Diagnosis: The first exposure had two errors. The true drift differed from the nominal belief: the pattern was shifted by about (-3, +2) px. The process was also underexposed, and the real gain was lower than 1.0. Calibration fitted drift (-1, 2), gain 0.82 and core blur 1.45 nm. After a replan with that belief, IoU rose from 0.31 to 0.993, with 15 missed pixels and no extra pixels. I stopped there because the last exposure sets the score and 0.993 left little to gain.