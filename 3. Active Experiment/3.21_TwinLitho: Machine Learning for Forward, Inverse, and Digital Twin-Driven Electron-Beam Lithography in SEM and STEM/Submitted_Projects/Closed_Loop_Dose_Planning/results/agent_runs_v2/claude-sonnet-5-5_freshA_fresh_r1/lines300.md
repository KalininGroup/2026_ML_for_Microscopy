TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.241, "Dice": 0.3883, "edge_nm": 0.992, "pattern_present": true, "missed_px": 975, "extra_px": 915, "target_px": 1575, "area_ratio": 0.962, "shift_px": {"sx": 3, "sy": -1}, "iou_after_shift_fix": 0.9619, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.62, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Drift error: the pattern is shifted by about 3 px in x, and the belief assumed 2. Calibrate next.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 5, "dy": -2, "gain": 0.86, "core_nm": 1.15}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.741}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 1.0, "Dice": 1.0, "edge_nm": 0.0, "pattern_present": true, "missed_px": 0, "extra_px": 0, "target_px": 1575, "area_ratio": 1.0, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 1.0, "extra_near_edge_fraction": 0.0, "saturated_px": 14, "mean_dose": 0.741, "believed": {"dx": 5, "dy": -2, "gain": 0.86, "core_nm": 1.15}}
TOOL finish({"diagnosis": "The first exposure was planned with the nominal belief. The true process had more drift than assumed: the pattern landed 3 px off in x and 1 px off in y. Gain was also lower than assumed. Calibration fit dx=5, dy=-2, gain 0.86 and core 1.15 nm. I replanned with those values. The second exposure gave IoU 1.0 with 0 missed and 0 extra pixels. I stopped there and did not use the remaining exposures."})
  -> {"ok": true}

IoU per exposure: [0.241, 1.0]
Diagnosis: The first exposure was planned with the nominal belief. The true process had more drift than assumed: the pattern landed 3 px off in x and 1 px off in y. Gain was also lower than assumed. Calibration fit dx=5, dy=-2, gain 0.86 and core 1.15 nm. I replanned with those values. The second exposure gave IoU 1.0 with 0 missed and 0 extra pixels. I stopped there and did not use the remaining exposures.