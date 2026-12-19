TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.5334, "Dice": 0.6957, "edge_nm": 1.572, "pattern_present": true, "missed_px": 831, "extra_px": 15, "target_px": 1798, "area_ratio": 0.546, "shift_px": {"sx": 0, "sy": 2}, "iou_after_shift_fix": 0.5462, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.728, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Underexposure plus a drift error (shift of 2 px in y). I'll calibrate next.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 3, "dy": 2, "gain": 0.66, "core_nm": 1.2}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 1.105}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.8114, "Dice": 0.8959, "edge_nm": 0.315, "pattern_present": true, "missed_px": 8, "extra_px": 408, "target_px": 1798, "area_ratio": 1.222, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.8114, "extra_near_edge_fraction": 0.0, "saturated_px": 371, "mean_dose": 1.105, "believed": {"dx": 3, "dy": 2, "gain": 0.66, "core_nm": 1.2}}
CLAUDE: Drift is now corrected, but the pattern is overexposed (extra 408 px, area 1.22). I'll recalibrate with both exposures.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": 3, "dy": 2, "gain": 0.78, "core_nm": 1.55}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.985}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.9983, "Dice": 0.9992, "edge_nm": 0.001, "pattern_present": true, "missed_px": 3, "extra_px": 0, "target_px": 1798, "area_ratio": 0.998, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9983, "extra_near_edge_fraction": 0.0, "saturated_px": 585, "mean_dose": 0.985, "believed": {"dx": 3, "dy": 2, "gain": 0.78, "core_nm": 1.55}}
TOOL finish({"diagnosis": "The first exposure was planned at the nominal belief. It had two errors: a drift mismatch (the true drift was about dx=3, dy=2 px, not 2, -1) and underexposure (the fitted gain was about 0.66, not 1.0). Calibration fixed the drift and gain, but it still underestimated the blur, so the second exposure was overexposed (area ratio 1.22). After the second calibration, the fit was gain 0.78 and core blur 1.55 nm. Replanning with that belief gave IoU 0.998, with 3 missed pixels and no extra pixels."})
  -> {"ok": true}

IoU per exposure: [0.5334, 0.8114, 0.9983]
Diagnosis: The first exposure was planned at the nominal belief. It had two errors: a drift mismatch (the true drift was about dx=3, dy=2 px, not 2, -1) and underexposure (the fitted gain was about 0.66, not 1.0). Calibration fixed the drift and gain, but it still underestimated the blur, so the second exposure was overexposed (area ratio 1.22). After the second calibration, the fit was gain 0.78 and core blur 1.55 nm. Replanning with that belief gave IoU 0.998, with 3 missed pixels and no extra pixels.