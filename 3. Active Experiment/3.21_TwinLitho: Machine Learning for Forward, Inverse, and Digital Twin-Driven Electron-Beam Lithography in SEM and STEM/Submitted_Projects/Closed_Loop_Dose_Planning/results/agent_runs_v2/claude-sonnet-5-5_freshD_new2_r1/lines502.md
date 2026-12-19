TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.5334, "Dice": 0.6957, "edge_nm": 1.572, "pattern_present": true, "missed_px": 831, "extra_px": 15, "target_px": 1798, "area_ratio": 0.546, "shift_px": {"sx": 0, "sy": 2}, "iou_after_shift_fix": 0.5462, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.728, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Underexposure (area ratio 0.55, many missed pixels) plus a drift error. I'll calibrate next.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 3, "dy": 2, "gain": 0.66, "core_nm": 1.2}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 1.105}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.8114, "Dice": 0.8959, "edge_nm": 0.315, "pattern_present": true, "missed_px": 8, "extra_px": 408, "target_px": 1798, "area_ratio": 1.222, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.8114, "extra_near_edge_fraction": 0.0, "saturated_px": 371, "mean_dose": 1.105, "believed": {"dx": 3, "dy": 2, "gain": 0.66, "core_nm": 1.2}}
CLAUDE: Drift is now corrected. The pattern is overexposed (area ratio 1.22, 408 extra pixels), so the fitted gain is probably too low. I'll recalibrate with both exposures.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": 3, "dy": 2, "gain": 0.78, "core_nm": 1.55}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 0.983}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.995, "Dice": 0.9975, "edge_nm": 0.003, "pattern_present": true, "missed_px": 9, "extra_px": 0, "target_px": 1798, "area_ratio": 0.995, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.995, "extra_near_edge_fraction": 0.0, "saturated_px": 551, "mean_dose": 0.983, "believed": {"dx": 3, "dy": 2, "gain": 0.78, "core_nm": 1.55}}
TOOL finish({"diagnosis": "The first exposure, planned at the nominal belief, had two errors. There was a drift error: the true drift was about (3, 2) px, not (2, -1). There was also underexposure, because the true gain was well below 1 (the fit gave 0.66). IoU was 0.53 with an area ratio of 0.55. After calibrating and replanning, the drift was fixed, but the dose overshot. IoU was 0.81 and the area ratio was 1.22, which meant the gain and blur estimates were still off. A second calibration on both exposures gave gain 0.78 and core blur 1.55 nm. After replanning, IoU was 0.995 with 0 extra pixels and 9 missed pixels. I stopped there and did not spend more exposures."})
  -> {"ok": true}

IoU per exposure: [0.5334, 0.8114, 0.995]
Diagnosis: The first exposure, planned at the nominal belief, had two errors. There was a drift error: the true drift was about (3, 2) px, not (2, -1). There was also underexposure, because the true gain was well below 1 (the fit gave 0.66). IoU was 0.53 with an area ratio of 0.55. After calibrating and replanning, the drift was fixed, but the dose overshot. IoU was 0.81 and the area ratio was 1.22, which meant the gain and blur estimates were still off. A second calibration on both exposures gave gain 0.78 and core blur 1.55 nm. After replanning, IoU was 0.995 with 0 extra pixels and 9 missed pixels. I stopped there and did not spend more exposures.