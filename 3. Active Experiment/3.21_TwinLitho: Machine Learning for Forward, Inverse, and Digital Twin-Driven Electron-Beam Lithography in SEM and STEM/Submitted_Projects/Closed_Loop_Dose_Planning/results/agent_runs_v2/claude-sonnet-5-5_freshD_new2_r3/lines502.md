TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.5334, "Dice": 0.6957, "edge_nm": 1.572, "pattern_present": true, "missed_px": 831, "extra_px": 15, "target_px": 1798, "area_ratio": 0.546, "shift_px": {"sx": 0, "sy": 2}, "iou_after_shift_fix": 0.5462, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.728, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Underexposure (area ratio 0.55, missed pixels) plus a drift offset. Calibrating.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 3, "dy": 2, "gain": 0.66, "core_nm": 1.2}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 1.105}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.8114, "Dice": 0.8959, "edge_nm": 0.315, "pattern_present": true, "missed_px": 8, "extra_px": 408, "target_px": 1798, "area_ratio": 1.222, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.8114, "extra_near_edge_fraction": 0.0, "saturated_px": 371, "mean_dose": 1.105, "believed": {"dx": 3, "dy": 2, "gain": 0.66, "core_nm": 1.2}}
CLAUDE: Drift is now corrected, but the pattern is overexposed (extra pixels, 371 saturated). I'll recalibrate with both exposures.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": 3, "dy": 2, "gain": 0.78, "core_nm": 1.55}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 0.983}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.995, "Dice": 0.9975, "edge_nm": 0.003, "pattern_present": true, "missed_px": 9, "extra_px": 0, "target_px": 1798, "area_ratio": 0.995, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.995, "extra_near_edge_fraction": 0.0, "saturated_px": 551, "mean_dose": 0.983, "believed": {"dx": 3, "dy": 2, "gain": 0.78, "core_nm": 1.55}}
CLAUDE: IoU is 0.995, so I'll stop here.
TOOL finish({"diagnosis": "The nominal belief was wrong in three ways. The real drift was about (3, 2) px, not (2, -1). The real gain was lower than 1.0, and the real core blur was wider. The first exposure was badly underexposed and shifted (IoU 0.53). Calibration after exposure 1 gave drift (3, 2), gain 0.66 and core 1.2 nm. That fixed the drift but overexposed the pattern (IoU 0.81, 408 extra px). Calibration after exposure 2 refined the fit to gain 0.78 and core 1.55 nm. Replanning with that fit gave IoU 0.995, with 9 missed px and 0 extra px."})
  -> {"ok": true}

IoU per exposure: [0.5334, 0.8114, 0.995]
Diagnosis: The nominal belief was wrong in three ways. The real drift was about (3, 2) px, not (2, -1). The real gain was lower than 1.0, and the real core blur was wider. The first exposure was badly underexposed and shifted (IoU 0.53). Calibration after exposure 1 gave drift (3, 2), gain 0.66 and core 1.2 nm. That fixed the drift but overexposed the pattern (IoU 0.81, 408 extra px). Calibration after exposure 2 refined the fit to gain 0.78 and core 1.55 nm. Replanning with that fit gave IoU 0.995, with 9 missed px and 0 extra px.