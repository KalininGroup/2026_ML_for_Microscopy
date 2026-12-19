TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.5446, "Dice": 0.7051, "edge_nm": 1.611, "pattern_present": true, "missed_px": 701, "extra_px": 9, "target_px": 1550, "area_ratio": 0.554, "shift_px": {"sx": 0, "sy": 1}, "iou_after_shift_fix": 0.5535, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.684, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Underexposure (area ratio 0.55, many missed pixels) and a possible drift. I'll calibrate.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 3, "dy": 2, "gain": 0.63, "core_nm": 1.15}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 1.064}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.7948, "Dice": 0.8857, "edge_nm": 0.305, "pattern_present": true, "missed_px": 8, "extra_px": 390, "target_px": 1550, "area_ratio": 1.246, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.7948, "extra_near_edge_fraction": 0.0, "saturated_px": 517, "mean_dose": 1.064, "believed": {"dx": 3, "dy": 2, "gain": 0.63, "core_nm": 1.15}}
CLAUDE: Drift is now corrected, but the pattern is overexposed (area ratio 1.25, 390 extra pixels). I'll recalibrate with both exposures.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": 3, "dy": 2, "gain": 0.76, "core_nm": 1.5}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.943}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 1.0, "Dice": 1.0, "edge_nm": 0.0, "pattern_present": true, "missed_px": 0, "extra_px": 0, "target_px": 1550, "area_ratio": 1.0, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 1.0, "extra_near_edge_fraction": 0.0, "saturated_px": 521, "mean_dose": 0.943, "believed": {"dx": 3, "dy": 2, "gain": 0.76, "core_nm": 1.5}}
TOOL finish({"diagnosis": "The nominal belief was wrong in three ways. The real drift was about (3, 2) px, not (2, -1). The real gain was lower than 1.0, and the blur was wider. The first exposure was underexposed and shifted (IoU 0.54, area ratio 0.55). The first calibration found drift (3, 2), gain 0.63 and core 1.15 nm. Replanning with that belief fixed the drift but overexposed the pattern (IoU 0.79, area ratio 1.25), because the gain was underestimated and the blur was too narrow. Recalibrating on both exposures gave gain 0.76 and core 1.5 nm. After the replan, the third exposure matched the target exactly (IoU 1.0, 0 missed and 0 extra pixels)."})
  -> {"ok": true}

IoU per exposure: [0.5446, 0.7948, 1.0]
Diagnosis: The nominal belief was wrong in three ways. The real drift was about (3, 2) px, not (2, -1). The real gain was lower than 1.0, and the blur was wider. The first exposure was underexposed and shifted (IoU 0.54, area ratio 0.55). The first calibration found drift (3, 2), gain 0.63 and core 1.15 nm. Replanning with that belief fixed the drift but overexposed the pattern (IoU 0.79, area ratio 1.25), because the gain was underestimated and the blur was too narrow. Recalibrating on both exposures gave gain 0.76 and core 1.5 nm. After the replan, the third exposure matched the target exactly (IoU 1.0, 0 missed and 0 extra pixels).