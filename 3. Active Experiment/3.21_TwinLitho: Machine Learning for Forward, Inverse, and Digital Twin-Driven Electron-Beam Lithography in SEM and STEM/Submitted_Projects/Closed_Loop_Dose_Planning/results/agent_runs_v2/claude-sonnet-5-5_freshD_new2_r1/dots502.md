TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0741, "Dice": 0.1379, "edge_nm": 2.411, "pattern_present": true, "missed_px": 577, "extra_px": 23, "target_px": 625, "area_ratio": 0.114, "shift_px": {"sx": 1, "sy": 1}, "iou_after_shift_fix": 0.1136, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.409, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Very low IoU with a small developed area (area_ratio 0.114): this looks like underexposure plus drift. I'll calibrate next.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 3, "dy": 2, "gain": 0.63, "core_nm": 1.3}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.829}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.6565, "Dice": 0.7926, "edge_nm": 0.36, "pattern_present": true, "missed_px": 0, "extra_px": 327, "target_px": 625, "area_ratio": 1.523, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.6565, "extra_near_edge_fraction": 0.0, "saturated_px": 219, "mean_dose": 0.829, "believed": {"dx": 3, "dy": 2, "gain": 0.63, "core_nm": 1.3}}
CLAUDE: Drift is now corrected (shift 0). The pattern is overexposed (area ratio 1.52), so the fitted gain is probably too low. I'll recalibrate with both exposures.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": 3, "dy": 2, "gain": 0.78, "core_nm": 1.55}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.726}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 0.9777, "Dice": 0.9887, "edge_nm": 0.012, "pattern_present": true, "missed_px": 11, "extra_px": 3, "target_px": 625, "area_ratio": 0.987, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9777, "extra_near_edge_fraction": 0.0, "saturated_px": 374, "mean_dose": 0.726, "believed": {"dx": 3, "dy": 2, "gain": 0.78, "core_nm": 1.55}}
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 3, "believed": {"dx": 3, "dy": 2, "gain": 0.78, "core_nm": 1.55}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 0.717}
TOOL measure_current_exposure({})
  -> {"exposure_index": 4, "IoU": 0.9793, "Dice": 0.9895, "edge_nm": 0.011, "pattern_present": true, "missed_px": 10, "extra_px": 3, "target_px": 625, "area_ratio": 0.989, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9793, "extra_near_edge_fraction": 0.0, "saturated_px": 750, "mean_dose": 0.717, "believed": {"dx": 3, "dy": 2, "gain": 0.78, "core_nm": 1.55}}
TOOL finish({"diagnosis": "The nominal belief was wrong in drift and gain. The true drift was about (+3, +2) px, not (2, -1). The true gain was about 0.78, lower than the nominal 1.0, and the core blur was about 1.55 nm. The first exposure was badly underexposed and misplaced (IoU 0.07). Calibration gave drift (3, 2), gain 0.63 and core 1.3, which fixed the placement but overexposed the pattern (area ratio 1.52, IoU 0.66). Recalibrating on both exposures gave gain 0.78 and core 1.55, and replanning on that belief reached IoU 0.978. A further replan reached 0.979 with the belief unchanged. The remaining error is about 10 missed and 3 extra pixels."})
  -> {"ok": true}

IoU per exposure: [0.0741, 0.6565, 0.9777, 0.9793]
Diagnosis: The nominal belief was wrong in drift and gain. The true drift was about (+3, +2) px, not (2, -1). The true gain was about 0.78, lower than the nominal 1.0, and the core blur was about 1.55 nm. The first exposure was badly underexposed and misplaced (IoU 0.07). Calibration gave drift (3, 2), gain 0.63 and core 1.3, which fixed the placement but overexposed the pattern (area ratio 1.52, IoU 0.66). Recalibrating on both exposures gave gain 0.78 and core 1.55, and replanning on that belief reached IoU 0.978. A further replan reached 0.979 with the belief unchanged. The remaining error is about 10 missed and 3 extra pixels.