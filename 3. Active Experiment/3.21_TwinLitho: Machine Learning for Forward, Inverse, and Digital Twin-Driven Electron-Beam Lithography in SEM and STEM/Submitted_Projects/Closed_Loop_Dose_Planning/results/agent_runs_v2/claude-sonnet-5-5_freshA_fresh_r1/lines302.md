TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.4253, "Dice": 0.5968, "edge_nm": 2.026, "pattern_present": true, "missed_px": 848, "extra_px": 560, "target_px": 1890, "area_ratio": 0.848, "shift_px": {"sx": 3, "sy": -1}, "iou_after_shift_fix": 0.8476, "extra_near_edge_fraction": 0.0, "saturated_px": 0, "mean_dose": 0.749, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Error: drift (observed shift is about 3 px in x, versus 2 px believed). Calibrating.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 5, "dy": -2, "gain": 0.89, "core_nm": 1.2}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.894}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 1.0, "Dice": 1.0, "edge_nm": 0.0, "pattern_present": true, "missed_px": 0, "extra_px": 0, "target_px": 1890, "area_ratio": 1.0, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 1.0, "extra_near_edge_fraction": 0.0, "saturated_px": 316, "mean_dose": 0.894, "believed": {"dx": 5, "dy": -2, "gain": 0.89, "core_nm": 1.2}}
TOOL finish({"diagnosis": "The first exposure was planned at the nominal belief. It showed drift, because the true drift was larger than the believed dx=2, dy=-1. It also showed underexposure: the gain was lower than 1.0 and the blur slightly wider. Calibration fitted dx=5, dy=-2, gain 0.89 and core 1.2 nm. After replanning with that belief, the second exposure reached IoU 1.0, with 0 missed and 0 extra pixels."})
  -> {"ok": true}

IoU per exposure: [0.4253, 1.0]
Diagnosis: The first exposure was planned at the nominal belief. It showed drift, because the true drift was larger than the believed dx=2, dy=-1. It also showed underexposure: the gain was lower than 1.0 and the blur slightly wider. Calibration fitted dx=5, dy=-2, gain 0.89 and core 1.2 nm. After replanning with that belief, the second exposure reached IoU 1.0, with 0 missed and 0 extra pixels.