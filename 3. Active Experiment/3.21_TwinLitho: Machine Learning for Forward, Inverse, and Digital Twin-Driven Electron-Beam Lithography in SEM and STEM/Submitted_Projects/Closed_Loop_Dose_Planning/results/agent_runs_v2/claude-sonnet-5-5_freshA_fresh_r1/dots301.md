TOOL measure_current_exposure({})
  -> {"exposure_index": 1, "IoU": 0.0309, "Dice": 0.06, "edge_nm": 0.995, "pattern_present": true, "missed_px": 144, "extra_px": 44, "target_px": 150, "area_ratio": 0.333, "shift_px": {"sx": 2, "sy": -1}, "iou_after_shift_fix": 0.3333, "extra_near_edge_fraction": 0.0, "saturated_px": 53, "mean_dose": 0.149, "believed": {"dx": 2, "dy": -1, "gain": 1.0, "core_nm": 1.1}}
CLAUDE: Something developed, but the pattern is badly misplaced and the area is too small. That points to drift and underexposure. I'll calibrate.
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 1, "believed": {"dx": 5, "dy": -2, "gain": 0.77, "core_nm": 1.1}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 80})
  -> {"replanned": true, "steps": 80, "mean_dose": 0.16}
TOOL measure_current_exposure({})
  -> {"exposure_index": 2, "IoU": 0.9259, "Dice": 0.9615, "edge_nm": 0.043, "pattern_present": true, "missed_px": 0, "extra_px": 12, "target_px": 150, "area_ratio": 1.08, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 0.9259, "extra_near_edge_fraction": 0.0, "saturated_px": 33, "mean_dose": 0.16, "believed": {"dx": 5, "dy": -2, "gain": 0.77, "core_nm": 1.1}}
TOOL calibrate_twin({})
  -> {"fitted_from_exposures": 2, "believed": {"dx": 5, "dy": -2, "gain": 0.9, "core_nm": 1.25}, "unexplained_pixels_in_observed_patterns": 0, "next": "replan, then measure"}
TOOL replan({"steps": 60})
  -> {"replanned": true, "steps": 60, "mean_dose": 0.142}
TOOL measure_current_exposure({})
  -> {"exposure_index": 3, "IoU": 1.0, "Dice": 1.0, "edge_nm": 0.0, "pattern_present": true, "missed_px": 0, "extra_px": 0, "target_px": 150, "area_ratio": 1.0, "shift_px": {"sx": 0, "sy": 0}, "iou_after_shift_fix": 1.0, "extra_near_edge_fraction": 0.0, "saturated_px": 75, "mean_dose": 0.142, "believed": {"dx": 5, "dy": -2, "gain": 0.9, "core_nm": 1.25}}
TOOL finish({"diagnosis": "The first exposure used the nominal belief. The real drift was about (5, -2) px, not (2, -1), so the pattern landed in the wrong place. Gain was also lower than assumed, so the dose was too low and only 1/3 of the target area developed (IoU 0.03). Calibration gave drift (5, -2) and gain 0.77. After a replan, IoU rose to 0.926 with a few extra pixels. A second calibration refined gain to 0.9 and core blur to 1.25 nm. After another replan, IoU was 1.0 (perfect match) on exposure 3."})
  -> {"ok": true}

IoU per exposure: [0.0309, 0.9259, 1.0]
Diagnosis: The first exposure used the nominal belief. The real drift was about (5, -2) px, not (2, -1), so the pattern landed in the wrong place. Gain was also lower than assumed, so the dose was too low and only 1/3 of the target area developed (IoU 0.03). Calibration gave drift (5, -2) and gain 0.77. After a replan, IoU rose to 0.926 with a few extra pixels. A second calibration refined gain to 0.9 and core blur to 1.25 nm. After another replan, IoU was 1.0 (perfect match) on exposure 3.